"""数值语义的唯一定义:模拟器(硬件行为)和 numpy 参考实现都调用这里,保证两边口径一致。

约定:
  * rint = 四舍六入五取偶;所有 int8 结果都 clip 到 [-128, 127]
  * 浮点中间量:重量化用 float64,MoE 的 gate 与加权累加用 float32(模拟 VXM 的 fp32 ALU)
  * top-k 并列时取下标小的专家
"""
import numpy as np


def requant(x, scale: float, relu: bool = False) -> np.ndarray:
    y = np.rint(np.asarray(x, dtype=np.float64) * scale)
    if relu:
        y = np.maximum(y, 0)
    return np.clip(y, -128, 127).astype(np.int8)


def int32_byte_plane(x, byte: int) -> np.ndarray:
    """int32 向量的第 byte 个字节平面(小端),按 int8 存储。"""
    return np.ascontiguousarray(np.asarray(x, "<i4")).view(np.uint8).reshape(-1, 4)[:, byte].view(np.int8)


def int32_from_planes(planes) -> np.ndarray:
    """4 个 int8 字节平面拼回 int32 向量(VXM 的行为)。"""
    b = np.stack([np.asarray(p, np.int8).view(np.uint8) for p in planes], axis=-1)
    return np.ascontiguousarray(b).view("<i4").reshape(-1).astype(np.int32)


# ---- 低精度浮点格式(FP8 / FP4):就近取偶、带次正规数、超出范围饱和 ----
FORMATS = {
    # 名字: (尾数位数, 最小正规指数, 最大值)
    "e4m3": (3, -6, 448.0),        # FP8 E4M3(fn,无 inf)
    "e5m2": (2, -14, 57344.0),     # FP8 E5M2
    "e2m1": (1, 0, 6.0),           # FP4 E2M1:0, 0.5, 1, 1.5, 2, 3, 4, 6
}


def fp_round(x, fmt: str) -> np.ndarray:
    """把实数取整到指定的低精度浮点格式能表示的值(仍以 float64 返回)。"""
    mbits, emin, vmax = FORMATS[fmt]
    x = np.asarray(x, np.float64)
    a = np.abs(x)
    e = np.maximum(np.floor(np.log2(np.maximum(a, 1e-300))), emin)
    q = np.exp2(e - mbits)                                  # 该区间的量化步长
    r = np.minimum(np.rint(a / q) * q, vmax)
    return np.sign(x) * r


def quant_fp(x, fmt: str, scale: float) -> np.ndarray:
    """按张量缩放的低精度浮点量化:返回量化后再反量化的值。"""
    return fp_round(np.asarray(x, np.float64) / scale, fmt) * scale


def quant_nvfp4(x, block: int = 16) -> np.ndarray:
    """NVFP4 式块缩放:沿最后一维每 block 个元素一个 E4M3 scale(再乘一个全局 fp32 scale)。"""
    x = np.asarray(x, np.float64)
    shp = x.shape
    n = shp[-1]
    pad = (-n) % block
    xb = np.pad(x.reshape(-1, n), ((0, 0), (0, pad))).reshape(-1, (n + pad) // block, block)
    amax = np.abs(xb).max(-1, keepdims=True)
    g = max(float(np.abs(x).max()), 1e-30) / (448.0 * 6.0)            # 全局 scale,让块 scale 落在 E4M3 范围内
    sb = np.maximum(fp_round(amax / 6.0 / g, "e4m3"), 2.0 ** -9) * g
    y = fp_round(xb / sb, "e2m1") * sb
    return y.reshape(-1, n + pad)[:, :n].reshape(shp)


def float32_from_planes(planes) -> np.ndarray:
    """4 个 int8 字节平面拼回 float32 向量(逐通道 scale 的存放方式与 int32 bias 相同)。"""
    return int32_from_planes(planes).view(np.float32)


def requant_pc(acc, scales, relu: bool = False) -> np.ndarray:
    """逐通道重量化:y[j] = clip(rint(acc[j] · scales[j]))。"""
    y = np.rint(np.asarray(acc, np.float64) * np.asarray(scales, np.float32).astype(np.float64))
    if relu:
        y = np.maximum(y, 0)
    return np.clip(y, -128, 127).astype(np.int8)


def rope_partner(D: int, hd: int) -> np.ndarray:
    """RoPE(rotate_half 形式)里每个 lane 的配对 lane:同一个 head 内前后两半互换。"""
    g = np.arange(D)
    j = g % hd
    return g - j + np.where(j < hd // 2, j + hd // 2, j - hd // 2)


def rope_apply(x, xs, cos8, sin8) -> np.ndarray:
    """y = clip(rint((x·cos8 + xs·sin8) / 127));xs = 配对 lane 的值,sin8 已带符号(前半为 -sin)。"""
    y = np.rint((np.asarray(x, np.float64) * np.asarray(cos8, np.float64)
                 + np.asarray(xs, np.float64) * np.asarray(sin8, np.float64)) / 127.0)
    return np.clip(y, -128, 127).astype(np.int8)


def rope(x, cos8, sin8, hd: int) -> np.ndarray:
    x = np.asarray(x)
    return rope_apply(x, x[:, rope_partner(x.shape[1], hd)], cos8, sin8)


def rope_tables(positions, n_heads: int, hd: int, theta: float = 10000.0):
    """host 侧:给每个 token 的位置生成 int8 的 cos / 带符号 sin 表,形状 [N, n_heads·hd]。"""
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)       # [hd/2]
    ang = np.asarray(positions, np.float64)[:, None] * inv[None, :]          # [N, hd/2]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)
    sin = np.concatenate([-np.sin(ang), np.sin(ang)], axis=1)
    c8 = np.clip(np.rint(cos * 127), -127, 127).astype(np.int8)
    s8 = np.clip(np.rint(sin * 127), -127, 127).astype(np.int8)
    return np.tile(c8, (1, n_heads)), np.tile(s8, (1, n_heads))


def add2(a, b, scale_a: float, scale_b: float) -> np.ndarray:
    y = np.rint(np.asarray(a, np.float64) * scale_a + np.asarray(b, np.float64) * scale_b)
    return np.clip(y, -128, 127).astype(np.int8)


def lut(x, table) -> np.ndarray:
    t = np.asarray(table, dtype=np.int8)
    return t[np.asarray(x, np.int16) + 128]


def make_lut(fn, scale_in: float, scale_out: float) -> list[int]:
    """把任意标量函数做成 int8->int8 查找表:y_q = clip(rint(fn(x_q*scale_in)/scale_out))。"""
    xs = np.arange(-128, 128, dtype=np.float64) * scale_in
    return np.clip(np.rint(fn(xs) / scale_out), -128, 127).astype(np.int8).tolist()


def route(logits, k: int, n_experts: int, scale: float):
    """top-k 路由:返回 (专家号 int64[k], gate 权重 float32[k])。"""
    z = np.asarray(logits, np.int64)[:n_experts]
    idx = np.argsort(-z, kind="stable")[:k]
    s = z[idx].astype(np.float32) * np.float32(scale)
    e = np.exp(s - s.max())
    g = (e / e.sum()).astype(np.float32)
    return idx, g


def gacc(acc, g: np.float32, x_int32):
    """acc + g * x,全部 float32;acc 为 None 表示清零后累加。"""
    term = np.float32(g) * np.asarray(x_int32, np.int32).astype(np.float32)
    return term if acc is None else (acc + term).astype(np.float32)


def mul2(a, b, scale: float) -> np.ndarray:
    y = np.rint(np.asarray(a, np.float64) * np.asarray(b, np.float64) * scale)
    return np.clip(y, -128, 127).astype(np.int8)


def perm_apply(ins, perm) -> np.ndarray:
    """SXM lane 置换:out[i] = concat(ins)[perm[i]],perm[i] < 0 填 0。"""
    cat = np.concatenate([np.asarray(v, np.int8) for v in ins])
    idx = np.asarray(perm, np.int64)
    out = np.zeros(len(idx), np.int8)
    ok = idx >= 0
    out[ok] = cat[idx[ok]]
    return out


# ---- 注意力 softmax 的三遍(逐 lane、float32;沿位置 n 顺序累加)----
def score_z(parts, scale: float) -> np.ndarray:
    s = np.sum([np.asarray(p, np.int64) for p in parts], axis=0)
    return s.astype(np.float32) * np.float32(scale)


def smax(m, z, mask):
    zm = np.where(np.asarray(mask) != 0, z, np.float32(-np.inf)).astype(np.float32)
    return zm if m is None else np.maximum(m, zm)


def ssum(l, z, m, mask):
    with np.errstate(invalid="ignore"):
        e = np.where(np.asarray(mask) != 0, np.exp(z - m), np.float32(0)).astype(np.float32)
    return e if l is None else (l + e).astype(np.float32)


def sprob(z, m, l, mask) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(np.asarray(mask) != 0, np.exp(z - m) / l, np.float32(0)).astype(np.float32)
        return np.clip(np.rint(p * np.float32(127)), 0, 127).astype(np.int8)


def attention(q, kc, vc, kn, vn, mask, H, KVH, hd, scale_qk, scale_out) -> np.ndarray:
    """注意力参考实现。q [B, H·hd];K = concat(kc, kn) [L, KVH·hd];mask [B, L]。"""
    B = q.shape[0]
    K = np.concatenate([kc, kn]).astype(np.int64)
    Vv = np.concatenate([vc, vn]).astype(np.int64)
    L = K.shape[0]
    grp = H // KVH
    J = B * H
    s = np.zeros((L, J), np.int64)                 # 分数的转置布局:每个位置一行,lane = (b, h)
    msk = np.zeros((L, J), np.int8)
    for b in range(B):
        for h in range(H):
            g = h // grp
            j = b * H + h
            s[:, j] = K[:, g * hd:(g + 1) * hd] @ q[b, h * hd:(h + 1) * hd].astype(np.int64)
            msk[:, j] = mask[b, :L]
    m = l = None
    zs = [score_z([s[n]], scale_qk) for n in range(L)]
    for n in range(L):
        m = smax(m, zs[n], msk[n])
    for n in range(L):
        l = ssum(l, zs[n], m, msk[n])
    P = np.stack([sprob(zs[n], m, l, msk[n]) for n in range(L)])      # [L, J]
    out = np.zeros((B, H * hd), np.int8)
    for b in range(B):
        for h in range(H):
            g, j = h // grp, b * H + h
            o = (P[:, j].astype(np.int64) @ Vv[:, g * hd:(g + 1) * hd]).astype(np.int32)
            out[b, h * hd:(h + 1) * hd] = requant(o, scale_out)
    return out


# ---- RMSNorm ----
def sq_split(x):
    """x² 拆成两个 int8:hi = x²>>8 ∈ [0,64],lo = (x² & 255) - 128 ∈ [-128,127]。"""
    q = np.asarray(x, np.int32) ** 2
    return (q >> 8).astype(np.int8), ((q & 255) - 128).astype(np.int8)


def ms_from_parts(hi_sum, lo_sum, lanes: int):
    """Σx² = 256·Σhi + Σlo + 128·lanes(padding 的 lane 上 x=0,lo=-128,由 128·lanes 抵消)。"""
    return 256 * np.asarray(hi_sum, np.int64) + np.asarray(lo_sum, np.int64) + 128 * lanes


def rms_r(ms, dim: int, scale_in: float, eps: float):
    return (1.0 / np.sqrt(np.asarray(ms, np.float64) / dim * scale_in * scale_in + eps)).astype(np.float32)


def rms_apply(x, w, r, scale_out: float) -> np.ndarray:
    y = np.rint(np.asarray(x, np.float64) * np.asarray(w, np.float64) * (np.asarray(r, np.float64) * scale_out))
    return np.clip(y, -128, 127).astype(np.int8)


def rmsnorm(x, w, scale_in, scale_out, eps) -> np.ndarray:
    D = x.shape[1]
    ms = (np.asarray(x, np.int64) ** 2).sum(axis=1)
    r = rms_r(ms, D, scale_in, eps)
    return rms_apply(x, w[None, :], r[:, None], scale_out)


def moe_ffn(x, wg, w1, w2, k, scale_gate, scale1, scale2, relu):
    """MoE FFN 参考实现,x: [B, D] int8。每个 token 独立路由。"""
    B = x.shape[0]
    E = wg.shape[1]
    out = np.zeros((B, w2.shape[2]), np.int8)
    for b in range(B):
        xb = x[b].astype(np.int64)
        idx, g = route(xb @ wg.astype(np.int64), k, E, scale_gate)
        acc = None
        for j, e in enumerate(idx):
            h = requant(xb @ w1[e].astype(np.int64), scale1, relu)
            a = (h.astype(np.int64) @ w2[e].astype(np.int64)).astype(np.int32)
            acc = gacc(acc, g[j], a)
        out[b] = requant(acc, scale2)
    return out
