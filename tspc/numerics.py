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
