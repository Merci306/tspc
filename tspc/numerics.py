"""数值语义的唯一定义:模拟器(硬件行为)和 numpy 参考实现都调用这里,保证两边口径一致。

约定:
  * rint = 四舍六入五取偶;所有 int8 结果都 clip 到 [-128, 127]
  * 浮点中间量:重量化用 float64,MoE 的 gate 与加权累加用 float32(模拟 VXM 的 fp32 ALU)
  * top-k 并列时取下标小的专家
"""
import numpy as np


def requant(x, scale: float, relu: bool = False, fo: str = "i8") -> np.ndarray:
    """y = encode(x · scale);x 为实数累加值(整数格式时就是整数)。"""
    y = np.asarray(x, dtype=np.float64) * scale
    if fo == "i8":
        y = np.rint(y)
    if relu:
        y = np.maximum(y, 0)
    return encode(y, fo)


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


# ---- 8 位编码:张量在 stream / SRAM 上一律是 8 位码字(以 int8 存放),格式决定码字的含义 ----
#   "i8"   码字就是有符号整数
#   "e4m3" / "e5m2"  码字是 FP8 的位模式
# 矩阵单元把码字换成“整数单位”精确累加:e4m3 的值都是 2^-9 的整数倍,e5m2 都是 2^-16 的整数倍
UNIT_SHIFT = {"i8": 0, "e4m3": 9, "e5m2": 16}


def _fp8_table(fmt):
    mbits = FORMATS[fmt][0]
    ebits = 7 - mbits
    bias = 2 ** (ebits - 1) - 1
    vals = np.zeros(256)
    for code in range(256):
        s, e, m = code >> 7, (code >> mbits) & (2 ** ebits - 1), code & (2 ** mbits - 1)
        v = (m / 2 ** mbits) * 2.0 ** (1 - bias) if e == 0 else (1 + m / 2 ** mbits) * 2.0 ** (e - bias)
        if v > FORMATS[fmt][2]:                       # NaN / inf 码字:不会被编码器产生,按 0 处理
            v = 0.0
        vals[code] = -v if s else v
    return vals


_DEC = {f: _fp8_table(f) for f in ("e4m3", "e5m2")}
_POS = {f: (np.unique(_DEC[f][:128]), None) for f in _DEC}
_POS = {f: (v, np.array([int(np.where(_DEC[f][:128] == x)[0][0]) for x in v])) for f, (v, _) in _POS.items()}


def decode(codes, fmt: str) -> np.ndarray:
    """码字 -> 实数(float64)。"""
    c = np.asarray(codes)
    if fmt == "i8":
        return c.astype(np.float64)
    if fmt == "e4m3x2":                         # 16 位:低字节 hi、高字节 lo,值 = hi + lo/16
        hi, lo = split16(c)
        return _DEC["e4m3"][hi.view(np.uint8)] + _DEC["e4m3"][lo.view(np.uint8)] / 16.0
    return _DEC[fmt][c.astype(np.int8).view(np.uint8)]


# ---- 16 位激活(“双 E4M3”,IR 里写作 bf16):x ≈ hi + lo/16,hi = E4M3(x),lo = E4M3(16·(x − hi))
#      约 8 位有效位(与 BF16 相当),保留 FP8 的动态范围;存储 / 传输是两个 8 位平面(两个 tile 组)
def split16(codes):
    c = np.asarray(codes).astype(np.int64) & 0xFFFF
    return (c & 0xFF).astype(np.uint8).view(np.int8), (c >> 8).astype(np.uint8).view(np.int8)


def pair16(hi, lo) -> np.ndarray:
    """两个 8 位平面 -> 16 位码字(int16 存放)。"""
    h = np.asarray(hi, np.int8).view(np.uint8).astype(np.int64)
    l_ = np.asarray(lo, np.int8).view(np.uint8).astype(np.int64)
    return (h | (l_ << 8)).astype(np.uint16).view(np.int16)


def plane16(codes, part: int) -> np.ndarray:
    return split16(codes)[part]


def units(codes, fmt: str) -> np.ndarray:
    """码字 -> 整数单位(int64):值 × 2^UNIT_SHIFT[fmt],对 FP8 也是精确整数。"""
    if fmt == "i8":
        return np.asarray(codes).astype(np.int64)
    return np.rint(decode(codes, fmt) * 2.0 ** UNIT_SHIFT[fmt]).astype(np.int64)


def encode(x, fmt: str) -> np.ndarray:
    """实数 -> 码字(int8 存放):i8 就近取偶并饱和;FP8 就近取偶、带次正规数、饱和。"""
    x = np.asarray(x, np.float64)
    if fmt == "i8":
        return np.clip(np.rint(x), -128, 127).astype(np.int8)
    if fmt == "e4m3x2":
        hi = encode(x, "e4m3")
        lo = encode((x - _DEC["e4m3"][hi.view(np.uint8)]) * 16.0, "e4m3")
        return pair16(hi, lo)
    r = fp_round(x, fmt)
    vals, codes = _POS[fmt]
    c = codes[np.searchsorted(vals, np.abs(r))]
    c = np.where((r < 0) & (c != 0), c | 0x80, c)
    return c.astype(np.uint8).view(np.int8)


_WCACHE = {}            # 权重的 float64 整数单位(参考实现反复用同一份权重;按对象缓存,先进先出)
WCACHE_BYTES = 96 << 30  # 缓存上限(8B 模型的全部权重展开成 float64 约 61 GB)


def _wunits(w, fw):
    key = (id(w), fw)
    hit = _WCACHE.get(key)
    if hit is not None and hit[0] is w:
        return hit[1], hit[2]
    u = units(w, fw).astype(np.float64)
    m = float(np.abs(u).max()) if u.size else 0.0
    if u.nbytes * 4 >= WCACHE_BYTES:
        return u, m
    _WCACHE.pop(key, None)
    while _WCACHE and sum(e[1].nbytes for e in _WCACHE.values()) + u.nbytes > WCACHE_BYTES:
        del _WCACHE[next(iter(_WCACHE))]
    _WCACHE[key] = (w, u, m)
    return u, m


MATMUL_HOOK = None      # 可选的精确整数矩阵乘加速(tspc.gpu_ref.enable() 装上 GPU int8 版):hook(整数单位 x, w, fw) -> 累加值或 None


def matmul_real(x, fx: str, w, fw: str) -> np.ndarray:
    """x·w 的精确实数结果(按整数单位相乘累加,再乘回 2 的幂;用于参考实现)。
    累加值的上界 max|x|·max|w|·K 小于 2^53 时用 float64 的 BLAS(整数运算仍逐位精确,快得多),否则用 int64。
    装了 MATMUL_HOOK 时先交给它(它必须逐位精确,做不了就返回 None)。"""
    ux = units(x, fx)
    if MATMUL_HOOK is not None:
        acc = MATMUL_HOOK(ux, w, fw)
        if acc is not None:
            return acc * 2.0 ** -(UNIT_SHIFT[fx] + UNIT_SHIFT[fw])
    uw, mw = _wunits(w, fw)
    if float(np.abs(ux).max(initial=0)) * mw * max(1, uw.shape[0]) < 2.0 ** 53:
        acc = ux.astype(np.float64) @ uw
    else:
        acc = (ux @ units(w, fw)).astype(np.float64)
    return acc * 2.0 ** -(UNIT_SHIFT[fx] + UNIT_SHIFT[fw])


def kshard_rows(K: int, S: int, s: int, tile: int = 320, block: int = 0) -> list:
    """行切分第 s 段的行号:block > 0 时是连续的 [s·block, (s+1)·block);否则 K 按 tile 行一块、第 kt 块归第 kt % S 段。"""
    if block:
        return list(range(s * block, min(K, (s + 1) * block)))
    return [k for k in range(K) if (k // tile) % S == s]


def _weight_units(w, fw: str) -> np.ndarray:
    """权重码字 -> 整数单位:支持普通 8 位权重或 NVFP4 的 (wq, ws) 元组。"""
    if fw == "nvfp4":
        return nvfp4_units(w[0], w[1])
    return units(w, fw)


def matmul_kshards(x, fx: str, w, fw: str, S: int, tile: int = 320, block: int = 0) -> np.ndarray:
    """行切分(Megatron 式)矩阵乘的累加值:K 按 tile 行一块,第 kt 块归第 kt % S 段;每段的精确部分和
    舍入成 float32,再按段的顺序用 float32 相加。返回 float64 数组(值是那个 float32 和)。
    支持普通 8 位权重及 NVFP4 权重(fw="nvfp4", w=(wq, ws))。"""
    xu, wu = units(x, fx), _weight_units(w, fw)
    sh = 2.0 ** -(UNIT_SHIFT[fx] + UNIT_SHIFT[fw])
    K = xu.shape[1]
    total = None
    for s in range(S):
        rows = kshard_rows(K, S, s, tile, block)
        if not rows:                                # K 不足 S 块时这一段没有数据,不参与求和
            continue
        part = ((xu[:, rows] @ wu[rows]).astype(np.float64) * sh).astype(np.float32)
        total = part if total is None else (total + part).astype(np.float32)
    return total.astype(np.float64)


KFMT_PLANES = {"e4m3x2": 2, "e4m3": 1}


def kshard_headroom(S: int) -> float:
    """各段部分和编码前先除以 H = 2^ceil(log2 S):只保证 S 段之和在输出格式的范围内,单段可能大到 S 倍(互相抵消)。"""
    return float(2 ** max(0, (S - 1).bit_length()))


def kshard_out(x, fx: str, w, fw: str, S: int, scale, relu: bool, fo: str, pf: str, tile: int = 320,
               block: int = 0, r=None, bias=None) -> np.ndarray:
    """行切分、部分和用低精度传输:每段 v_s = 精确部分和 × scale(scale 是标量或逐通道向量,给了 r 时再乘 r[b]),
    编码成 pf(先除以 H = kshard_headroom(S) 防饱和;e4m3x2 两个字节平面 / e4m3 一个),解码后乘回 H、
    按段的顺序用 float32 相加,再加 bias·scale(若有)、relu、编码成输出格式。支持普通 8 位与 NVFP4 权重。"""
    xu, wu = units(x, fx), _weight_units(w, fw)
    sh = 2.0 ** -(UNIT_SHIFT[fx] + UNIT_SHIFT[fw])
    sc = np.asarray(scale, np.float32).astype(np.float64) if np.ndim(scale) else float(scale)
    rv = np.asarray(r, np.float32).astype(np.float64)[:, None] if r is not None else None
    H = kshard_headroom(S)
    K = xu.shape[1]
    total = None
    for s in range(S):
        rows = kshard_rows(K, S, s, tile, block)
        if not rows:
            continue
        v = (xu[:, rows] @ wu[rows]).astype(np.float64) * sh * sc
        if rv is not None:
            v = v * rv
        part = (decode(encode(v / H, pf), pf) * H).astype(np.float32)
        total = part if total is None else (total + part).astype(np.float32)
    acc = total.astype(np.float64)
    if bias is not None:
        acc = acc + np.asarray(bias, np.int64).astype(np.float64) * sc
    return requant(acc, 1.0, relu, fo)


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


# ---- NVFP4 权重:两个 E2M1 码字装一个字节,沿 K 每 16 行一个 E4M3 块 scale ----
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
UNIT_SHIFT["nvfp4"] = 10                    # e2m1 是 0.5 的整数倍(×2),块 scale 是 2^-9 的整数倍:乘积 × 2^10 为整数
NVFP4_BLOCK = 16


def fp4_units(nib) -> np.ndarray:
    """4 位码字(低 3 位查 E2M1 表,第 4 位是符号)-> 值 × 2 的整数。"""
    n = np.asarray(nib).astype(np.int64) & 0xF
    v = np.rint(E2M1[n & 7] * 2).astype(np.int64)
    return np.where(n & 8, -v, v)


def unpack_fp4(packed):
    """[R, N] 字节 -> [2R, N] 个 4 位码字(低 4 位在前)。"""
    p = np.asarray(packed, np.int8).view(np.uint8).astype(np.int64)
    out = np.empty((p.shape[0] * 2,) + p.shape[1:], np.int64)
    out[0::2], out[1::2] = p & 0xF, p >> 4
    return out


def nvfp4_row_units(packed_row, scale_row):
    """一个打包向量 + 它所在块的 E4M3 scale 向量 -> 两行权重的整数单位(装进 MXM 的值)。"""
    p = np.asarray(packed_row, np.int8).view(np.uint8).astype(np.int64)
    s = units(scale_row, "e4m3")
    return fp4_units(p & 0xF) * s, fp4_units(p >> 4) * s


def nvfp4_units(wq, ws) -> np.ndarray:
    """整张权重 [K, N] 的整数单位(K = 2·wq 的行数)。"""
    nib = unpack_fp4(wq)
    return fp4_units(nib) * np.repeat(units(ws, "e4m3"), NVFP4_BLOCK, axis=0)[:nib.shape[0]]


def matmul_nvfp4(x, fx: str, wq, ws) -> np.ndarray:
    """实数累加值(精确):units(x) @ units(W) · 2^-(ux + 10)。"""
    return (units(x, fx) @ nvfp4_units(wq, ws)).astype(np.float64) * 2.0 ** -(UNIT_SHIFT[fx] + UNIT_SHIFT["nvfp4"])


def nvfp4_encode(w, block: int = NVFP4_BLOCK):
    """w: [K, N](K 是归约维)-> (wq [⌈K/2⌉, N] int8, ws [⌈K/16⌉, N] E4M3 码字, 全局 scale g);W ≈ e2m1·ws·g。"""
    w = np.asarray(w, np.float64)
    K, N = w.shape
    Kp = -(-K // block) * block
    wb = np.pad(w, ((0, Kp - K), (0, 0))).reshape(Kp // block, block, N)
    g = max(float(np.abs(w).max()), 1e-30) / (448.0 * 6.0)            # 让块 scale 落在 E4M3 范围内
    sc = encode(np.maximum(np.abs(wb).max(1) / 6.0 / g, 2.0 ** -9), "e4m3")      # [Kp/16, N]
    sb = decode(sc, "e4m3")[:, None, :] * g
    v = fp_round(wb / sb, "e2m1")
    code = np.searchsorted(E2M1, np.abs(v)) | np.where(v < 0, 8, 0)
    code = code.reshape(Kp, N)
    wq = (code[0::2] | (code[1::2] << 4)).astype(np.uint8).view(np.int8)
    return wq, sc, g


def float32_from_planes(planes) -> np.ndarray:
    """4 个 int8 字节平面拼回 float32 向量(逐通道 scale 的存放方式与 int32 bias 相同)。"""
    return int32_from_planes(planes).view(np.float32)


def requant_pc(acc, scales, relu: bool = False, fo: str = "i8") -> np.ndarray:
    """逐通道重量化:y[j] = encode(acc[j] · scales[j])。acc 为实数累加值。"""
    y = np.asarray(acc, np.float64) * np.asarray(scales, np.float32).astype(np.float64)
    if fo == "i8":
        y = np.rint(y)
    if relu:
        y = np.maximum(y, 0)
    return encode(y, fo)


def rope_partner(D: int, hd: int) -> np.ndarray:
    """RoPE(rotate_half 形式)里每个 lane 的配对 lane:同一个 head 内前后两半互换。"""
    g = np.arange(D)
    j = g % hd
    return g - j + np.where(j < hd // 2, j + hd // 2, j - hd // 2)


def rope_apply(x, xs, cos8, sin8, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    """y = encode((x·cos8 + xs·sin8) / 127);xs = 配对 lane 的值,sin8 已带符号(前半为 -sin)。"""
    y = (decode(x, fa) * np.asarray(cos8, np.float64) + decode(xs, fa) * np.asarray(sin8, np.float64)) / 127.0
    return encode(y, fo)


def rope(x, cos8, sin8, hd: int, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    x = np.asarray(x)
    return rope_apply(x, x[:, rope_partner(x.shape[1], hd)], cos8, sin8, fa, fo)


def rope_tables(positions, n_heads: int, hd: int, theta: float = 10000.0):
    """host 侧:给每个 token 的位置生成 int8 的 cos / 带符号 sin 表,形状 [N, n_heads·hd]。"""
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)       # [hd/2]
    ang = np.asarray(positions, np.float64)[:, None] * inv[None, :]          # [N, hd/2]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=1)
    sin = np.concatenate([-np.sin(ang), np.sin(ang)], axis=1)
    c8 = np.clip(np.rint(cos * 127), -127, 127).astype(np.int8)
    s8 = np.clip(np.rint(sin * 127), -127, 127).astype(np.int8)
    return np.tile(c8, (1, n_heads)), np.tile(s8, (1, n_heads))


def shuffle(ins, perm) -> np.ndarray:
    """y[:, j] = concat(ins)[:, perm[j]],perm[j] = -1 填 0(码字原样搬运)。"""
    x = np.concatenate([np.asarray(v, np.int8) for v in ins], axis=1)
    p = np.asarray(perm)
    y = x[:, np.maximum(p, 0)]
    y[:, p < 0] = 0
    return y


def add2(a, b, scale_a: float, scale_b: float, fa: str = "i8", fb: str = "i8", fo: str = "i8") -> np.ndarray:
    return encode(decode(a, fa) * scale_a + decode(b, fb) * scale_b, fo)


def lut(x, table) -> np.ndarray:
    t = np.asarray(table, dtype=np.int8)
    return t[np.asarray(x, np.int16) + 128]


def make_lut(fn, scale_in: float, scale_out: float, fa: str = "i8", fo: str = "i8") -> list[int]:
    """把任意标量函数做成 8 位码字 -> 8 位码字的查找表:表的第 i 项对应码字 i-128。
    y = encode(fn(decode(x)·scale_in) / scale_out)。"""
    codes = (np.arange(256) - 128).astype(np.int8)
    with np.errstate(over="ignore"):
        ys = fn(decode(codes, fa) * scale_in) / scale_out
    return encode(ys, fo).tolist()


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


def mul2(a, b, scale: float, fa: str = "i8", fb: str = "i8", fo: str = "i8") -> np.ndarray:
    return encode(decode(a, fa) * decode(b, fb) * scale, fo)


def perm_apply(ins, perm) -> np.ndarray:
    """SXM lane 置换:out[i] = concat(ins)[perm[i]],perm[i] < 0 填 0。"""
    cat = np.concatenate([np.asarray(v, np.int8) for v in ins])
    idx = np.asarray(perm, np.int64)
    out = np.zeros(len(idx), np.int8)
    ok = idx >= 0
    out[ok] = cat[idx[ok]]
    return out


# ---- 注意力 softmax(两遍,逐 lane、float32;沿位置 n 顺序处理)----
#   第 1 遍 smax 求最大值;第 2 遍 sexp 直接产出未归一化的权重 e = rint(127·exp(z - m))(最大的一项恒为 127);
#   AV 之后再除以 l = Σe(整数,经 MXM 全 1 矩阵求和):输出 = requant(127·Σe·v / Σe, scale_out)。
#   旧的三遍做法先除以 l 再量化,l 一大绝大多数权重都被舍成 0 或 1;两遍做法量化的是 (0, 1] 里的值,更准
def score_z(parts, scale: float) -> np.ndarray:
    """parts:各 kv 分块的部分和(实数;都是 2 的负幂次的整数倍,float64 下精确)。"""
    s = np.sum([np.asarray(p, np.float64) for p in parts], axis=0)
    return s.astype(np.float32) * np.float32(scale)


def smax(m, z, mask):
    zm = np.where(np.asarray(mask) != 0, z, np.float32(-np.inf)).astype(np.float32)
    return zm if m is None else np.maximum(m, zm)


def ssum(l, z, m, mask):
    with np.errstate(invalid="ignore"):
        e = np.where(np.asarray(mask) != 0, np.exp(z - m), np.float32(0)).astype(np.float32)
    return e if l is None else (l + e).astype(np.float32)


def sexp(z, m, mask) -> np.ndarray:
    """第 2 遍:未归一化的权重 e = rint(127·exp(z - m)),int8,被 mask 的位置为 0。"""
    with np.errstate(invalid="ignore"):
        e = np.where(np.asarray(mask) != 0, np.exp(z - m), np.float32(0)).astype(np.float32)
    return np.clip(np.rint(e * np.float32(127)), 0, 127).astype(np.int8)


def shard_ranges(NL: int, S: int):
    """序列并行:NL 个位置均分成 S 段连续区间(每段非空要求 NL ≥ S)。"""
    return [(i * NL // S, (i + 1) * NL // S) for i in range(S)]


def lse_of(m, le) -> np.ndarray:
    """一段位置的 log-sum-exp:lse = m + ln(Σe / 127)(float32;这段全被 mask 时为 -inf)。"""
    m, le = np.asarray(m, F32), np.asarray(le, F32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(le > 0, (m + np.log(le / F32(127))).astype(F32), F32(-np.inf)).astype(F32)


def f32_plane(x, byte: int) -> np.ndarray:
    return int32_byte_plane(np.asarray(x, np.float32).view(np.int32), byte)


def sp_stats(lses):
    """合并各段:每个 lane(query)的 M = max_i lse_i,s = Σ_i exp(lse_i - M)(float32,按段号顺序)。"""
    M = np.asarray(lses[0], F32)
    for x in lses[1:]:
        M = np.maximum(M, x)
    ok = np.isfinite(M)
    s = np.zeros_like(M)
    with np.errstate(invalid="ignore"):
        for x in lses:
            s = (s + np.where(ok, np.exp(np.asarray(x, F32) - M), F32(0))).astype(F32)
    return M, s


def sp_weight(lse, M, s) -> np.ndarray:
    """第 i 段的合并权重,量化成 int8:w_i = rint(127·exp(lse_i - M) / s)。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(np.isfinite(M), np.exp(np.asarray(lse, F32) - M), F32(0)).astype(F32)
        w = np.where(s > 0, np.rint(a / np.where(s > 0, s, F32(1)) * F32(127)), F32(0))
    return np.clip(w, 0, 127).astype(np.int8)


def sp_combine(ys, ws, fy: str = "i8", fo: str = "i8") -> np.ndarray:
    """各段已归一化的输出按权重合并:y = Σ w_i·y_i / Σ w_i(权重已广播到输出 lane)。"""
    num = sum(np.asarray(w, np.float64) * decode(y, fy) for y, w in zip(ys, ws))
    den = sum(np.asarray(w, np.float64) for w in ws)
    with np.errstate(invalid="ignore", divide="ignore"):
        return encode(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), fo)


def anorm(o_units, ush: int, l_units, scale_out: float, fo: str = "i8") -> np.ndarray:
    """AV 之后归一化:y = requant(127 · o / l, scale_out);l = Σe(整数,所有 lane 相同);l = 0(全被 mask)时输出 0。"""
    o = np.asarray(o_units, np.float64) * 2.0 ** -ush
    l = np.asarray(l_units, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(l > 0, 127.0 * o / np.where(l > 0, l, 1.0), 0.0)
    return requant(y, scale_out, fo=fo)


def sprob(z, m, l, mask) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(np.asarray(mask) != 0, np.exp(z - m) / l, np.float32(0)).astype(np.float32)
        return np.clip(np.rint(p * np.float32(127)), 0, 127).astype(np.int8)


def attention(q, kc, vc, kn, vn, mask, H, KVH, hd, scale_qk, scale_out,
              fq: str = "i8", fk: str = "i8", fv: str = "i8", fo: str = "i8", shards: int = 1) -> np.ndarray:
    """注意力参考实现。q [B, H·hd];K = concat(kc, kn) [L, KVH·hd];mask [B, L]。张量都是码字,f* 是格式。
    shards > 1:序列并行 —— 位置分成 shards 段各自做两遍 softmax 注意力(各自的最大值、各自归一化),
    再按每段的 log-sum-exp 求 int8 合并权重,加权合并(与芯片上的做法逐位一致)。"""
    B = q.shape[0]
    K = units(np.concatenate([kc, kn]), fk)
    Vv = units(np.concatenate([vc, vn]), fv)
    qu = units(q, fq)
    sh_qk, sh_v = 2.0 ** -(UNIT_SHIFT[fq] + UNIT_SHIFT[fk]), 2.0 ** -UNIT_SHIFT[fv]
    L = K.shape[0]
    grp = H // KVH
    J = B * H
    s = np.zeros((L, J), np.float64)               # 分数的转置布局:每个位置一行,lane = (b, h)
    msk = np.zeros((L, J), np.int8)
    for b in range(B):
        for h in range(H):
            g = h // grp
            j = b * H + h
            s[:, j] = (K[:, g * hd:(g + 1) * hd] @ qu[b, h * hd:(h + 1) * hd]).astype(np.float64) * sh_qk
            msk[:, j] = mask[b, :L]
    zs = [score_z([s[n]], scale_qk) for n in range(L)]
    ys, lses = [], []
    for lo, hi in shard_ranges(L, shards):
        m = None
        for n in range(lo, hi):
            m = smax(m, zs[n], msk[n])
        E = np.stack([sexp(zs[n], m, msk[n]) for n in range(lo, hi)]).astype(np.int64)      # [段长, J]
        out = np.zeros((B, H * hd), np.int8)
        for b in range(B):
            for h in range(H):
                g, j = h // grp, b * H + h
                o = E[:, j] @ Vv[lo:hi, g * hd:(g + 1) * hd]
                out[b, h * hd:(h + 1) * hd] = anorm(o, UNIT_SHIFT[fv], E[:, j].sum(), scale_out, fo)
        ys.append(out)
        lses.append(lse_of(m, E.sum(0).astype(F32)))
    if shards == 1:
        return ys[0]
    M, ssum_ = sp_stats(lses)
    ws = [sp_weight(x, M, ssum_) for x in lses]
    lane_j = np.arange(H * hd) // hd
    res = np.zeros((B, H * hd), np.int8)
    for b in range(B):
        res[b] = sp_combine([y[b] for y in ys], [w[b * H + lane_j] for w in ws], fo, fo)
    return res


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


def rms_apply(x, w, r, scale_out: float, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    return encode(decode(x, fa) * np.asarray(w, np.float64) * (np.asarray(r, np.float64) * scale_out), fo)


# FP8 输入的 RMSNorm:x² 先编码成 E4M3(除以 SQ_SCALE 防溢出),再用全 1 矩阵求和
SQ_FMT, SQ_SCALE = "e4m3", 448.0


def sq_fp(x, fa: str) -> np.ndarray:
    v = decode(x, fa)
    return encode(v * v / SQ_SCALE, SQ_FMT)


def rmsnorm_head(x, w, hd: int, scale_in, scale_out, eps, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    """tsp.rmsnorm_head:每个 head 的 Σx² 与 RMSNorm 同法(int8 精确;FP8 用 E4M3 的 x²/SQ_SCALE),逐 lane 乘 w[d]·r。"""
    B, D = x.shape
    if fa == "i8":
        sq = np.asarray(x, np.int64) ** 2
    else:
        sq = decode(sq_fp(x, fa), SQ_FMT) * SQ_SCALE
    ms = sq.reshape(B, D // hd, hd).sum(-1)
    r = np.repeat(rms_r(ms, hd, scale_in, eps), hd, axis=1)
    return rms_apply(x, np.tile(np.asarray(w), D // hd)[None, :], r, scale_out, fa, fo)


def rms_rvec(x, scale_in, eps, fa: str = "i8") -> np.ndarray:
    """tsp.rms_r:每行一个 r(float32),与 RMSNorm 用的完全相同。"""
    D = x.shape[1]
    if fa == "i8":
        ms = (np.asarray(x, np.int64) ** 2).sum(axis=1)
    else:
        ms = decode(sq_fp(x, fa), SQ_FMT).sum(axis=1) * SQ_SCALE
    return rms_r(ms, D, scale_in, eps)


def rmsnorm(x, w, scale_in, scale_out, eps, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    D = x.shape[1]
    if fa == "i8":
        ms = (np.asarray(x, np.int64) ** 2).sum(axis=1)
    else:
        ms = decode(sq_fp(x, fa), SQ_FMT).sum(axis=1) * SQ_SCALE
    r = rms_r(ms, D, scale_in, eps)
    return rms_apply(x, w[None, :], r[:, None], scale_out, fa, fo)


def ln_stats(sx, sq, dim: int, scale_in: float, eps: float, exact: bool):
    """LayerNorm 的统计量:sx = Σx、sq = Σx²(码字的实数值)。exact(int8 输入)时两者是精确整数,
    方差按 (D·Σx² − (Σx)²)/D² 算,没有相消误差。返回 (μ, r),都是 float32。"""
    if exact:
        sx, sq = np.asarray(sx, np.int64), np.asarray(sq, np.int64)
        var = (dim * sq - sx * sx).astype(np.float64) / float(dim * dim)
    else:
        sx, sq = np.asarray(sx, np.float64), np.asarray(sq, np.float64)
        var = np.maximum(sq / dim - (sx / dim) ** 2, 0.0)
    mu = (np.asarray(sx, np.float64) / dim).astype(np.float32)
    r = (1.0 / np.sqrt(var * scale_in * scale_in + eps)).astype(np.float32)
    return mu, r


def ln_apply(x, w, b, mu, r, scale_out: float, scale_b: float, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    y = (decode(x, fa) - np.asarray(mu, np.float64)) * np.asarray(w, np.float64) * (np.asarray(r, np.float64) * scale_out)
    return encode(y + np.asarray(b, np.float64) * scale_b, fo)


def layernorm(x, w, b, scale_in, scale_out, scale_b, eps, fa: str = "i8", fo: str = "i8") -> np.ndarray:
    D = x.shape[1]
    if fa == "i8":
        xi = np.asarray(x, np.int64)
        sx, sq = xi.sum(axis=1), (xi ** 2).sum(axis=1)
    else:
        sx = decode(x, fa).sum(axis=1)
        sq = decode(sq_fp(x, fa), SQ_FMT).sum(axis=1) * SQ_SCALE
    mu, r = ln_stats(sx, sq, D, scale_in, eps, exact=(fa == "i8"))
    return ln_apply(x, w[None, :], b[None, :], mu[:, None], r[:, None], scale_out, scale_b, fa, fo)


# ---------------- Gated DeltaNet / 短卷积(float32;模拟器的 VXM 与参考实现调用同一组函数,保证逐位一致) ----------------
F32 = np.float32


def gdn_val(codes, fmt: str, s: float) -> np.ndarray:
    """码字 -> 实数(float32)。"""
    return (decode(codes, fmt) * s).astype(F32)


def gdn_acc(prev, kb, qb, S):
    """第 i 行的归约(按 i = 0, 1, ... 顺序累加):u += k_i·S_i,w += q_i·S_i,|k|² += k_i²,|q|² += q_i²,q·k += q_i·k_i。
    kb、qb 是第 i 个分量广播到该 head 所有 dv 个 lane 上的值。"""
    if prev is None:
        z = np.zeros_like(S, F32)
        prev = [z, z, z, z, z]
    u, w, nk, nq, qk = prev
    return [u + kb * S, w + qb * S, nk + kb * kb, nq + qb * qb, qk + qb * kb]


def gdn_gate(a, b, alog, dtb):
    """α = exp(-exp(A_log)·softplus(a + dt_bias)),β = sigmoid(b)(softplus 阈值 20,同 torch)。"""
    x = (a + dtb).astype(F32)
    sp = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, F32(20))))).astype(F32)
    alpha = np.exp((-np.exp(alog) * sp).astype(F32)).astype(F32)
    beta = (1 / (1 + np.exp(-b))).astype(F32)
    return alpha, beta


def gdn_mix(acc, alpha, beta, v, dk: int):
    """l2norm 化成每个 head 的标量:k̂ = k·rk,q̂ = q·rq;返回 (rk·δ, o)。
    δ = β·(v - α·k̂ᵀS),o = α·q̂ᵀS + (q̂·k̂)·δ(先衰减再更新,o 用的是更新后的状态)。"""
    u, w, nk, nq, qk = acc
    rk = (1 / np.sqrt(nk + F32(1e-6))).astype(F32)
    rq = (1 / np.sqrt(nq + F32(1e-6)) / np.sqrt(F32(dk))).astype(F32)
    delta = (beta * (v - alpha * u * rk)).astype(F32)
    o = (alpha * w * rq + (qk * rq * rk) * delta).astype(F32)
    return (rk * delta).astype(F32), o


def gdn_upd(S, kb, alpha, dsc):
    """S_i ← α·S_i + k̂_i·δ。"""
    return (alpha * S + kb * dsc).astype(F32)


def gdn_sq(o, s_o: float) -> np.ndarray:
    """(o/s_o)²/SQ_SCALE 编码成 E4M3,经 MXM 块对角全 1 矩阵求每个 head 的平方和(整数单位精确累加)。"""
    x = np.asarray(o, np.float64) / s_o
    return encode(x * x / SQ_SCALE, SQ_FMT)


def gdn_norm(o, ms_units, ush: int, z, fz: str, sz: float, w, sw: float, s_o: float, eps: float, dv: int,
             so: float, fo: str) -> np.ndarray:
    """门控 RMSNorm:y = o / sqrt(mean_head(o²) + eps) · w · silu(z),编码成输出格式。"""
    ms = np.asarray(ms_units, np.float64) * 2.0 ** -ush * SQ_SCALE * s_o * s_o / dv
    zz = decode(z, fz) * sz
    y = np.asarray(o, np.float64) / np.sqrt(ms + eps) * (np.asarray(w, np.float64) * sw) * (zz / (1 + np.exp(-zz)))
    return encode(y / so, fo)


def conv_acc(acc, rows, wrows, sx: float, sw: float, fa: str = "i8"):
    """因果深度卷积的累加:acc += Σ_t x_t·w_t(float32,按 t 顺序逐项累加;acc = None 表示从 0 开始)。"""
    acc = np.zeros(len(rows[0]), F32) if acc is None else acc
    for x, w in zip(rows, wrows):
        acc = (acc + gdn_val(x, fa, sx) * (np.asarray(w, F32) * F32(sw))).astype(F32)
    return acc


def conv_out(acc, so: float, silu: bool, fo: str = "i8"):
    if silu:
        acc = (acc / (1 + np.exp(-acc))).astype(F32)
    return encode(np.asarray(acc, np.float64) / so, fo)


def conv_apply(rows, wrows, sx: float, sw: float, so: float, silu: bool, fa: str = "i8", fo: str = "i8"):
    """因果深度卷积的一行输出:Σ_t x_t·w_t(float32,按 t 顺序累加),可选 SiLU,编码成输出格式。
    芯片上 K 大时分成若干组(每组一条 VXM 指令)经累加器 slot 接力,逐项累加顺序不变,结果逐位相同。"""
    return conv_out(conv_acc(None, rows, wrows, sx, sw, fa), so, silu, fo)


def conv_window(n: int, K: int, parents=None, dil: int = 1) -> list:
    """第 n 个新 token 的卷积窗口在 [hist((K-1)·dil 行) | x] 里的下标(从旧到新)。parents 给定时沿祖先链取,
    祖先不够 K-1 个就用历史行补。dil:膨胀(Engram 的短卷积 = 最大 n-gram 长度),抽头间隔 dil 个位置。"""
    if parents is None:
        return [n + t * dil for t in range(K)]
    if dil != 1:
        raise ValueError("树式投机解码的卷积暂不支持膨胀")
    path = [n]
    while len(path) < K and parents[path[-1]] >= 0:
        path.append(int(parents[path[-1]]))
    m = K - len(path)
    return [K - 1 - m + j for j in range(m)] + [K - 1 + p for p in reversed(path)]


def conv1d(x, hist, w, sx, sw, so, silu, fa="i8", fo="i8", parents=None, dil=1):
    xx = np.concatenate([np.asarray(hist), np.asarray(x)], 0)
    K = w.shape[0]
    return np.stack([conv_apply([xx[i] for i in conv_window(n, K, parents, dil)], [w[t] for t in range(K)], sx, sw, so,
                                silu, fa, fo) for n in range(x.shape[0])])


# ---------------- Engram 门控(DeepSeek V4.1 的 n-gram 条件记忆;语义见 tsp.engram_gate) ----------------
def gate_prod(a, b, fa: str, fb: str) -> np.ndarray:
    """逐元素乘积 a·b / SQ_SCALE 编码成 E4M3(之后经 MXM 全 1 矩阵求和,整数单位精确累加;同 FP8 的 RMSNorm)。"""
    return encode(decode(a, fa) * decode(b, fb) / SQ_SCALE, SQ_FMT)


def gate_val(units, ush: int, scale: float) -> np.ndarray:
    """s = Σ 乘积(MXM 整数单位)· 2^-ush · SQ_SCALE · scale;g = σ(sign(s)·√max(|s|, 1e-6))(float32)。"""
    s = np.asarray(units, np.float64) * 2.0 ** -ush * SQ_SCALE * scale
    z = np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def gate_apply(v, g, scale_out: float, fv: str, fo: str) -> np.ndarray:
    """u = v · g · scale_out,编码成输出格式(g 是每个 token 一个的 float32)。"""
    return encode(decode(v, fv) * (np.asarray(g, np.float32).astype(np.float64) * scale_out), fo)


def engram_gate(k, h, v, scale: float, scale_out: float, fk: str, fh: str, fv: str, fo: str) -> np.ndarray:
    """tsp.engram_gate 的参考实现:每个 token 一个门 g = σ(sgn·√|k·h·scale|),输出 v·g。"""
    ush = UNIT_SHIFT[SQ_FMT]
    units = (decode(gate_prod(k, h, fk, fh), SQ_FMT) * 2.0 ** ush).sum(axis=1)     # 整数,精确
    return gate_apply(v, gate_val(units, ush, scale)[:, None], scale_out, fv, fo)


def gdn(q, k, v, a, b, z, state, alog, dtb, w, H, KH, dk, dv, sc, fq="i8", fk="i8", fv="i8", fa="i8", fb="i8",
        fz="i8", fo="i8", all_states=False, parents=None):
    """tsp.gdn 的参考实现(按 token 依次递推),返回 (y [N, H·dv], 新状态 [dk, H·dv] float32)。
    all_states:返回每个 token 之后的状态,按 token 依次堆成 [N·dk, H·dv](投机解码按接受长度回滚用)。"""
    s_q, s_k, s_v, s_a, s_b, s_z, s_w, s_o, s_out, eps = sc
    grp, lanes = H // KH, H * dv
    hl = np.arange(lanes) // dv                     # 每个 lane 属于哪个 value head
    kl = (hl // grp) * dk                           # 对应 key head 的起始 lane
    S = np.asarray(state, F32).copy()
    alog_l, dtb_l = np.repeat(np.asarray(alog, F32), dv), np.repeat(np.asarray(dtb, F32), dv)
    w_l = np.tile(np.asarray(w), H)
    ush = UNIT_SHIFT[SQ_FMT]
    out = np.zeros((q.shape[0], lanes), np.int8)
    hist = []
    for n in range(q.shape[0]):
        if parents is not None:                  # 树:从父节点的状态继续(-1 = 输入状态)
            S = (np.asarray(state, F32) if parents[n] < 0 else hist[parents[n]]).copy()
        kb = [gdn_val(k[n][kl + i], fk, s_k) for i in range(dk)]
        qb = [gdn_val(q[n][kl + i], fq, s_q) for i in range(dk)]
        acc = None
        for i in range(dk):
            acc = gdn_acc(acc, kb[i], qb[i], S[i])
        alpha, beta = gdn_gate(gdn_val(a[n][hl], fa, s_a), gdn_val(b[n][hl], fb, s_b), alog_l, dtb_l)
        dsc, o = gdn_mix(acc, alpha, beta, gdn_val(v[n], fv, s_v), dk)
        su = units(gdn_sq(o, s_o), SQ_FMT).reshape(H, dv).sum(1)
        out[n] = gdn_norm(o, np.repeat(su, dv), ush, z[n], fz, s_z, w_l, s_w, s_o, eps, dv, s_out, fo)
        for i in range(dk):
            S[i] = gdn_upd(S[i], kb[i], alpha, dsc)
        hist.append(S.copy())
    return out, (np.concatenate(hist) if all_states else S)


# ---------------- 稀疏注意力的 indexer(DeepSeek V3.2 DSA / V4 CSA)----------------
def f32_key(x) -> np.ndarray:
    """float32 -> 保序的整数键(负数翻转低 31 位):整数大小顺序与浮点大小顺序一致,可直接交给 route 取 top-k。"""
    b = np.asarray(x, np.float32).view(np.int32).astype(np.int64)
    return np.where(b < 0, b ^ 0x7FFFFFFF, b)


def index_acc(acc, units, ush: int, scale: float, w_h: float):
    """第 h 个 indexer head:acc += w_h · ReLU(q_h·k_s · scale)(float32,按 head 顺序累加)。"""
    t = (np.asarray(units, np.float64) * 2.0 ** -ush * scale).astype(F32)
    acc = np.zeros_like(t) if acc is None else acc
    return (acc + F32(w_h) * np.maximum(t, F32(0))).astype(F32)


def index_key(acc, valid) -> np.ndarray:
    key = f32_key(acc)
    key[np.asarray(valid)[:len(key)] == 0] = np.iinfo(np.int32).min
    return key


def topk_merge(prev_pos, prev_key, key, k: int, off: int):
    """流式 top-k 的一步:已有的 k 个(位置, 键)与新 tile 的键(位置 off + lane)合并,按(键降序, 位置升序)取前 k 个。
    这个顺序是全序,所以逐 tile 合并的结果与一次对全部位置取 top-k 完全一致。"""
    pos = np.arange(len(key), dtype=np.int64) + off
    key = np.asarray(key, np.int64)
    if prev_pos is not None:
        pos, key = np.concatenate([np.asarray(prev_pos, np.int64), pos]), np.concatenate([np.asarray(prev_key, np.int64), key])
    o = np.lexsort((pos, -key))[:k]
    return pos[o], key[o]


def index_topk(qi, kit, valid, H, di, k, scale, head_w, fq="i8", fk="i8"):
    """tsp.topk_index 的参考实现:返回 [1, k] 个位置号。"""
    ush = UNIT_SHIFT[fq] + UNIT_SHIFT[fk]
    uk = units(kit, fk)                                          # uk: [di, S]
    out = []
    for b in range(qi.shape[0]):                                 # 每个 token 各选各的
        uq = units(qi[b], fq)
        acc = None
        for h in range(H):
            acc = index_acc(acc, uq[h * di:(h + 1) * di] @ uk, ush, scale, head_w[h])
        key = index_key(acc, valid[0])
        out.append(np.argsort(-key, kind="stable")[:k])
    return np.array(out, np.int32)


MOE_TILE = 320          # 专家张量并行切 F 的粒度(一个向量的列数)


def moe_ffn(x, wg, w1, w2, k, scale_gate, scale1, scale2, relu, shards: int = 1):
    """MoE FFN 参考实现,x: [B, D] int8。每个 token 独立路由。
    shards > 1(专家张量并行):F 按 320 列一块连续均分成 shards 段,每段 acc_c = Σ_j g_j·(h_j[F_c]·W2[e_j][F_c])
    (float32,按专家槽顺序),再按段的顺序相加。"""
    B = x.shape[0]
    E, F = wg.shape[1], w1.shape[2]
    FT = -(-F // MOE_TILE)
    cols = [(lo * MOE_TILE, min(hi * MOE_TILE, F)) for lo, hi in shard_ranges(FT, shards)]
    out = np.zeros((B, w2.shape[2]), np.int8)
    for b in range(B):
        xb = x[b].astype(np.int64)
        idx, g = route(xb @ wg.astype(np.int64), k, E, scale_gate)
        total = None
        for lo, hi in cols:
            acc = None
            for j, e in enumerate(idx):
                h = requant(xb @ w1[e][:, lo:hi].astype(np.int64), scale1, relu)
                a = (h.astype(np.int64) @ w2[e][lo:hi].astype(np.int64)).astype(np.int32)
                acc = gacc(acc, g[j], a)
            total = acc if total is None else (total + acc).astype(np.float32)
        out[b] = requant(total, scale2)
    return out
