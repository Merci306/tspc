"""参考实现的矩阵乘放到 GPU 上做,结果与 numpy 逐位相同(大模型的参考实现解码用;8B 一次前向从约 10 s 降到零点几秒)。

做法:x 的整数单位(FP8 码字 × 2^9,|x| < 2^20)拆成 3 个平衡的 7 位“数字” d0 + 128·d1 + 16384·d2(每个在 [-64, 63]),
各与 int8 权重做一次 int8 × int8 -> int32 的矩阵乘(torch._int_mm,张量核)。
单次累加的上界 64 × 128 × K,K ≤ 2^17 时小于 2^31,int32 不会溢出;三项在 int64 里合并,结果是精确整数。
权重按对象缓存在显存里(8B 的 int8 权重约 8 GB)。
"""
import numpy as np

from . import numerics

_W = {}
_DEV = None


def _weight(w):
    import torch
    hit = _W.get(id(w))
    if hit is not None and hit[0] is w:
        return hit[1]
    t = torch.from_numpy(np.ascontiguousarray(np.asarray(w, np.int8))).to(_DEV)
    _W[id(w)] = (w, t)
    return t


def int8_matmul(ux, w, fw):
    """ux:x 的整数单位 [M, K](int64);w:int8 码字 [K, N]。返回 float64 的精确累加值,做不了时返回 None。"""
    import torch
    if fw != "i8" or ux.ndim != 2 or w.ndim != 2:
        return None
    M, K = ux.shape
    N = w.shape[1]
    if K % 8 or N % 8 or K > 1 << 17 or K < 16 or (M and int(np.abs(ux).max()) >= 1 << 20):
        return None
    if M == 0:
        return np.zeros((0, N))
    digits, r = [], np.asarray(ux, np.int64)
    for _ in range(3):
        d = (r + 64) % 128 - 64
        digits.append(d)
        r = (r - d) // 128
    Mp = max(32, -(-M // 8) * 8)                      # _int_mm 要求行数 > 16
    X = np.zeros((3, Mp, K), np.int8)
    for i, d in enumerate(digits):
        X[i, :M] = d
    acc = torch._int_mm(torch.from_numpy(X.reshape(3 * Mp, K)).to(_DEV), _weight(w)).view(3, Mp, N)[:, :M]
    acc = acc.to(torch.int64)
    tot = acc[0] + acc[1] * 128 + acc[2] * 16384
    return tot.cpu().numpy().astype(np.float64)       # |累加值| < 2^20 · 2^7 · 2^17 < 2^53,转 float64 精确


def enable(device="cuda:0") -> bool:
    """装上 GPU 版矩阵乘;没有 CUDA 时返回 False(参考实现照旧用 numpy)。"""
    global _DEV
    try:
        import torch
        if not torch.cuda.is_available():
            return False
    except ImportError:
        return False
    _DEV = device
    numerics.MATMUL_HOOK = int8_matmul
    return True


def disable():
    numerics.MATMUL_HOOK = None
    _W.clear()
