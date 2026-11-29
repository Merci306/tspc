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
