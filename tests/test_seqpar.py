"""序列并行注意力:位置切到多颗芯片各算各的(两遍 softmax),再按 log-sum-exp 合并。"""
import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, run
from tspc.driver import reference_all
from tspc.models import attn_text, causal_mask


def float_attention(x, B, H, KVH, hd, scale_qk=5e-5):
    """精确的 float 注意力(int8 码字即数值;scale_out = 1/127 时输出 = 加权平均的 v)。"""
    K = np.concatenate([x["kc"], x["kn"]]).astype(float)
    Vv = np.concatenate([x["vc"], x["vn"]]).astype(float)
    q = x["q"].astype(float)
    out = np.zeros((B, H * hd))
    for b in range(B):
        for h in range(H):
            g = h // (H // KVH)
            z = K[:, g * hd:(g + 1) * hd] @ q[b, h * hd:(h + 1) * hd] * scale_qk
            z = np.where(x["mask"][b, :len(z)] != 0, z, -np.inf)
            p = np.exp(z - z.max())
            out[b, h * hd:(h + 1) * hd] = p / p.sum() @ Vv[:, g * hd:(g + 1) * hd]
    return out


@pytest.mark.parametrize("S,B,H,KVH,hd,Lc,dead", [
    (2, 1, 8, 2, 128, 700, 0),
    (2, 1, 8, 8, 40, 300, 160),       # 第 0 段整段被 mask(lse = -inf,合并权重为 0)
    (4, 2, 8, 8, 40, 600, 0),
    (8, 1, 16, 4, 64, 2000, 0),
])
def test_seq_parallel_attention(S, B, H, KVH, hd, Lc, dead):
    text = attn_text(B, H, KVH, hd, Lc, shards=S)
    x = random_inputs(text, seed=S)
    m = causal_mask(B, Lc)
    m[:, :dead] = 0
    x["mask"] = m
    c = compile_mlir(text, n_chips=S, tp=S)
    out, st = run(c, x)
    ref = reference_all(text, x)["out"]
    assert np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan
    assert st.n_chips == S
    # 与精确的 float 注意力比:分段后的误差与不分段(单芯片)相当 —— 两者的量化误差来源相同,只是各段用各自的最大值
    t1 = attn_text(B, H, KVH, hd, Lc)
    one = reference_all(t1, x)["out"].astype(float)
    exact = float_attention(x, B, H, KVH, hd)
    e_sp, e_one = np.abs(ref - exact), np.abs(one - exact)
    assert e_sp.mean() < 1.3 * e_one.mean() + 0.05, (e_sp.mean(), e_one.mean())
    assert e_sp.max() < 1.5 * e_one.max() + 1, (e_sp.max(), e_one.max())
    if Lc >= 2000:                    # 长上下文:位置分到 8 颗芯片,注意力明显变快
        c1 = compile_mlir(t1)
        assert c.sched.makespan < 0.5 * c1.sched.makespan, (c.sched.makespan, c1.sched.makespan)


@pytest.mark.parametrize("S,B,H,KVH,hd,Lc", [(1, 4, 96, 8, 32, 200), (1, 16, 32, 8, 40, 100), (2, 8, 64, 8, 32, 300)])
def test_query_tiling(S, B, H, KVH, hd, Lc):
    """B·H > 320:query 按 320 个一组各算各的(验证很多 token 时需要),可以与序列并行组合。"""
    assert B * H > 320
    text = attn_text(B, H, KVH, hd, Lc, shards=S)
    x = random_inputs(text, seed=B)
    x["mask"] = causal_mask(B, Lc)
    c = compile_mlir(text, n_chips=S, tp=S)
    out, st = run(c, x)
    ref = reference_all(text, x)["out"]
    assert np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan
    if S == 1:
        exact = float_attention(x, B, H, KVH, hd)
        assert np.abs(ref - exact).mean() < 1.0
