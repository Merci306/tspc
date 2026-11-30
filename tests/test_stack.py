"""层模板复用(stack.py):重复的层只降级 + 调度一次,其余各层由链接器盖章生成。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.frontend_hf import LlamaShape, quantize
from tspc.models import LMConfig, block_text, causal_mask, lm_text, lm_weights
from tspc.numerics import encode
from tspc.stack import NotStackable, compile_stacked


def lm_inputs(cfg, N, seed=0):
    w = lm_weights(cfg)
    rng = np.random.default_rng(seed)
    inputs = {k: v for k, v in w.items() if k != "emb"}
    inputs["x"] = w["emb"][rng.integers(0, cfg.vocab, N)]
    m = np.zeros((N, cfg.lmax + N), np.int8)
    m[:, :10] = 1
    m[:, cfg.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(cfg.n_layers):
        inputs[f"kcL{l}"] = rng.integers(-128, 128, (cfg.lmax, cfg.kvd), dtype=np.int8)
        inputs[f"vcL{l}"] = rng.integers(-128, 128, (cfg.lmax, cfg.kvd), dtype=np.int8)
    return inputs


def check(text, inputs, c):
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    assert set(out) == set(ref)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan


@pytest.mark.parametrize("L,N", [(3, 1), (4, 3)])
def test_stacked_toy_lm(L, N):
    """各层的残差系数不同(res_scale),靠逐层替换立即数;结果与参考实现逐字节一致,周期数与整体编译相当。"""
    cfg = LMConfig(n_layers=L)
    text = lm_text(cfg, N)
    c = compile_mlir(text, reuse_layers=True)
    assert c.info is not None and c.info["layers"] == L
    check(text, lm_inputs(cfg, N), c)
    full = compile_mlir(text, reuse_layers=False)
    assert c.info["template_instr"] * L < full.sched.n_instr          # 真的只编译了一层
    assert c.sched.makespan <= 1.1 * full.sched.makespan
    offs = c.info["offsets"]
    assert all(b - a < c.info["layer_cycles"] for a, b in zip(offs, offs[1:]))     # 相邻层有重叠


def _tiny_llama(L=3, seed=0):
    S = LlamaShape(L, 320, 4, 2, 80, 640, 640, 1e-5, 10000.0)
    rng = np.random.default_rng(seed)
    g = lambda *s: rng.normal(0, 0.05, s).astype(np.float32)        # noqa: E731
    W = {"emb": g(S.vocab, S.d) * 20, "nf": 1 + g(S.d), "lm": g(S.vocab, S.d)}
    for l in range(L):
        W[l] = {"n1": 1 + g(S.d), "n2": 1 + g(S.d), "q": g(S.heads * S.head_dim, S.d), "k": g(S.kvd, S.d),
                "v": g(S.kvd, S.d), "o": g(S.d, S.heads * S.head_dim), "g": g(S.ffn, S.d), "u": g(S.ffn, S.d),
                "d": g(S.d, S.ffn)}
    return S, W, rng


def test_stacked_fp8_llama():
    """FP8 激活 + 逐通道 scale + RoPE + 各层不同的 SiLU 查找表 / norm / 残差 scale。"""
    S, W, rng = _tiny_llama()
    qm = quantize(S, W, rng.integers(0, S.vocab, 24), lmax=32)
    N = 2
    text = qm.mlir(N)
    inputs = dict(qm.weights_for(S.n_layers))
    inputs.update(qm.step_inputs([5, 9], [7, 8]))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, :7] = 1
    m[:, qm.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(S.n_layers):
        inputs[f"kcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
        inputs[f"vcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text, reuse_layers=True)
    assert c.info is not None and c.info["layers"] == S.n_layers
    check(text, inputs, c)


def test_not_stackable_falls_back():
    text = block_text(2, 320, 4, 2, 80, 640, 16)                   # 参数没有层号:不是“多层 + head”的形状
    with pytest.raises(NotStackable):
        compile_stacked(text)
    assert compile_mlir(text, reuse_layers=True).info is None


def test_structural_mismatch_falls_back():
    """第 1 层的一个矩阵乘多了 relu(非标量属性不同)-> 不能盖章,回退到整体编译,结果仍然正确。"""
    cfg = LMConfig(n_layers=2)
    N = 1
    text = lm_text(cfg, N)
    key = "<{scale = 6.000000e-04 : f64}>"
    parts = text.split(key)
    assert len(parts) > 8
    k = 7                                                           # 第 0 层有 7 个矩阵乘,第 8 个属于第 1 层
    text = key.join(parts[:k + 1]) + "<{scale = 6.000000e-04 : f64, relu}>" + key.join(parts[k + 1:])
    with pytest.raises(NotStackable, match="非标量属性"):
        compile_stacked(text)
    c = compile_mlir(text, reuse_layers=True)
    assert c.info is None
    check(text, lm_inputs(cfg, N), c)


def test_time_breakdown():
    """时间拆解:各类加起来等于总周期;层模板复用的结果里带着一层和 head 的拆解。"""
    from tspc.breakdown import breakdown
    cfg = LMConfig(n_layers=3)
    c = compile_mlir(lm_text(cfg, 1), reuse_layers=True)
    bd = breakdown(c.binary, c.sched.makespan)
    for key in ("unit", "op"):
        assert abs(sum(bd[key].values()) - c.sched.makespan) < 1e-6
    assert "装权重" in bd["unit"] and "矩阵乘" in bd["op"] and "注意力" in bd["op"]
    assert set(c.binary.nodes) >= {"matmul", "attn", "norm", "add"}
    assert c.info["template_breakdown"]["total"] == c.info["layer_cycles"]


def test_critical_path_sums():
    """关键路径:按类型、按来源算子两种拆法都恰好加到总周期;有矩阵乘、注意力两类来源。"""
    from tspc.breakdown import critical_path
    cfg = LMConfig(n_layers=1)
    c = compile_mlir(lm_text(cfg, 1))
    cp = critical_path(c.binary)
    for key in ("kind", "op"):
        assert abs(sum(cp[key].values()) - cp["total"]) < 1e-6
    assert all(v >= 0 for v in cp["kind"].values())
    assert {"矩阵乘", "注意力"} <= set(cp["op"])
