"""Qwen3-Next 式混合模型(3 层 Gated DeltaNet + 1 层全注意力)在模拟芯片上真跑。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.frontend_qwen import HybridShape, float_forward, quantize, random_weights
from tspc.models import causal_mask
from tspc.numerics import decode
from tspc.specrun import LM, greedy, spec_chain


@pytest.fixture(scope="module")
def hyb():
    S = HybridShape()
    W = random_weights(S, seed=3)
    calib = np.random.default_rng(4).integers(0, S.vocab, 24)
    return S, W, quantize(S, W, calib, lmax=24)


def test_hybrid_byte_exact(hyb):
    S, W, qm = hyb
    N = 3
    text = qm.mlir(N)
    x = dict(qm.weights_for(S.n_layers))
    x.update(qm.step_inputs([7, 8, 9], [0, 1, 2]))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, qm.lmax:] = causal_mask(N, 0)
    x["mask"] = m
    rng = np.random.default_rng(0)
    for nm, kind, shape, dt in LM(qm, backend="ref").spec:     # 非零的初始状态 / 卷积历史 / KV cache
        x[nm] = (rng.normal(0, 0.2, shape).astype(np.float32) if kind == "state"
                 else rng.integers(-100, 100, shape).astype(np.int8))
    c = compile_mlir(text)
    out, st = run(c, x)
    ref = reference_all(text, x)
    assert set(out) == set(ref) and len(ref) == 1 + 2 * S.n_layers
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert out["out2"].dtype == np.float32                       # 第 0 层(GDN)的新状态
    assert st.cycles == c.sched.makespan


def test_hybrid_fp8_close_to_float(hyb):
    """FP8 + float32 状态的整段前向(零初始状态)与 float 前向的 logits 接近。
    阈值比纯注意力模型(cos ≈ 0.99)宽:排查结论(给定相同输入时芯片上的 GDN 与 float64 一致到 cos ≥ 0.9994)
    是输出端逐 head 的门控 RMSNorm:eps = 1e-6 时它在 o≈0 附近近似阶跃函数,输入一点噪声就能让整个 head 翻符号。
    把 eps 改成 1e-3,全部 FP8 就能到 cos 0.99;反过来全部激活 16 位、eps 不变,最差的位置仍只有 0.87。"""
    S, W, qm = hyb
    toks = list(np.random.default_rng(6).integers(0, S.vocab, 8))
    ref_f = float_forward(S, W, toks)
    lm = LM(qm, backend="ref")
    logits, _ = lm.forward(toks, [list(range(i + 1)) for i in range(len(toks))], positions=list(range(len(toks))))
    q = logits * qm.act["logits"]
    cos = [float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(q, ref_f)]
    assert np.mean(cos) > 0.95 and min(cos) > 0.85, cos


def test_hybrid_decode_on_chip(hyb):
    """逐 token decode:GDN 的状态与卷积历史由 host 换入换出,注意力层的 KV cache 追加;与 numpy 参考逐 token 一致。"""
    S, W, qm = hyb
    chip = greedy(LM(qm, check=True), [1, 2, 3], 4)
    ref = greedy(LM(qm, backend="ref"), [1, 2, 3], 4)
    assert chip.tokens == ref.tokens


def test_hybrid_chain_specdec(hyb):
    """GDN 投机解码:程序返回每个 token 之后的状态([N·dk, H·dv]),host 按接受长度取对应的那份;
    drafter(目标模型的第 0 层 + 共享 head,也是 GDN)按快照回滚。输出与目标模型逐 token 贪心解码完全一致。"""
    S, W, qm = hyb
    prompt, n = [1, 2, 3], 12
    ref = greedy(LM(qm, backend="ref"), prompt, n)
    sd = spec_chain(LM(qm, check=True), LM(qm, n_layers=1, check=True), prompt, n, k=3)    # 模拟芯片,逐步对拍
    assert sd.tokens == ref.tokens
    assert any(a < 4 for a in sd.accepted)                       # 出现过部分接受(状态真的回滚了)
    full = spec_chain(LM(qm, backend="ref"), LM(qm, backend="ref"), prompt, n, k=3)    # drafter = 目标模型:全部接受
    assert full.tokens == ref.tokens and all(a == 4 for a in full.accepted[:-1])
