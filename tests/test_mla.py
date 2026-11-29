"""MLA(DeepSeek 的多头潜注意力,decode 吸收形式)在模拟芯片上真跑。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.frontend_ds import MLAShape, float_forward, quantize, random_weights
from tspc.models import causal_mask
from tspc.numerics import decode, encode
from tspc.specrun import LM, greedy


@pytest.fixture(scope="module")
def mla():
    S = MLAShape()
    W = random_weights(S, seed=1)
    calib = np.random.default_rng(2).integers(0, S.vocab, 32)
    return S, W, quantize(S, W, calib, lmax=24)            # quantize 内部会核对吸收形式 == 标准形式


def _inputs(qm, tokens, positions, n_vis, seed=0):
    rng = np.random.default_rng(seed)
    N = len(tokens)
    x = dict(qm.weights_for(qm.n_layers))
    x.update(qm.step_inputs(tokens, positions))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, :n_vis] = 1
    m[:, qm.lmax:] = causal_mask(N, 0)
    x["mask"] = m
    for l in range(qm.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 100, (qm.lmax, qm.kvd)), "e4m3")
    return x


def test_mla_byte_exact(mla):
    S, W, qm = mla
    text = qm.mlir(3)
    x = _inputs(qm, [3, 17, 40], [5, 6, 7], n_vis=5)
    c = compile_mlir(text)
    assert c.info is not None and c.info["layers"] == S.n_layers          # 两层结构相同:层模板复用
    out, st = run(c, x)
    ref = reference_all(text, x)
    assert set(out) == set(ref) == {"out", "out1", "out2"}               # logits + 每层一行潜向量
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
    # KV cache 只存一份潜向量:没有单独的 V cache 预置
    names = {p[3] for p in c.binary.preloads}
    assert "kcL0" in names and not any(n.startswith("vc") for n in names)


def test_mla_fp8_close_to_float(mla):
    """FP8 量化 + 吸收形式的整段前向(prefill 一次算完)与 float 标准形式的 logits 接近。"""
    S, W, qm = mla
    toks = list(np.random.default_rng(5).integers(0, S.vocab, 8))
    ref_f = float_forward(S, W, toks)
    text = qm.mlir(len(toks))
    x = _inputs(qm, toks, list(range(len(toks))), n_vis=0)
    q = decode(reference_all(text, x)["out"], "e4m3") * qm.act["logits"]
    cos = [float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(q, ref_f)]
    assert min(cos) > 0.98, cos
    assert np.mean(q.argmax(-1) == ref_f.argmax(-1)) >= 0.75


def test_mla_decode_loop_on_chip(mla):
    """完整 decode 循环在模拟芯片上跑:单个潜向量 cache,结果与 numpy 参考逐 token 一致。"""
    S, W, qm = mla
    prompt = [1, 2, 3, 4]
    chip = greedy(LM(qm, check=True), prompt, 4)
    ref = greedy(LM(qm, backend="ref"), prompt, 4)
    assert chip.tokens == ref.tokens
    assert chip.target_cycles > 0
