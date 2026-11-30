"""16 位激活(“双 E4M3”:hi + lo/16,IR 里写作 bf16),用于残差流。"""
import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, run
from tspc.driver import reference_all
from tspc.frontend_hf import float_forward, quantize
from tspc.models import causal_mask
from tspc.numerics import decode, encode


def test_e4m3x2_codec():
    x = np.random.default_rng(0).normal(0, 1, 20000) * np.exp2(np.random.default_rng(1).uniform(-5, 8, 20000))
    x = np.clip(x, -440, 440)
    big = np.abs(x) >= 2.0 ** -2
    r16 = np.abs(decode(encode(x, "e4m3x2"), "e4m3x2") - x)[big] / np.abs(x[big])
    r8 = np.abs(decode(encode(x, "e4m3"), "e4m3") - x)[big] / np.abs(x[big])
    assert r16.max() <= 2.0 ** -8 and r8.max() > 2.0 ** -5          # 约 8 位有效位 vs FP8 的 4 位
    assert encode(x, "e4m3x2").dtype == np.int16


@pytest.mark.parametrize("B,D", [(2, 320), (3, 500)])
def test_residual_block_bf16(B, D):
    """x(16 位)-> RMSNorm(16 位输入、FP8 输出)-> 矩阵乘 -> 残差加(16 位 + FP8 -> 16 位)。"""
    R, A, I = f"tensor<{B}x{D}xbf16>", f"tensor<{B}x{D}xf8E4M3FN>", f"tensor<{B}x{D}xi32>"
    text = f"""
func.func @blk(%x: {R}, %nw: tensor<{D}xi8>, %w: tensor<{D}x{D}xi8>, %s: tensor<{D}xf32>) -> {R} {{
  %c0 = arith.constant 0 : i32
  %n = "tsp.rmsnorm"(%x, %nw) <{{scale_in = 0.05 : f64, scale_out = 0.002 : f64, eps = 1.0e-5 : f64}}> : ({R}, tensor<{D}xi8>) -> {A}
  %e = tensor.empty() : {I}
  %z = linalg.fill ins(%c0 : i32) outs(%e : {I}) -> {I}
  %a = linalg.matmul ins(%n, %w : {A}, tensor<{D}x{D}xi8>) outs(%z : {I}) -> {I}
  %y = "tsp.requant_pc"(%a, %s) : ({I}, tensor<{D}xf32>) -> {A}
  %r = "tsp.add"(%x, %y) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : ({R}, {A}) -> {R}
  func.return %r : {R}
}}
"""
    x = random_inputs(text, seed=D)
    c = compile_mlir(text)
    out, st = run(c, x)
    ref = reference_all(text, x)["out"]
    assert out["out"].dtype == np.int16 and np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan


def test_llama_bf16_residual():
    """16 位残差流 + 16 位 logits 的小 LLaMA:层模板复用 + 逐字节对拍;与 float 的差距小于纯 FP8。"""
    from test_stack import _tiny_llama
    S, W, rng = _tiny_llama()
    calib = rng.integers(0, S.vocab, 24)
    q8 = quantize(S, W, calib, lmax=32)
    q16 = quantize(S, W, calib, lmax=32, resid_fmt="bf16", out_fmt="bf16")          # 残差流与 logits 都用 16 位
    N = 2
    text = q16.mlir(N)
    inputs = dict(q16.weights_for(S.n_layers))
    inputs.update(q16.step_inputs([5, 9], [3, 4]))
    m = np.zeros((N, q16.lmax + N), np.int8)
    m[:, :3] = 1
    m[:, q16.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(S.n_layers):
        inputs[f"kcL{l}"] = encode(rng.normal(0, 30, (q16.lmax, S.kvd)), "e4m3")
        inputs[f"vcL{l}"] = encode(rng.normal(0, 30, (q16.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text)
    assert c.info is not None and c.info["layers"] == S.n_layers          # 16 位残差流也走层模板复用
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
    # 精度:整段前向(prefill)与 float 比
    from tspc.specrun import LM
    toks = list(rng.integers(0, S.vocab, 10))
    f = float_forward(S, W, toks)
    errs = []
    for qm in (q8, q16):
        lg, _ = LM(qm, backend="ref").forward(toks, [list(range(i + 1)) for i in range(len(toks))],
                                              positions=list(range(len(toks))))
        q = lg * qm.act["logits"]
        errs.append(np.mean([1 - np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b) for a, b in zip(q, f)]))
    assert errs[1] < errs[0], errs


@pytest.mark.parametrize("chips,tp", [(2, 2), (4, 2)])
def test_bf16_residual_multichip(chips, tp):
    """16 位残差流跨芯片投递:hi、lo 两条 VXM 同在一个刚性组、同拍出结果,lo 发往别的芯片要先落 SRAM 另起一组
    (否则同一条链路同一拍要两个发送口)。d = 640(两个 tile)时才会出现,逐字节对拍。"""
    import math
    from tspc.frontend_hf import LlamaShape
    rng = np.random.default_rng(11)
    d, H, KVH, hd, F, V = 640, 5, 1, 128, 640, 320
    S = LlamaShape(2, d, H, KVH, hd, F, V, 1e-6, 1e6, qk_norm=True)
    n = lambda o, i: rng.normal(0, 1 / math.sqrt(i), (o, i))      # noqa: E731
    W = {"emb": rng.normal(0, 1, (V, d)), "lm": n(V, d), "nf": 1 + 0.2 * rng.normal(size=d)}
    for l in range(S.n_layers):
        W[l] = {"n1": 1 + 0.2 * rng.normal(size=d), "n2": 1 + 0.2 * rng.normal(size=d), "q": n(H * hd, d),
                "k": n(KVH * hd, d), "v": n(KVH * hd, d), "o": n(d, H * hd), "qn": 1 + 0.3 * rng.normal(size=hd),
                "kn": 1 + 0.3 * rng.normal(size=hd), "g": n(F, d), "u": n(F, d), "d": n(d, F)}
    q = quantize(S, W, rng.integers(0, V, 16), lmax=16, resid_fmt="bf16", out_fmt="bf16")
    x = dict(q.weights_for(S.n_layers))
    x.update(q.step_inputs([5], [3]))
    x["mask"] = np.concatenate([(np.arange(q.lmax) < 3)[None].astype(np.int8), np.ones((1, 1), np.int8)], 1)
    for l in range(S.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 30, (q.lmax, S.kvd)), "e4m3")
        x[f"vcL{l}"] = encode(rng.normal(0, 30, (q.lmax, S.kvd)), "e4m3")
    text = q.mlir(1)
    c = compile_mlir(text, n_chips=chips, tp=tp, cache=False)
    out, st = run(c, x)
    ref = reference_all(text, x)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
