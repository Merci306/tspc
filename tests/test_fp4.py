"""NVFP4 权重在模拟芯片上真跑:一个向量装两行,装权重带宽减半 -> batch=1 的矩阵乘约快一倍。"""
import numpy as np

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.frontend_hf import quantize
from tspc.models import causal_mask
from tspc.numerics import decode, encode, nvfp4_encode, nvfp4_units, unpack_fp4

E = "f8E4M3FN"


def mm_text(B, K, N, fp4):
    X, Y, I = f"tensor<{B}x{K}x{E}>", f"tensor<{B}x{N}x{E}>", f"tensor<{B}x{N}xi32>"
    if fp4:
        args = f"%wq: tensor<{K // 2}x{N}xi8>, %ws: tensor<{K // 16}x{N}x{E}>"
        mm = f'  %a = "tsp.matmul_nvfp4"(%x, %wq, %ws) : ({X}, tensor<{K // 2}x{N}xi8>, tensor<{K // 16}x{N}x{E}>) -> {I}'
    else:
        args = f"%w: tensor<{K}x{N}xi8>"
        mm = (f"  %c0 = arith.constant 0 : i32\n  %e = tensor.empty() : {I}\n"
              f"  %z = linalg.fill ins(%c0 : i32) outs(%e : {I}) -> {I}\n"
              f"  %a = linalg.matmul ins(%x, %w : {X}, tensor<{K}x{N}xi8>) outs(%z : {I}) -> {I}")
    return f"""
func.func @m(%x: {X}, {args}, %s: tensor<{N}xf32>) -> {Y} {{
{mm}
  %y = "tsp.requant_pc"(%a, %s) : ({I}, tensor<{N}xf32>) -> {Y}
  func.return %y : {Y}
}}
"""


def test_nvfp4_codec():
    w = np.random.default_rng(0).normal(0, 1, (64, 40))
    wq, ws, g = nvfp4_encode(w)
    assert wq.shape == (32, 40) and ws.shape == (4, 40)
    deq = nvfp4_units(wq, ws) * 2.0 ** -10 * g
    assert np.abs(deq - w).max() <= 0.17 * np.abs(w).max()            # E2M1 只有 1 位尾数
    assert set(np.unique(unpack_fp4(wq) & 7)) <= set(range(8))


def test_nvfp4_matmul_byte_exact_and_faster():
    B, K, N = 1, 2560, 2560
    rng = np.random.default_rng(1)
    w = rng.normal(0, 1 / np.sqrt(K), (K, N))
    wq, ws, g = nvfp4_encode(w)
    xr = rng.normal(0, 1, (B, K))
    sx = np.abs(xr).max() / 448
    x = encode(xr / sx, "e4m3")
    yf = decode(x, "e4m3") * sx @ (nvfp4_units(wq, ws) * 2.0 ** -10 * g)       # 反量化权重下的 float 结果
    so = np.abs(yf).max() / 448
    inputs = {"x": x, "wq": wq, "ws": ws, "s": np.full(N, sx * g / so, np.float32)}
    text = mm_text(B, K, N, True)
    c = compile_mlir(text)
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)["out"]
    assert np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan
    assert np.abs(decode(ref, "e4m3") * so - yf).max() <= 0.07 * np.abs(yf).max()
    # 同形状的 int8 权重:装权重占用的端口次数是两倍;固定延迟(数据横穿芯片)不变,所以总时间接近而不到 2 倍
    c8 = compile_mlir(mm_text(B, K, N, False))
    inst = lambda cc: sum(v for (ch, u, p), v in cc.sched.busy.items() if p == "install")     # noqa: E731
    assert inst(c8) == 2 * inst(c)
    assert c.sched.makespan < 0.65 * c8.sched.makespan, (c.sched.makespan, c8.sched.makespan)


def test_nvfp4_llama_layers_reused():
    """FP4 权重的小 LLaMA:层模板复用 + 逐字节对拍。"""
    from test_stack import _tiny_llama
    S, W, rng = _tiny_llama()
    qm = quantize(S, W, rng.integers(0, S.vocab, 24), lmax=32, weight_fmt="nvfp4")
    N = 2
    text = qm.mlir(N)
    inputs = dict(qm.weights_for(S.n_layers))
    inputs.update(qm.step_inputs([5, 9], [3, 4]))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, :3] = 1
    m[:, qm.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(S.n_layers):
        inputs[f"kcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
        inputs[f"vcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text)
    assert c.info is not None and c.info["layers"] == S.n_layers
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan


def _nvfp4_row_mlir(B, K, N, ks, kf="", fold_norm=False, residual=False):
    X, Y, I = f"tensor<{B}x{K}x{E}>", f"tensor<{B}x{N}x{E}>", f"tensor<{B}x{N}xi32>"
    kp = f'k_shards = {ks} : i64' + (f', k_fmt = "{kf}"' if kf else "")
    args = [f"%x: {X}", f"%wq: tensor<{K // 2}x{N}xi8>", f"%ws: tensor<{K // 16}x{N}x{E}>", f"%s: tensor<{N}xf32>"]
    body = []
    if fold_norm:
        body.append(f'  %r = "tsp.rms_r"(%x) <{{scale_in = 5.0e-02 : f64, eps = 1.0e-05 : f64}}> : ({X}) -> tensor<{B}xf32>')
    body.append(f'  %a = "tsp.matmul_nvfp4"(%x, %wq, %ws) : ({X}, tensor<{K // 2}x{N}xi8>, tensor<{K // 16}x{N}x{E}>) -> {I}')
    if fold_norm:
        body.append(f'  %y = "tsp.requant_r"(%a, %r, %s) <{{{kp}}}> : ({I}, tensor<{B}xf32>, tensor<{N}xf32>) -> {Y}')
    else:
        body.append(f'  %y = "tsp.requant_pc"(%a, %s) <{{{kp}}}> : ({I}, tensor<{N}xf32>) -> {Y}')
    out_v = "%y"
    if residual:
        assert K == N
        body.append(f'  %z = "tsp.add"(%x, %y) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : ({X}, {Y}) -> {Y}')
        out_v = "%z"
    body.append(f"  func.return {out_v} : {Y}")
    return f"func.func @m({', '.join(args)}) -> {Y} {{\n" + "\n".join(body) + "\n}\n"


def test_nvfp4_rowsplit_byte_exact():
    """NVFP4 权重 + Megatron 行切分(k_shards):float32 / e4m3x2 / e4m3 三种部分和传输格式全部逐字节对拍。"""
    rng = np.random.default_rng(7)
    B, K, N = 2, 1280, 640
    w = rng.normal(0, 1 / np.sqrt(K), (K, N))
    wq, ws, g = nvfp4_encode(w)
    x = encode(rng.normal(0, 30, (B, K)), "e4m3")
    s = (rng.uniform(0.5, 2.0, N) * g * 2e-2).astype(np.float32)
    inputs = {"x": x, "wq": wq, "ws": ws, "s": s}
    for ks, kf in ((2, ""), (4, "e4m3x2"), (2, "e4m3")):
        text = _nvfp4_row_mlir(B, K, N, ks, kf=kf)
        c = compile_mlir(text, n_chips=ks, tp=ks, cache=False)
        out, st = run(c, inputs)
        ref = reference_all(text, inputs)["out"]
        assert np.array_equal(out["out"], ref), (ks, kf)
        assert st.cycles == c.sched.makespan


def test_nvfp4_rowsplit_with_fold_norm_and_residual():
    """NVFP4 + 行切分(k_shards) + fold_norm(requant_r) + 融合残差加:float32 与 e4m3x2 部分和均逐字节对拍。"""
    rng = np.random.default_rng(9)
    B, D = 2, 640
    w = rng.normal(0, 1 / np.sqrt(D), (D, D))
    wq, ws, g = nvfp4_encode(w)
    x = encode(rng.normal(0, 30, (B, D)), "e4m3")
    s = (rng.uniform(0.5, 2.0, D) * g * 2e-2).astype(np.float32)
    inputs = {"x": x, "wq": wq, "ws": ws, "s": s}
    for kf in ("", "e4m3x2"):
        text = _nvfp4_row_mlir(B, D, D, ks=2, kf=kf, fold_norm=True, residual=True)
        c = compile_mlir(text, n_chips=2, tp=2, cache=False)
        out, st = run(c, inputs)
        ref = reference_all(text, inputs)["out"]
        assert np.array_equal(out["out"], ref), kf
        assert st.cycles == c.sched.makespan


def test_nvfp4_llama_fold_norm_and_down_shards():
    """HF LLaMA 前端:NVFP4 权重 + fold_norm + down 行切分(k_shards + e4m3x2) + 多芯片层模板复用逐字节对拍。"""
    from test_stack import _tiny_llama
    S, W, rng = _tiny_llama(L=4, seed=2)
    qm = quantize(S, W, rng.integers(0, S.vocab, 24), lmax=32, weight_fmt="nvfp4", fold_norm=True)
    qm.down_shards = 2
    qm.down_fmt = "e4m3x2"
    N = 2
    text = qm.mlir(N)
    assert "tsp.matmul_nvfp4" in text and "tsp.requant_r" in text and "k_shards = 2" in text
    inputs = dict(qm.weights_for(S.n_layers))
    inputs.update(qm.step_inputs([5, 9], [3, 4]))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, :3] = 1
    m[:, qm.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(S.n_layers):
        inputs[f"kcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
        inputs[f"vcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text, n_chips=4, tp=2, reuse_layers=True, cache=False)
    assert c.info is not None and c.info["stages"] == 2
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
