"""Gated DeltaNet(Qwen3-Next / 3.5 的线性注意力)与短卷积在模拟芯片上真跑。"""
import math

import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.numerics import decode, encode

E = "f8E4M3FN"
SC = dict(s_q=0.01, s_k=0.01, s_v=0.01, s_a=0.01, s_b=0.01, s_z=0.01, s_w=0.01, s_o=4 / 448, s_out=3 / 448, eps=1e-6)


def gdn_text(N, H, KH, dk, dv, sc=SC):
    Q, Vt, A = f"tensor<{N}x{KH * dk}x{E}>", f"tensor<{N}x{H * dv}x{E}>", f"tensor<{N}x{H}x{E}>"
    St, Hs, W = f"tensor<{dk}x{H * dv}xf32>", f"tensor<{H}xf32>", f"tensor<{dv}xi8>"
    sc = ", ".join(f"{v:.10e}" for v in sc.values())
    return f"""
func.func @g(%q: {Q}, %k: {Q}, %v: {Vt}, %a: {A}, %b: {A}, %z: {Vt}, %st: {St}, %alog: {Hs}, %dtb: {Hs}, %w: {W}) -> ({Vt}, {St}) {{
  %o, %s2 = "tsp.gdn"(%q, %k, %v, %a, %b, %z, %st, %alog, %dtb, %w) <{{heads = {H} : i64, kv_heads = {KH} : i64, dk = {dk} : i64, dv = {dv} : i64, scales = array<f64: {sc}>}}> : ({Q}, {Q}, {Vt}, {A}, {A}, {Vt}, {St}, {Hs}, {Hs}, {W}) -> ({Vt}, {St})
  func.return %o, %s2 : {Vt}, {St}
}}
"""


def gdn_inputs(N, H, KH, dk, dv, seed=0):
    rng = np.random.default_rng(seed)
    f8 = lambda *s: encode(rng.normal(0, 120, s), "e4m3")          # noqa: E731
    return {"q": f8(N, KH * dk), "k": f8(N, KH * dk), "v": f8(N, H * dv), "a": f8(N, H), "b": f8(N, H),
            "z": f8(N, H * dv), "st": rng.normal(0, 0.3, (dk, H * dv)).astype(np.float32),
            "alog": np.log(rng.uniform(1, 8, H)).astype(np.float32), "dtb": rng.normal(0, 0.5, H).astype(np.float32),
            "w": rng.integers(40, 127, dv, dtype=np.int8)}


def gdn_float(x, H, KH, dk, dv):
    """独立的 float64 实现(按 HF transformers 的 torch_recurrent_gated_delta_rule 的写法:显式 l2norm、矩阵状态)。"""
    d = {k: decode(x[k], "e4m3") * SC[f"s_{k}"] for k in "qkvabz"}
    S = x["st"].astype(np.float64).reshape(dk, H, dv).transpose(1, 0, 2).copy()     # [H, dk, dv]
    grp, ys, omax = H // KH, [], 0.0
    for n in range(d["q"].shape[0]):
        y = np.zeros(H * dv)
        for h in range(H):
            kh = h // grp
            k = d["k"][n, kh * dk:(kh + 1) * dk]
            q = d["q"][n, kh * dk:(kh + 1) * dk]
            k = k / math.sqrt((k * k).sum() + 1e-6)
            q = q / math.sqrt((q * q).sum() + 1e-6) / math.sqrt(dk)
            beta = 1 / (1 + math.exp(-d["b"][n, h]))
            alpha = math.exp(-math.exp(x["alog"][h]) * math.log1p(math.exp(d["a"][n, h] + x["dtb"][h])))
            S[h] = alpha * S[h]
            delta = beta * (d["v"][n, h * dv:(h + 1) * dv] - k @ S[h])
            S[h] = S[h] + np.outer(k, delta)
            o = q @ S[h]
            omax = max(omax, float(np.abs(o).max()))
            zz = d["z"][n, h * dv:(h + 1) * dv]
            y[h * dv:(h + 1) * dv] = (o / math.sqrt((o * o).mean() + SC["eps"]) * x["w"] * SC["s_w"]
                                      * zz / (1 + np.exp(-zz)))
        ys.append(y)
    return np.array(ys), S.transpose(1, 0, 2).reshape(dk, H * dv), omax


@pytest.mark.parametrize("N,H,KH,dk,dv", [(1, 4, 4, 64, 64), (3, 4, 2, 32, 80), (2, 8, 4, 64, 64)])
def test_gdn_byte_exact(N, H, KH, dk, dv):
    """模拟芯片与参考实现逐字节一致(输出和 float32 状态);多 token 时状态按 token 依次递推。"""
    x = gdn_inputs(N, H, KH, dk, dv)
    yf, Sf, omax = gdn_float(x, H, KH, dk, dv)
    sc = dict(SC, s_o=omax / 448, s_out=float(np.abs(yf).max()) / 448)      # 按“校准”定 o 与输出的量化尺度
    text = gdn_text(N, H, KH, dk, dv, sc)
    c = compile_mlir(text)
    out, st = run(c, x)
    ref = reference_all(text, x)
    assert np.array_equal(out["out"], ref["out"])
    assert out["out1"].dtype == np.float32 and np.array_equal(out["out1"], ref["out1"])
    assert st.cycles == c.sched.makespan
    # 与独立的 float64 实现对照:验证“l2norm 折成每个 head 的标量”等改写在数学上正确
    assert np.allclose(out["out1"], Sf, rtol=1e-4, atol=1e-5)
    y = decode(out["out"], "e4m3") * sc["s_out"]
    assert np.abs(y - yf).max() <= 0.07 * np.abs(yf).max()                # FP8 输出的量化误差以内
    assert np.abs(yf).max() > 0.5


def test_conv1d_byte_exact():
    N, C, K = 3, 500, 4
    rng = np.random.default_rng(1)
    x = {"x": encode(rng.normal(0, 100, (N, C)), "e4m3"), "h": encode(rng.normal(0, 100, (K - 1, C)), "e4m3"),
         "w": rng.integers(-127, 128, (K, C), dtype=np.int8)}
    xx = np.concatenate([decode(x["h"], "e4m3"), decode(x["x"], "e4m3")]) * 0.01
    f = sum(xx[t:t + N] * x["w"][t] * 0.004 for t in range(K))
    f = f / (1 + np.exp(-f))
    so = float(np.abs(f).max()) / 448                                  # 按“校准”定输出尺度
    T, Hs, W = f"tensor<{N}x{C}x{E}>", f"tensor<{K - 1}x{C}x{E}>", f"tensor<{K}x{C}xi8>"
    text = f"""
func.func @c(%x: {T}, %h: {Hs}, %w: {W}) -> {T} {{
  %y = "tsp.conv1d"(%x, %h, %w) <{{scale_x = 0.01 : f64, scale_w = 0.004 : f64, scale_out = {so:.10e} : f64, silu}}> : ({T}, {Hs}, {W}) -> {T}
  func.return %y : {T}
}}
"""
    c = compile_mlir(text)
    out, st = run(c, x)
    ref = reference_all(text, x)["out"]
    assert np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan
    assert np.abs(decode(ref, "e4m3") * so - f).max() <= 0.07 * np.abs(f).max()
