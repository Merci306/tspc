"""LayerNorm:Σx、Σx² 都用 MXM 全 1 矩阵求;int8 输入时方差精确(没有相消误差)。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.numerics import decode, encode

E = "f8E4M3FN"


def ln_text(B, D, fi, fo, s_in, s_out, s_b, eps=1e-5):
    T = lambda *s, e: f"tensor<{'x'.join(map(str, s))}x{e}>"     # noqa: E731
    return f"""
func.func @ln(%x: {T(B, D, e=fi)}, %w: {T(D, e='i8')}, %b: {T(D, e='i8')}) -> {T(B, D, e=fo)} {{
  %y = "tsp.layernorm"(%x, %w, %b) <{{scale_in = {s_in:.10e} : f64, scale_out = {s_out:.10e} : f64, scale_b = {s_b:.10e} : f64, eps = {eps:.6e} : f64}}> : ({T(B, D, e=fi)}, {T(D, e='i8')}, {T(D, e='i8')}) -> {T(B, D, e=fo)}
  func.return %y : {T(B, D, e=fo)}
}}
"""


def float_ln(x, w, b, eps):
    mu = x.mean(1, keepdims=True)
    return (x - mu) / np.sqrt(x.var(1, keepdims=True) + eps) * w + b


@pytest.mark.parametrize("fmt", ["i8", "e4m3"])
def test_layernorm_byte_exact_and_close(fmt):
    B, D = 3, 500                                       # 2 个 tile,第二个只有 180 个有效 lane
    rng = np.random.default_rng(1)
    xf = rng.normal(0, 1, (B, D)) * np.array([[1.0], [3.0], [0.2]]) + np.array([[0.5], [-2.0], [0.1]])
    wf, bf = 1 + 0.3 * rng.normal(size=D), 0.2 * rng.normal(size=D)
    s_x, s_w, s_b, s_y = (np.abs(xf).max() / 127, np.abs(wf).max() / 127, np.abs(bf).max() / 127, 0.05) \
        if fmt == "i8" else (1 / 32, np.abs(wf).max() / 127, np.abs(bf).max() / 127, 1 / 16)
    x = np.clip(np.rint(xf / s_x), -127, 127).astype(np.int8) if fmt == "i8" else encode(xf / s_x, "e4m3")
    w = np.clip(np.rint(wf / s_w), -127, 127).astype(np.int8)
    b = np.clip(np.rint(bf / s_b), -127, 127).astype(np.int8)
    fi = "i8" if fmt == "i8" else E
    text = ln_text(B, D, fi, E, s_x, s_x * s_w / s_y, s_b / s_y)
    inputs = {"x": x, "w": w, "b": b}
    c = compile_mlir(text)
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    assert np.array_equal(out["out"], ref["out"])
    assert st.cycles == c.sched.makespan
    y = decode(out["out"], "e4m3") * s_y
    yf = float_ln(decode(x, fmt) * s_x, w * s_w, b * s_b, 1e-5)
    cos = [float(np.dot(p, q) / np.linalg.norm(p) / np.linalg.norm(q)) for p, q in zip(y, yf)]
    assert min(cos) > 0.995, cos


def test_layernorm_int8_variance_exact():
    """均值远大于标准差(x ≈ 100 ± 2):int8 时 Σx、Σx² 是精确整数,方差没有相消误差,结果与 float LayerNorm 一致。"""
    B, D = 2, 320
    rng = np.random.default_rng(2)
    x = np.clip(np.rint(100 + 2 * rng.normal(size=(B, D))), -127, 127).astype(np.int8)
    w, b = np.full(D, 100, np.int8), np.zeros(D, np.int8)
    s_y = 1 / 16
    text = ln_text(B, D, "i8", E, 1.0, 0.01 / s_y, 1.0)
    inputs = {"x": x, "w": w, "b": b}
    out, _ = run(compile_mlir(text), inputs)
    y = decode(out["out"], "e4m3") * s_y
    yf = float_ln(x.astype(np.float64), 1.0, 0.0, 1e-5)
    assert np.abs(y - yf).max() < 0.07 * np.abs(yf).max()          # 只剩 FP8 输出的舍入


@pytest.mark.parametrize("fo", [E, "bf16"])
def test_layernorm_16bit_input_byte_exact(fo):
    """LayerNorm 16 位(双 E4M3 / bf16)输入(及 8 位 / 16 位输出):Σlo 先存 lnsx 再与 Σhi 合并,与参考逐字节一致。"""
    B, D = 3, 500
    rng = np.random.default_rng(7)
    xf = rng.normal(0, 1, (B, D)) * np.array([[1.0], [4.0], [0.3]]) + np.array([[0.5], [-1.5], [0.2]])
    wf, bf = 1 + 0.3 * rng.normal(size=D), 0.2 * rng.normal(size=D)
    s_x, s_w, s_b, s_y = 1 / 32, np.abs(wf).max() / 127, np.abs(bf).max() / 127, 1 / 16
    x = encode(xf / s_x, "e4m3x2")
    w = np.clip(np.rint(wf / s_w), -127, 127).astype(np.int8)
    b = np.clip(np.rint(bf / s_b), -127, 127).astype(np.int8)
    text = ln_text(B, D, "bf16", fo, s_x, s_x * s_w / s_y, s_b / s_y)
    inputs = {"x": x, "w": w, "b": b}
    c = compile_mlir(text, cache=False)
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    assert np.array_equal(out["out"], ref["out"])
    assert st.cycles == c.sched.makespan
    fo_nm = "e4m3x2" if fo == "bf16" else "e4m3"
    y = decode(out["out"], fo_nm) * s_y
    yf = float_ln(decode(x, "e4m3x2") * s_x, w * s_w, b * s_b, 1e-5)
    cos = [float(np.dot(p, q) / np.linalg.norm(p) / np.linalg.norm(q)) for p, q in zip(y, yf)]
    assert min(cos) > 0.998, cos
