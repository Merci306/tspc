"""逐 head 的 RMSNorm(Qwen3 的 q_norm / k_norm):head 可能跨 320 列的 tile,Σx² 用 MXM 的 head 求和矩阵。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.numerics import decode, encode

EL = {"i8": "i8", "e4m3": "f8E4M3FN"}


def text(B, D, hd, f, s_in, s_out):
    T = lambda *s, e: f"tensor<{'x'.join(map(str, s))}x{e}>"     # noqa: E731
    return f"""
func.func @qn(%x: {T(B, D, e=EL[f])}, %w: {T(hd, e='i8')}) -> {T(B, D, e=EL[f])} {{
  %y = "tsp.rmsnorm_head"(%x, %w) <{{head_dim = {hd} : i64, scale_in = {s_in:.6e} : f64, scale_out = {s_out:.6e} : f64, eps = 1.0e-06 : f64}}> : ({T(B, D, e=EL[f])}, {T(hd, e='i8')}) -> {T(B, D, e=EL[f])}
  func.return %y : {T(B, D, e=EL[f])}
}}
"""


@pytest.mark.parametrize("f", ["i8", "e4m3"])
@pytest.mark.parametrize("H,hd", [(5, 128), (4, 80)])
def test_rmsnorm_head(f, H, hd):
    """H = 5、hd = 128:第 2 个 head(lane 256 ~ 383)横跨两个 tile。逐字节对拍,并与 float 的逐 head RMSNorm 接近。"""
    B, D = 3, H * hd
    rng = np.random.default_rng(0)
    xf = rng.normal(0, 1, (B, D)) * np.repeat(rng.uniform(0.3, 3, (B, H)), hd, axis=1)    # 各 head 量级不同
    wf = 1 + 0.2 * rng.normal(size=hd)
    s_x, s_w, s_y = (np.abs(xf).max() / 127, np.abs(wf).max() / 127, 1 / 32) if f == "i8" else (1 / 32, np.abs(wf).max() / 127, 1 / 64)
    x = np.clip(np.rint(xf / s_x), -127, 127).astype(np.int8) if f == "i8" else encode(xf / s_x, "e4m3")
    w = np.clip(np.rint(wf / s_w), -127, 127).astype(np.int8)
    t = text(B, D, hd, f, s_x, s_x * s_w / s_y)
    c = compile_mlir(t, cache=False)
    out, st = run(c, {"x": x, "w": w})
    ref = reference_all(t, {"x": x, "w": w})
    assert np.array_equal(out["out"], ref["out"])
    assert st.cycles == c.sched.makespan
    xr = decode(x, f) * s_x
    xh = xr.reshape(B, H, hd)
    yf = (xh / np.sqrt((xh ** 2).mean(-1, keepdims=True) + 1e-6) * (w * s_w)).reshape(B, D)
    y = decode(out["out"], f) * s_y
    cos = [float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(y, yf)]
    assert min(cos) > 0.995, cos
