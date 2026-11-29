"""RoPE 与逐通道重量化。"""
import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, reference, run
from tspc.numerics import rope, rope_tables


def rope_text(B, H, hd):
    D = H * hd
    T = f"tensor<{B}x{D}xi8>"
    return f"""
func.func @r(%x: {T}, %cos: {T}, %sin: {T}) -> {T} {{
  %y = "tsp.rope"(%x, %cos, %sin) <{{head_dim = {hd} : i64}}> : ({T}, {T}, {T}) -> {T}
  func.return %y : {T}
}}
"""


@pytest.mark.parametrize("B,H,hd", [(2, 12, 64), (1, 3, 128)])     # 64:head 与 tile 对齐;128:head 跨 tile
def test_rope_matches_reference(B, H, hd):
    text = rope_text(B, H, hd)
    c = compile_mlir(text)
    x = random_inputs(text)
    x["cos"], x["sin"] = rope_tables(np.arange(B) + 37, H, hd)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference(text, x))
    assert st.cycles == c.sched.makespan


def test_rope_is_a_rotation():
    """int8 RoPE 与 float 旋转的误差在 2 个量化单位以内(cos/sin 用 int8 表示带来的误差)。"""
    H, hd, pos = 2, 64, np.array([0, 5, 300])
    x = np.random.default_rng(0).integers(-90, 90, (3, H * hd)).astype(np.int8)
    c8, s8 = rope_tables(pos, H, hd)
    y = rope(x, c8, s8, hd).astype(float)
    inv = 1.0 / 10000 ** (np.arange(0, hd, 2) / hd)
    ref = np.zeros_like(y)
    for b, p in enumerate(pos):
        for h in range(H):
            v = x[b, h * hd:(h + 1) * hd].astype(float)
            a, bb = v[:hd // 2], v[hd // 2:]
            ang = p * inv
            ref[b, h * hd:(h + 1) * hd] = np.concatenate([a * np.cos(ang) - bb * np.sin(ang), bb * np.cos(ang) + a * np.sin(ang)])
    assert np.abs(y - ref).max() <= 2.0


def test_requant_per_channel():
    B, K, N = 2, 700, 500
    text = f"""
func.func @m(%x: tensor<{B}x{K}xi8>, %w: tensor<{K}x{N}xi8>, %s: tensor<{N}xf32>) -> tensor<{B}x{N}xi8> {{
  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<{B}x{N}xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %a = linalg.matmul ins(%x, %w : tensor<{B}x{K}xi8>, tensor<{K}x{N}xi8>) outs(%z : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %y = "tsp.requant_pc"(%a, %s) : (tensor<{B}x{N}xi32>, tensor<{N}xf32>) -> tensor<{B}x{N}xi8>
  func.return %y : tensor<{B}x{N}xi8>
}}
"""
    c = compile_mlir(text)
    x = random_inputs(text)
    out, _ = run(c, x)
    ref = reference(text, x)
    assert np.array_equal(out["out"], ref)
    assert len(np.unique(ref)) > 50                 # 逐通道 scale 确实生效(输出不是退化的)
