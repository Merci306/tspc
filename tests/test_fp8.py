"""FP8(E4M3 / E5M2)数据通路:格式写在张量类型上,模拟芯片与参考实现逐字节一致。"""
import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, reference, run
from tspc.models import causal_mask, tree_mask
from tspc.numerics import decode, encode, rope_tables

F8 = "f8E4M3FN"


def check(text, fix=None):
    c = compile_mlir(text)
    x = random_inputs(text, 3)
    if fix:
        fix(x)
    out, st = run(c, x)
    ref = reference(text, x)
    assert np.array_equal(out["out"], ref), f"不一致:{np.sum(out['out'] != ref)} / {ref.size}"
    assert st.cycles == c.sched.makespan
    assert len(np.unique(ref)) > 20                       # 输出不是退化的
    return c


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_codec_roundtrip(fmt):
    codes = np.arange(256, dtype=np.uint8).view(np.int8)
    v = decode(codes, fmt)
    back = encode(v, fmt)
    ok = (back == codes) | (v == 0)                       # ±0 与无效码字(NaN/inf)都会回到 0
    assert ok.all()
    vmax = {"e4m3": 448.0, "e5m2": 57344.0}[fmt]
    assert decode(encode(np.array([1e9, -1e9]), fmt), fmt).tolist() == [vmax, -vmax]     # 超出范围饱和


@pytest.mark.parametrize("wty,req", [
    ("i8", "pc"),                 # FP8 激活 × int8 逐通道权重(W8A8-FP8)
    (F8, "pc"),                   # FP8 × FP8
    (F8, "scalar"),               # FP8 × FP8,标量重量化
])
def test_fp8_matmul(wty, req):
    B, K, N = 2, 700, 500
    rq = (f'"tsp.requant_pc"(%a, %s) : (tensor<{B}x{N}xi32>, tensor<{N}xf32>) -> tensor<{B}x{N}x{F8}>'
          if req == "pc" else f'"tsp.requant"(%a) <{{scale = 2.0e-03 : f64}}> : (tensor<{B}x{N}xi32>) -> tensor<{B}x{N}x{F8}>')
    text = f"""
func.func @m(%x: tensor<{B}x{K}x{F8}>, %w: tensor<{K}x{N}x{wty}>, %s: tensor<{N}xf32>) -> tensor<{B}x{N}x{F8}> {{
  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<{B}x{N}xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %a = linalg.matmul ins(%x, %w : tensor<{B}x{K}x{F8}>, tensor<{K}x{N}x{wty}>) outs(%z : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %y = {rq}
  func.return %y : tensor<{B}x{N}x{F8}>
}}
"""
    check(text)


def test_fp8_elementwise_rope_norm():
    B, H, hd = 2, 10, 64
    D = H * hd
    T = f"tensor<{B}x{D}x{F8}>"
    Ti = f"tensor<{B}x{D}xi8>"
    text = f"""
func.func @e(%x: {T}, %y: {T}, %w: tensor<{D}xi8>, %cos: {Ti}, %sin: {Ti}) -> {T} {{
  %n = "tsp.rmsnorm"(%x, %w) <{{scale_in = 0.05 : f64, scale_out = 0.02 : f64, eps = 1.0e-05 : f64}}> : ({T}, tensor<{D}xi8>) -> {T}
  %r = "tsp.rope"(%n, %cos, %sin) <{{head_dim = {hd} : i64}}> : ({T}, {Ti}, {Ti}) -> {T}
  %s = "tsp.add"(%r, %y) <{{scale_a = 1.0 : f64, scale_b = 0.5 : f64}}> : ({T}, {T}) -> {T}
  %m = "tsp.mul"(%s, %x) <{{scale = 0.01 : f64}}> : ({T}, {T}) -> {T}
  func.return %m : {T}
}}
"""

    def fix(x):
        x["cos"], x["sin"] = rope_tables(np.arange(B) + 11, H, hd)
    check(text, fix)


def test_fp8_attention_tree():
    B, H, KVH, hd, Lc = 4, 8, 4, 64, 90
    D, kvd, NL = H * hd, KVH * hd, Lc + B
    q, kv = f"tensor<{B}x{D}x{F8}>", f"tensor<{B}x{kvd}x{F8}>"
    cache = f"tensor<{Lc}x{kvd}x{F8}>"
    text = f"""
func.func @a(%q: {q}, %kc: {cache}, %vc: {cache}, %kn: {kv}, %vn: {kv}, %mask: tensor<{B}x{NL}xi8>) -> {q} {{
  %o = "tsp.attention"(%q, %kc, %vc, %kn, %vn, %mask) <{{heads = {H} : i64, kv_heads = {KVH} : i64, head_dim = {hd} : i64,
        scale_qk = 2.0e-03 : f64, scale_out = 7.874e-03 : f64}}> : ({q}, {cache}, {cache}, {kv}, {kv}, tensor<{B}x{NL}xi8>) -> {q}
  func.return %o : {q}
}}
"""

    def fix(x):
        x["mask"] = tree_mask([-1, 0, 0, 1], Lc)
    check(text, fix)
