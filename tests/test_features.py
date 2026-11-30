"""多芯片、padding、残差 + 查表激活、MoE 的端到端测试。"""
import copy

import numpy as np
import pytest

from tspc import Target, compile_mlir, random_inputs, reference, run
from tspc.numerics import make_lut, route
from tspc.sim import Hazard
from test_e2e import mlp


def check(text, n_chips=1, tp=1, seed=0, target=Target()):
    c = compile_mlir(text, target, n_chips, tp)
    x = random_inputs(text, seed)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference(text, x)), "结果与 numpy 参考不一致"
    assert st.cycles == c.sched.makespan
    return c, st


# ---------------- 多芯片 ----------------
@pytest.mark.parametrize("dims,chips,tp", [
    ([640, 640, 640, 640, 320], 4, 1),     # 4 级流水线
    ([640, 1280, 640], 4, 4),              # 4 片张量并行(node 内全互联)
    ([320, 640, 640, 640, 640], 8, 2),     # 4 级流水线 x 每级 2 片张量并行
])
def test_multichip(dims, chips, tp):
    c, st = check(mlp(1, dims), chips, tp)
    assert st.n_chips == chips
    assert sum(1 for i in c.binary.instrs if i.op == "tsp.send") > 0


def test_pipeline_across_nodes():
    """10 级流水线:第 7 片到第 8 片要走 node 之间的链路。"""
    c, st = check(mlp(1, [320] * 11), 10, 1)
    assert st.n_chips == 10


def test_simulator_catches_link_timing():
    c = compile_mlir(mlp(1, [320, 320, 320]), Target(), 2, 1)
    b = copy.deepcopy(c.binary)
    victim = next(i for i in b.instrs if i.op == "tsp.recv")
    victim.cycle -= 1                      # 比数据到达早一拍去收
    b.instrs.sort(key=lambda i: i.cycle)
    c2 = copy.copy(c)
    c2.binary = b
    with pytest.raises(Hazard):
        run(c2, random_inputs(mlp(1, [320, 320, 320])))


# ---------------- padding / 残差 / 查表 ----------------
def test_padding_odd_shapes():
    check(mlp(3, [500, 700, 300]))


def residual_block(B, D, F):
    gelu = make_lut(lambda v: 0.5 * v * (1 + np.tanh(0.7978845608 * (v + 0.044715 * v ** 3))), 0.05, 0.05)
    tbl = ", ".join(map(str, gelu))
    return f"""
func.func @block(%x: tensor<{B}x{D}xi8>, %w1: tensor<{D}x{F}xi8>, %w2: tensor<{F}x{D}xi8>) -> tensor<{B}x{D}xi8> {{
  %c0 = arith.constant 0 : i32
  %e1 = tensor.empty() : tensor<{B}x{F}xi32>
  %z1 = linalg.fill ins(%c0 : i32) outs(%e1 : tensor<{B}x{F}xi32>) -> tensor<{B}x{F}xi32>
  %a1 = linalg.matmul ins(%x, %w1 : tensor<{B}x{D}xi8>, tensor<{D}x{F}xi8>) outs(%z1 : tensor<{B}x{F}xi32>) -> tensor<{B}x{F}xi32>
  %h = "tsp.requant"(%a1) <{{scale = 6.0e-04 : f64, relu}}> : (tensor<{B}x{F}xi32>) -> tensor<{B}x{F}xi8>
  %e2 = tensor.empty() : tensor<{B}x{D}xi32>
  %z2 = linalg.fill ins(%c0 : i32) outs(%e2 : tensor<{B}x{D}xi32>) -> tensor<{B}x{D}xi32>
  %a2 = linalg.matmul ins(%h, %w2 : tensor<{B}x{F}xi8>, tensor<{F}x{D}xi8>) outs(%z2 : tensor<{B}x{D}xi32>) -> tensor<{B}x{D}xi32>
  %y = "tsp.requant"(%a2) <{{scale = 6.0e-04 : f64}}> : (tensor<{B}x{D}xi32>) -> tensor<{B}x{D}xi8>
  %r = "tsp.add"(%x, %y) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : (tensor<{B}x{D}xi8>, tensor<{B}x{D}xi8>) -> tensor<{B}x{D}xi8>
  %g = "tsp.lut"(%r) <{{table = array<i8: {tbl}>}}> : (tensor<{B}x{D}xi8>) -> tensor<{B}x{D}xi8>
  func.return %g : tensor<{B}x{D}xi8>
}}
"""


def test_residual_and_lut():
    check(residual_block(2, 640, 960))


def test_residual_and_lut_multichip():
    check(residual_block(1, 640, 960), n_chips=2, tp=2)


# ---------------- MoE ----------------
def moe_text(B, D, F, E, k, shards=1):
    sh = f", shards = {shards} : i64" if shards > 1 else ""
    return f"""
func.func @moe(%x: tensor<{B}x{D}xi8>, %wg: tensor<{D}x{E}xi8>, %w1: tensor<{E}x{D}x{F}xi8>, %w2: tensor<{E}x{F}x{D}xi8>) -> tensor<{B}x{D}xi8> {{
  %y = "tsp.moe_ffn"(%x, %wg, %w1, %w2) <{{k = {k} : i64, scale_gate = 1.0e-05 : f64, scale1 = 6.0e-04 : f64, scale2 = 1.0e-03 : f64, relu{sh}}}> : (tensor<{B}x{D}xi8>, tensor<{D}x{E}xi8>, tensor<{E}x{D}x{F}xi8>, tensor<{E}x{F}x{D}xi8>) -> tensor<{B}x{D}xi8>
  func.return %y : tensor<{B}x{D}xi8>
}}
"""


def test_moe_matches_reference():
    check(moe_text(2, 640, 960, 8, 2))


def test_moe_padding():
    check(moe_text(1, 600, 700, 6, 2))


@pytest.mark.parametrize("shards,F", [(2, 1280), (4, 1280), (3, 1000)])
def test_moe_expert_tensor_parallel(shards, F):
    """专家张量并行:F 按 320 列一块分到 shards 颗芯片,各片的 float32 部分和送到第一颗芯片按顺序相加;
    逐字节对拍;与单芯片相比只差部分和的 float32 求和顺序(输出差 ≤ 1 个码字)。"""
    text = moe_text(2, 640, F, 8, 2, shards)
    c, st = check(text, n_chips=4, tp=4)
    c1 = compile_mlir(moe_text(2, 640, F, 8, 2))
    x = random_inputs(text, 0)
    o1, _ = run(c1, x)
    o, _ = run(c, x)
    assert np.abs(o["out"].astype(int) - o1["out"].astype(int)).max() <= 1


def test_moe_expert_tensor_parallel_speed():
    """专家大时(D = 2048、F = 2560、k = 4)切 4 段明显更快;小专家时两跳链路(送 x、收部分和)反而占大头。"""
    one = compile_mlir(moe_text(1, 2048, 2560, 16, 4)).sched.makespan
    four = compile_mlir(moe_text(1, 2048, 2560, 16, 4, 4), n_chips=4, tp=4).sched.makespan
    assert four < 0.75 * one, (four, one)


def test_moe_timing_independent_of_routing():
    """同一份二进制,两组输入路由到不同专家:结果都正确,周期数完全相同。"""
    text = moe_text(1, 640, 640, 8, 2)
    c = compile_mlir(text)
    picked, cycles = [], []
    for seed in range(6):
        x = random_inputs(text, seed=100)          # 权重固定
        x["x"] = random_inputs(text, seed=seed)["x"]
        out, st = run(c, x)
        assert np.array_equal(out["out"], reference(text, x))
        idx, _ = route(x["x"][0].astype(np.int64) @ x["wg"].astype(np.int64), 2, 8, 1e-5)
        picked.append(tuple(sorted(idx.tolist())))
        cycles.append(st.cycles)
    assert len(set(picked)) > 1, "测试输入应当路由到不同的专家组合"
    assert len(set(cycles)) == 1, f"周期数应与路由无关,实际 {cycles}"
