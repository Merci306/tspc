"""端到端:MLIR -> 编译 -> 模拟执行 -> 与 numpy 参考逐字节对拍;以及模拟器能抓住时序错误。"""
import copy

import numpy as np
import pytest

from tspc import Target, compile_mlir, random_inputs, reference, run
from tspc.sim import Hazard


def mlp(B, dims, relu=True):
    """生成 len(dims)-1 层 MLP 的 MLIR 文本。"""
    args = [f"%x: tensor<{B}x{dims[0]}xi8>"] + [
        f"%w{i}: tensor<{dims[i]}x{dims[i + 1]}xi8>" for i in range(len(dims) - 1)]
    body = ["  %c0 = arith.constant 0 : i32"]
    cur = "%x"
    for i in range(len(dims) - 1):
        K, N = dims[i], dims[i + 1]
        last = i == len(dims) - 2
        body += [
            f"  %e{i} = tensor.empty() : tensor<{B}x{N}xi32>",
            f"  %z{i} = linalg.fill ins(%c0 : i32) outs(%e{i} : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>",
            f"  %a{i} = linalg.matmul ins({cur}, %w{i} : tensor<{B}x{K}xi8>, tensor<{K}x{N}xi8>) "
            f"outs(%z{i} : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>",
            f'  %h{i} = "tsp.requant"(%a{i}) <{{scale = 6.0e-04 : f64{", relu" if relu and not last else ""}}}> '
            f": (tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi8>",
        ]
        cur = f"%h{i}"
    ret = f"tensor<{B}x{dims[-1]}xi8>"
    return (f"func.func @m({', '.join(args)}) -> {ret} {{\n" + "\n".join(body) +
            f"\n  func.return {cur} : {ret}\n}}\n")


CASES = [
    (1, [320, 320]),            # 单 tile
    (1, [640, 960]),            # K 方向累加 + 3 个 plane
    (2, [960, 1280]),           # 4 个 plane 全用上
    (1, [640, 960, 320]),       # 两层:中间结果经 SRAM 两侧各存一份
    (4, [320, 640, 640, 320]),  # 三层 + batch
]


@pytest.mark.parametrize("B,dims", CASES)
def test_matches_reference(B, dims):
    text = mlp(B, dims)
    c = compile_mlir(text)
    inputs = random_inputs(text, seed=B + len(dims))
    outs, st = run(c, inputs)
    assert np.array_equal(outs["out"], reference(text, inputs))
    assert st.cycles == c.sched.makespan     # 确定性:模拟周期数 == 编译期算出的周期数


@pytest.mark.parametrize("rows", [1, 4, 16, 32])
def test_other_hardware_configs(rows):
    """改硬件参数(每拍装几行权重)后重新编译,结果仍然正确。"""
    t = Target().with_(install_rows_per_cycle=rows, lat_mxm=40)
    text = mlp(1, [640, 640])
    c = compile_mlir(text, t)
    inputs = random_inputs(text)
    outs, _ = run(c, inputs)
    assert np.array_equal(outs["out"], reference(text, inputs))


def test_simulator_catches_shifted_instruction():
    """把一条 matvec 往后挪 1 拍(模拟编译器 bug),模拟器必须报时序错误。"""
    text = mlp(1, [320, 320])
    c = compile_mlir(text)
    b = copy.deepcopy(c.binary)
    victim = next(i for i in b.instrs if i.op == "tsp.matvec_out")
    victim.cycle += 1
    b.instrs.sort(key=lambda i: i.cycle)
    c2 = copy.copy(c)
    c2.binary = b
    with pytest.raises(Hazard):
        run(c2, random_inputs(text))


def test_binary_is_tied_to_hardware():
    """为 lat_mxm=24 编译的程序拿到 lat_mxm=25 的芯片上跑会出错 —— 时序烧死在二进制里。"""
    text = mlp(1, [320, 320])
    c = compile_mlir(text)
    with pytest.raises(Hazard):
        run(c, random_inputs(text), hw=Target().with_(lat_mxm=25))


def test_fast_ir_matches_xdsl_pass_pipeline():
    """轻量 FastOp 直出路径与完整 xDSL IR 路径(LowerToISA + ScheduleISA + emit)及 emit_ir=True 逐拍逐字节完全一致。"""
    from tspc.dialect import ProgramOp
    from tspc.driver import make_context, parse
    from tspc.lowering import LowerToISA
    from tspc.scheduler import ScheduleISA, schedule_program
    from tspc.sim import emit

    text = mlp(2, [640, 960, 320])
    t = Target()
    fast = compile_mlir(text, t, n_chips=2, tp=2, reuse_layers=False, cache=False, emit_ir=False)
    assert fast.module is None and fast.program is None
    with_ir = compile_mlir(text, t, n_chips=2, tp=2, reuse_layers=False, cache=False, emit_ir=True)
    assert with_ir.module is not None and with_ir.program is not None
    assert "tsp.program" in with_ir.isa_text(20)

    ctx = make_context()
    mod = parse(text)
    LowerToISA(t, 2, 2).apply(ctx, mod)
    prog = next(o for o in mod.ops if isinstance(o, ProgramOp))
    xdsl_sched = schedule_program(prog, t)
    xdsl_bin = emit(prog)

    assert fast.sched.makespan == with_ir.sched.makespan == xdsl_sched.makespan
    assert fast.sched.n_instr == with_ir.sched.n_instr == xdsl_sched.n_instr
    assert fast.sched.n_groups == with_ir.sched.n_groups == xdsl_sched.n_groups
    assert fast.sched.busy == with_ir.sched.busy == xdsl_sched.busy
    assert len(fast.binary.instrs) == len(xdsl_bin.instrs)
    x = random_inputs(text, seed=42)
    o1, s1 = run(fast, x)
    o2, s2 = run(with_ir, x)
    assert np.array_equal(o1["out"], o2["out"]) and s1.cycles == s2.cycles == xdsl_sched.makespan
