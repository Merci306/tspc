"""编译流水线 + 运行 + 参考实现。

    MLIR 文本 (func + linalg.matmul + tsp.requant)
      --tsp-lower-->     tsp.program(未定时 ISA)
      --tsp-schedule-->  tsp.program(每条指令带 cycle / dir / streams)
      --emit-->          扁平指令表(Binary)
      --Simulator-->     结果 + 周期数
"""
from dataclasses import dataclass

import numpy as np
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, linalg, tensor
from xdsl.dialects.linalg.ops import FillOp, MatmulOp
from xdsl.parser import Parser

from .dialect import TSP, ProgramOp, RequantOp
from .lowering import LowerToISA
from .scheduler import ScheduleStats, schedule_program
from .sim import Binary, Simulator, SimStats, emit, requant
from .target import Target


def make_context() -> Context:
    ctx = Context()
    for d in (builtin.Builtin, func.Func, linalg.Linalg, arith.Arith, tensor.Tensor, TSP):
        ctx.load_dialect(d)
    return ctx


def parse(text: str) -> builtin.ModuleOp:
    return Parser(make_context(), text).parse_module()


@dataclass
class Compiled:
    target: Target
    module: builtin.ModuleOp      # 调度后的 IR(可打印)
    program: ProgramOp
    sched: ScheduleStats
    binary: Binary

    def isa_text(self, limit: int | None = 40) -> str:
        """调度后的 IR;preload 只显示条数,其余按程序顺序显示前 limit 行。"""
        lines = str(self.module).splitlines()
        pre = [l for l in lines if '"tsp.preload"' in l]
        body = [l for l in lines if '"tsp.preload"' not in l]
        head = [f"    // ... 省略 {len(pre)} 条 tsp.preload(运行前由 host 写入 SRAM 的权重/输入)"]
        if limit is not None and len(body) > limit:
            body = body[:limit] + [f"    // ... (共 {len(body)} 行,省略)"]
        return "\n".join(body[:2] + head + body[2:])


def compile_mlir(text: str, target: Target = Target()) -> Compiled:
    ctx = make_context()
    module = Parser(ctx, text).parse_module()
    LowerToISA(target).apply(ctx, module)
    prog = next(o for o in module.ops if isinstance(o, ProgramOp))
    stats = schedule_program(prog, target)
    return Compiled(target, module, prog, stats, emit(prog))


def run(c: Compiled, inputs: dict, hw: Target | None = None) -> tuple[dict, SimStats]:
    """在模拟芯片上执行。hw 默认与编译目标相同;传入不同的 hw 可以演示“为 A 编译、在 B 上跑”会出错。"""
    t = hw or c.target
    V = t.vl
    sim = Simulator(t)
    for s, a, name, (i, j) in c.binary.preloads:
        sim.preload(s, a, np.asarray(inputs[name])[i, j * V:(j + 1) * V])
    stats = sim.run(c.binary)
    outs = {}
    for s, a, name, (b, nt) in c.binary.outputs:
        outs.setdefault(name, {})[(b, nt)] = sim.peek(s, a)
    result = {}
    for name, parts in outs.items():
        B = max(b for b, _ in parts) + 1
        NT = max(n for _, n in parts) + 1
        arr = np.zeros((B, NT * V), np.int8)
        for (b, nt), v in parts.items():
            arr[b, nt * V:(nt + 1) * V] = v
        result[name] = arr
    return result, stats


def reference(text: str, inputs: dict) -> np.ndarray:
    """直接在 tensor 层 IR 上用 numpy 解释执行,作为对拍基准。"""
    m = parse(text)
    f = next(o for o in m.ops if isinstance(o, func.FuncOp))
    env = {a: np.asarray(inputs[a.name_hint]) for a in f.body.block.args}
    for o in f.body.block.ops:
        if isinstance(o, MatmulOp):
            x, w = (env[v].astype(np.int64) for v in o.inputs)
            env[o.results[0]] = x @ w
        elif isinstance(o, RequantOp):
            env[o.res] = requant(env[o.inp], o.scale.value.data, o.relu is not None)
        elif isinstance(o, func.ReturnOp):
            return env[o.arguments[0]]
        elif isinstance(o, (tensor.EmptyOp, FillOp, arith.ConstantOp)):
            continue
        else:
            raise NotImplementedError(o.name)
    raise ValueError("func 没有 return")


def random_inputs(text: str, seed: int = 0) -> dict:
    m = parse(text)
    f = next(o for o in m.ops if isinstance(o, func.FuncOp))
    rng = np.random.default_rng(seed)
    return {a.name_hint: rng.integers(-128, 128, size=list(a.type.get_shape()), dtype=np.int8)
            for a in f.body.block.args}
