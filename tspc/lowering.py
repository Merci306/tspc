"""Pass 1: tsp-lower —— 把 func + linalg.matmul + tsp.requant 降到 tsp ISA。

做三件事:
  1. 切块:matmul [B,K]x[K,N] 切成 (K/320) x (N/320) 个 320x320 tile,列 tile 轮流分给各 MXM plane
  2. 静态 SRAM 分配:每个向量(权重一行 / 激活一行)分到具体的 slice + addr,没有 cache,没有运行时分配
  3. 生成未定时的指令序列(read / install / activate / matvec / vxm / write)

数据摆放策略(启发式,可替换):
  * 权重只放在使用它的 plane 那一侧;同一 tile 的相邻行轮流放在不同 slice,
    这样每拍能并行读出 install_rows_per_cycle 行(每个 slice 每拍只有 1 个读口)
  * 激活向量在每个需要它的那一侧各存一份
"""
from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import builtin, func, tensor
from xdsl.dialects.builtin import i8, i32
from xdsl.dialects.linalg.ops import FillOp, MatmulOp
from xdsl.passes import ModulePass

from .dialect import (
    ActivateOp, InstallOp, MatvecOp, MatvecOutOp, OutputOp, PreloadOp, ProgramOp,
    ReadOp, RequantOp, VxmOp, WriteOp, vec,
)
from .target import Target


class LoweringError(Exception):
    pass


class SramAllocator:
    """每个 slice 一个 bump 指针;每侧轮转选 slice,把访问分散到不同读口。"""

    def __init__(self, t: Target):
        self.t = t
        self.next_addr = {s: 0 for side in "WE" for s in t.slices(side)}
        self.rr = {"W": 0, "E": 0}

    def alloc(self, side: str) -> tuple[str, int]:
        n = self.t.mem_slices_per_side
        for _ in range(n):
            s = f"{side}{self.rr[side] % n}"
            self.rr[side] += 1
            if self.next_addr[s] < self.t.mem_words:
                a = self.next_addr[s]
                self.next_addr[s] += 1
                return s, a
        raise LoweringError(f"{side} 侧 SRAM 已满:模型放不进一颗芯片,需要多芯片切分")

    def used_bytes(self) -> int:
        return sum(self.next_addr.values()) * self.t.vl


@dataclass
class ActTensor:
    """一个 [B, N] 的 int8 激活张量在 SRAM 里的位置:loc[side][(b, tile)] = (slice, addr)"""
    name: str
    B: int
    tiles: int
    loc: dict = field(default_factory=dict)


def _shape(v):
    return list(v.type.get_shape())


@dataclass(frozen=True)
class LowerToISA(ModulePass):
    name = "tsp-lower"
    target: Target = Target()

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        funcs = [o for o in op.ops if isinstance(o, func.FuncOp)]
        if len(funcs) != 1:
            raise LoweringError("目前只支持模块里恰好一个 func.func")
        prog = lower_func(funcs[0], self.target)
        op.body.block.erase_op(funcs[0])
        op.body.block.add_op(prog)


def lower_func(f: func.FuncOp, t: Target) -> ProgramOp:
    V = t.vl
    alloc = SramAllocator(t)
    prog = ProgramOp(f.sym_name.data)
    blk = prog.body.block

    def emit(op):
        blk.add_op(op)          # xDSL 的 add_op 返回 None,这里包一层以便链式取 .res
        return op

    arg_names = {a: (a.name_hint or f"arg{i}") for i, a in enumerate(f.body.block.args)}
    weight_args = {o.inputs[1] for o in f.body.walk() if isinstance(o, MatmulOp)}

    # ---- 先统计每个张量要被哪些 plane 用到,从而决定放在哪一侧 ----
    def planes_of(mm: MatmulOp):
        N = _shape(mm.inputs[1])[1]
        return sorted({nt % t.n_planes for nt in range(N // V)})

    sides_needed: dict = {}
    for o in f.body.walk():
        if isinstance(o, MatmulOp):
            sides_needed.setdefault(o.inputs[0], set()).update(t.plane_side(p) for p in planes_of(o))

    acts: dict = {}          # SSA 值 -> ActTensor
    preload_ops, output_ops = [], []

    def place_input(v):
        B, K = _shape(v)
        if K % V:
            raise LoweringError(f"维度 {K} 不是 {V} 的整数倍(padding 尚未实现)")
        at = ActTensor(arg_names[v], B, K // V)
        for side in sorted(sides_needed.get(v, {"W"})):
            for b in range(B):
                for kt in range(K // V):
                    s, a = alloc.alloc(side)
                    at.loc[(side, b, kt)] = (s, a)
                    preload_ops.append(PreloadOp(s, a, at.name, (b, kt)))
        acts[v] = at

    for a in f.body.block.args:
        if a not in weight_args:
            place_input(a)

    pending_mm = {}          # matmul 结果 SSA -> MatmulOp,等待和后面的 requant 融合
    layer = 0
    for o in f.body.block.ops:
        if isinstance(o, (tensor.EmptyOp, builtin.UnrealizedConversionCastOp)):
            continue
        if isinstance(o, FillOp):
            continue        # 累加器清零由 matvec 的 first 标志完成
        if isinstance(o, MatmulOp):
            pending_mm[o.results[0]] = o
            continue
        if isinstance(o, RequantOp):
            mm = pending_mm.pop(o.inp, None)
            if mm is None:
                raise LoweringError("tsp.requant 的输入必须直接来自 linalg.matmul")
            fn = "requant_relu" if o.relu is not None else "requant"
            out_sides = sorted(sides_needed.get(o.res, set()))
            is_ret = any(isinstance(u.operation, func.ReturnOp) for u in o.res.uses)
            name = f"layer{layer}" if not is_ret else "out"
            acts[o.res] = _lower_matmul(mm, fn, o.scale.value.data, acts[mm.inputs[0]],
                                        arg_names[mm.inputs[1]], out_sides, is_ret, name,
                                        t, alloc, emit, preload_ops, output_ops)
            layer += 1
            continue
        if isinstance(o, func.ReturnOp):
            continue
        if o.name in ("arith.constant",):
            continue
        raise LoweringError(f"不支持的 op: {o.name}")

    if pending_mm:
        raise LoweringError("linalg.matmul 后面必须跟 tsp.requant(int32 结果目前不能直接写回)")

    # preload 放在程序最前面,output 放最后,便于阅读
    first = blk.first_op
    for p in preload_ops:
        if first is None:
            blk.add_op(p)
        else:
            blk.insert_op_before(p, first)
    for q in output_ops:
        blk.add_op(q)
    prog.attributes["sram_bytes_used"] = builtin.IntegerAttr(alloc.used_bytes(), builtin.i64)
    return prog


def _lower_matmul(mm, fn, scale, x: ActTensor, wname, out_sides, is_ret, out_name,
                  t: Target, alloc: SramAllocator, emit, preload_ops, output_ops) -> ActTensor:
    V = t.vl
    B, K = _shape(mm.inputs[0])
    K2, N = _shape(mm.inputs[1])
    if K != K2 or K % V or N % V:
        raise LoweringError(f"matmul 形状 [{B},{K}]x[{K2},{N}] 需为 {V} 的整数倍")
    KT, NT = K // V, N // V
    if is_ret:
        out_sides = ["W"]
    out = ActTensor(out_name, B, NT)
    # 输出向量的位置(每个需要的侧各一份)
    for side in out_sides:
        for b in range(B):
            for nt in range(NT):
                out.loc[(side, b, nt)] = alloc.alloc(side)
    if is_ret:
        for b in range(B):
            for nt in range(NT):
                s, a = out.loc[("W", b, nt)]
                output_ops.append(OutputOp(s, a, out_name, (b, nt)))

    # 权重行的位置:放在对应 plane 一侧
    wloc = {}
    for nt in range(NT):
        side = t.plane_side(nt % t.n_planes)
        for kt in range(KT):
            for r in range(V):
                s, a = alloc.alloc(side)
                wloc[(kt, r, nt)] = (s, a)
                preload_ops.append(PreloadOp(s, a, wname, (kt * V + r, nt)))

    # 每个 plane 的工作序列;各 plane 按 tile 步交错发出,让调度器公平分配资源
    per_plane = {p: [nt for nt in range(NT) if nt % t.n_planes == p] for p in range(t.n_planes)}
    steps = {p: [(nt, kt) for nt in per_plane[p] for kt in range(KT)] for p in per_plane}
    longest = max(len(s) for s in steps.values())
    for i in range(longest):
        for p in range(t.n_planes):
            if i >= len(steps[p]):
                continue
            nt, kt = steps[p][i]
            side = t.plane_side(p)
            # 装权重(320 行)+ 激活
            for r in range(V):
                s, a = wloc[(kt, r, nt)]
                rd = emit(ReadOp(s, a, V))
                emit(InstallOp(rd.res, p, r))
            emit(ActivateOp(p))
            # 对 batch 中每个向量做 matvec
            for b in range(B):
                s, a = x.loc[(side, b, kt)]
                xr = emit(ReadOp(s, a, V))
                if kt < KT - 1:
                    emit(MatvecOp(xr.res, p, b, first=(kt == 0)))
                    continue
                mv = emit(MatvecOutOp(xr.res, p, b, first=(kt == 0), vl=V))
                for oside in out_sides:     # 每个需要的侧各重量化一次、各写一份
                    q = emit(VxmOp([mv.res], fn, vec(i8, V), scale))
                    s2, a2 = out.loc[(oside, b, nt)]
                    emit(WriteOp(q.res, s2, a2))
    return out
