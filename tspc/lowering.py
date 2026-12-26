"""Pass 1: tsp-lower —— 把 func(linalg.matmul + tsp.* 张量算子)降到 tsp ISA。

步骤
  1. 收集张量层节点:matmul(+requant 融合)、add、lut、moe_ffn
  2. 多芯片切分:带权重的节点按顺序均分到各流水线 stage;每个 stage 有 tp 颗芯片做张量并行
     (matmul 按输出列 tile 轮流分给 stage 内的芯片)。逐元素节点跟随前一个带权重节点所在的 stage
  3. 需求分析:每个激活 tile 需要出现在哪些 (芯片, 侧);据此做静态 SRAM 分配
  4. 生成未定时的指令序列;结果“投递”到所有需要它的位置:
        本芯片   VXM -> stream -> write
        别的芯片 VXM -> stream -> send(link) ==链路==> recv -> stream -> write
维度不是 320 的整数倍时自动 padding:多出的权重行/列由 host 补 0,输出由 host 截掉。
"""
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.ir import Block
from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, i8, i64
from xdsl.dialects.linalg.ops import FillOp, MatmulOp
from xdsl.passes import ModulePass

from xdsl.dialects.builtin import DenseArrayBase, f32, f64, i32

from .dialect import (
    AddOp, AttentionOp, Conv1dOp, EngramGateOp, GdnOp, MatmulNvfp4Op, SparseAttentionOp, TopkIndexOp, LutOp,
    MoeFfnOp, MulOp, RequantOp, RequantPcOp, RmsNormOp, LayerNormOp, RmsROp, RequantROp, RmsNormHeadOp, RopeOp,
    ShuffleOp,
)
from .fast_ir import (
    FLAG_F32, FLAG_LINK, FLAG_RES, OP_ACTIVATE, OP_INSTALL, OP_INSTALL4, OP_INSTALL_TILE, OP_MATVEC, OP_MATVEC_OUT,
    OP_PERM, OP_READ, OP_READ_IND, OP_RECV, OP_ROUTE, OP_SEND, OP_TEMIT, OP_TLOAD, OP_VXM, OP_WRITE, FastOp,
    FastProgram, link_name, materialize_program, mxm_name,
)
from xdsl.dialects.builtin import BFloat16Type, DenseArrayBase, Float8E4M3FNType, Float8E5M2Type

from .numerics import KFMT_PLANES, NVFP4_BLOCK, SQ_FMT, UNIT_SHIFT, conv_window, kshard_headroom, rope_partner, shard_ranges


def kshard_tiles(K: int, S: int, s: int, V: int, block: int = 0) -> list:
    """行切分第 s 段用到的输入 tile(按 320 列一块)。"""
    if block:
        lo, hi = s * block, min(K, (s + 1) * block)
        return [kt for kt in range(cdiv(K, V)) if kt * V < hi and (kt + 1) * V > lo]
    return [kt for kt in range(cdiv(K, V)) if kt % S == s]


def kshards(n) -> int:
    """矩阵乘节点的行切分段数(重量化上的 k_shards;0 = 普通的列切分)。"""
    if n.kind != "matmul":
        return 0
    k = getattr(n.op, "k_shards", None)
    return k.value.data if k is not None else 0


def moe_shards(op) -> int:
    """MoE 专家张量并行的段数(省略 = 1)。"""
    s = getattr(op, "shards", None)
    return s.value.data if s is not None else 1


def fmt_of(v) -> str:
    """张量的元素类型决定码字格式。"""
    el = v.type.element_type
    if isinstance(el, Float8E4M3FNType):
        return "e4m3"
    if isinstance(el, Float8E5M2Type):
        return "e5m2"
    if isinstance(el, BFloat16Type):          # 16 位激活:本芯片用“双 E4M3”(hi + lo/16)表示,见 numerics.split16
        return "e4m3x2"
    return "i8"


def _f(fmt):
    return None if fmt == "i8" else fmt


def _farr(xs):
    return [float(x) for x in xs]
from .lower_attention import attn_needs, lower_attention
from .target import Target


class LoweringError(Exception):
    pass


def cdiv(a, b):
    return -(-a // b)


def _shape(v):
    return list(v.type.get_shape())


class SramAllocator:
    """每个 (芯片, slice) 一个 bump 指针;每侧轮转选 slice 分散读口,存在大块连续分配或基址不均时
    优先选已用最少的 slice(并避开最近刚分配过的若干 slice,保持相邻行读口并行)。"""

    def __init__(self, t: Target):
        self.t = t
        self.next = defaultdict(int)
        self.rr = defaultdict(int)
        self._recent = {}
        self._imbal = set()
        self._cool = max(0, min(t.mem_slices_per_side - 1, max(t.install_rows_per_cycle, 8)))
        ns = t.mem_slices_per_side
        self._snames = {"W": tuple(f"W{i}" for i in range(ns)), "E": tuple(f"E{i}" for i in range(ns))}

    def mark_imbalanced(self, chip: int, side: str):
        self._imbal.add((chip, side))

    def alloc(self, chip: int, side: str, n: int = 1, avoid=()) -> tuple[str, int]:
        """在一个 slice 上分配 n 个连续地址(MoE 的 E 个专家共用一个 slice)。"""
        ns = self.t.mem_slices_per_side
        mw = self.t.mem_words
        snames = self._snames[side]
        if n > 1:
            self._imbal.add((chip, side))
        if (chip, side) not in self._imbal:
            rr = self.rr[(chip, side)]
            for _ in range(ns):
                idx = rr % ns
                rr = idx + 1
                s = snames[idx]
                if avoid and s in avoid:
                    continue
                u = self.next[(chip, s)]
                if u + n <= mw:
                    self.rr[(chip, side)] = rr
                    self.next[(chip, s)] = u + n
                    return s, u
            raise LoweringError(f"芯片 {chip} 的 {side} 侧 SRAM 已满:增加芯片数(--chips)或减小模型")
        rec = self._recent.get((chip, side))
        if rec is None:
            rec = self._recent[(chip, side)] = deque(maxlen=self._cool)
        rr = self.rr[(chip, side)] % ns
        best_fresh_u = mw + 1
        best_fresh_idx = -1
        best_any_u = mw + 1
        best_any_idx = -1
        nxt_d = self.next
        for step in range(ns):
            idx = rr + step
            if idx >= ns:
                idx -= ns
            s = snames[idx]
            if avoid and s in avoid:
                continue
            u = nxt_d[(chip, s)]
            if u + n > mw:
                continue
            if u < best_any_u:
                best_any_u = u
                best_any_idx = idx
            if u < best_fresh_u and idx not in rec:
                best_fresh_u = u
                best_fresh_idx = idx
        idx = best_fresh_idx if best_fresh_idx >= 0 else best_any_idx
        if idx < 0:
            raise LoweringError(f"芯片 {chip} 的 {side} 侧 SRAM 已满:增加芯片数(--chips)或减小模型")
        s = snames[idx]
        u = best_fresh_u if best_fresh_idx >= 0 else best_any_u
        nxt_d[(chip, s)] = u + n
        self.rr[(chip, side)] = (idx + 1) % ns
        if self._cool:
            rec.append(idx)
        return s, u

    def alloc_tile(self, chip: int, side: str, n_rows: int) -> list[tuple[str, int]]:
        """批量分配 n_rows 个单地址行(权重 tile 的热路径);即使基址不均也用本地数组快速抹平后转轮转。"""
        ns = self.t.mem_slices_per_side
        mw = self.t.mem_words
        snames = self._snames[side]
        nxt_d = self.next
        nxt = [nxt_d[(chip, sn)] for sn in snames]
        cs = (chip, side)
        if cs in self._imbal:
            lo_u = min(nxt)
            hi_u = max(nxt)
            if lo_u == hi_u:
                self._imbal.discard(cs)
        if cs not in self._imbal:
            max_add = n_rows // ns + 1
            if max(nxt) + max_add <= mw:
                rr = self.rr[cs] % ns
                out = [None] * n_rows
                for r in range(n_rows):
                    a = nxt[rr]
                    nxt[rr] = a + 1
                    out[r] = (snames[rr], a)
                    rr += 1
                    if rr == ns:
                        rr = 0
                for sn, v in zip(snames, nxt):
                    nxt_d[(chip, sn)] = v
                self.rr[cs] = rr
                return out
            return [self.alloc(chip, side) for _ in range(n_rows)]
        # 不均状态:用本地整数数组按最少已用 + 冷却窗口抹平,一旦各 slice 拉齐立刻切入 O(1) 轮转
        cool = self._cool
        rec = self._recent.get(cs)
        last_t = [-cool - 1] * ns
        if rec:
            for ti, idx in enumerate(rec):
                last_t[idx] = ti - len(rec)
        rr = self.rr[cs] % ns
        out = [None] * n_rows
        hi_u = max(nxt)
        n_below = sum(1 for u in nxt if u < hi_u)
        r = 0
        while r < n_rows:
            if n_below == 0:
                # 所有 slice 已完全拉齐,剩余行直接按轮转填满并退出不均状态
                rem = n_rows - r
                if hi_u + rem // ns + 1 <= mw:
                    self._imbal.discard(cs)
                    self._recent.pop(cs, None)
                    for r2 in range(r, n_rows):
                        a = nxt[rr]
                        nxt[rr] = a + 1
                        out[r2] = (snames[rr], a)
                        rr += 1
                        if rr == ns:
                            rr = 0
                    for sn, v in zip(snames, nxt):
                        nxt_d[(chip, sn)] = v
                    self.rr[cs] = rr
                    return out
                break
            bf_u = mw + 1
            bf_i = -1
            ba_u = mw + 1
            ba_i = -1
            thr = r - cool
            idx = rr
            for _ in range(ns):
                u = nxt[idx]
                if u < mw:
                    if u < ba_u:
                        ba_u = u
                        ba_i = idx
                    if u < bf_u and last_t[idx] < thr:
                        bf_u = u
                        bf_i = idx
                idx += 1
                if idx == ns:
                    idx = 0
            pick = bf_i if bf_i >= 0 else ba_i
            if pick < 0:
                raise LoweringError(f"芯片 {chip} 的 {side} 侧 SRAM 已满:增加芯片数(--chips)或减小模型")
            u = nxt[pick]
            nu = u + 1
            nxt[pick] = nu
            if nu > hi_u:
                hi_u = nu
                n_below = ns - 1
            elif nu == hi_u:
                n_below -= 1
            last_t[pick] = r
            out[r] = (snames[pick], u)
            rr = pick + 1
            if rr == ns:
                rr = 0
            r += 1
        for sn, v in zip(snames, nxt):
            nxt_d[(chip, sn)] = v
        self.rr[cs] = rr
        if cool and r > 0:
            if rec is None:
                rec = self._recent[cs] = deque(maxlen=cool)
            rec.clear()
            for r2 in range(max(0, r - cool), r):
                rec.append(int(out[r2][0][1:]))
        if r < n_rows:
            for r2 in range(r, n_rows):
                out[r2] = self.alloc(chip, side)
        return out

    def used_bytes(self) -> int:
        return sum(self.next.values()) * self.t.vl

    def used_by_chip(self) -> dict:
        out = defaultdict(int)
        for (c, _), n in self.next.items():
            out[c] += n * self.t.vl
        return dict(out)


@dataclass
class Act:
    """一个 [B, N] int8 激活张量:needs[(b,t)] = {(chip, side)},loc[(chip, side, b, t)] = (slice, addr)"""
    name: str
    B: int
    N: int
    needs: dict = field(default_factory=lambda: defaultdict(set))
    loc: dict = field(default_factory=dict)
    prod: object = None          # tile -> 生产它的芯片;None 表示 host 预置的输入
    x2: bool = False             # 16 位激活:物理 tile 是 [T1 个 hi | T1 个 lo]

    @property
    def T1(self):
        """逻辑 tile 数。"""
        return cdiv(self.N, 320)

    @property
    def T(self):
        """物理 tile 数(16 位时是两组)。"""
        return self.T1 * (2 if self.x2 else 1)

    def lt(self, tt):
        """物理 tile -> 逻辑 tile。"""
        return tt % self.T1

    def tiles(self, tt):
        """逻辑 tile tt 对应的物理 tile:8 位是 [tt],16 位是 [tt, T1 + tt](hi、lo)。"""
        return [tt, self.T1 + tt] if self.x2 else [tt]


@dataclass(eq=False)          # 按身份哈希(层模板复用里用作字典键)
class Node:
    kind: str
    op: object
    ins: list
    res: object
    mm: object = None
    chips: list = None


@dataclass
class Segment:
    """只降级函数的一部分(层模板复用,见 stack.py)。
    ops:要降级的节点(Node.op);outputs:值 -> host 取回时的名字;
    carry:出口值 -> 入口值。出口放在“入口地址 + 本段帧大小”处,即下一层读入口的地方,层间无需搬运;
    pins:值 -> {(chip, side, b, tt): (slice, addr)},位置已由前一段决定(不预置、不分配);
    extra_needs:值 -> {(b, tt): {(chip, side)}},段外(下一段)对这个值的额外需求;
    base:(chip, slice) -> 分配起点;needs_only:只做到需求分析为止(用来查询下一段要把输入放在哪)。"""
    ops: set
    outputs: dict
    carry: dict = field(default_factory=dict)
    pins: dict = field(default_factory=dict)
    extra_needs: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)
    needs_only: bool = False
    chips: list = None                # 全部节点放在这组芯片上(层模板复用的“跨 stage 边界层”用;不按流水线切分)


_PH = 1 << 30          # 帧出口的占位地址(降级结束、帧大小已知后改成真实地址)


def collect_nodes(f):
    """收集张量层节点:matmul(+requant 融合)、add、lut、mul、attention、moe、rmsnorm、rope。"""
    nodes, pending, rets = [], {}, []
    for o in f.body.block.ops:
        if isinstance(o, (tensor.EmptyOp, FillOp, arith.ConstantOp)):
            continue
        if isinstance(o, (MatmulOp, MatmulNvfp4Op)):
            pending[o.results[0]] = o
        elif isinstance(o, (RequantOp, RequantPcOp, RequantROp)):
            mm = pending.pop(o.inp, None)
            if mm is None:
                raise LoweringError("tsp.requant 的输入必须直接来自 linalg.matmul")
            n = Node("matmul", o, [mm_x(mm)], o.res, mm=mm)
            n.bias = o.bias if isinstance(o, RequantOp) else None
            n.scales = o.scales if isinstance(o, (RequantPcOp, RequantROp)) else None
            n.rr = o.r if isinstance(o, RequantROp) else None       # norm 融进矩阵乘:每个 token 的 r
            nodes.append(n)
        elif isinstance(o, RmsROp):
            nodes.append(Node("rmsr", o, [o.x], o.res))
        elif isinstance(o, RopeOp):
            nodes.append(Node("rope", o, [o.x, o.cos, o.sin], o.res))
        elif isinstance(o, AddOp):
            nodes.append(Node("add", o, [o.a, o.b], o.res))
        elif isinstance(o, LutOp):
            nodes.append(Node("lut", o, [o.inp], o.res))
        elif isinstance(o, MulOp):
            nodes.append(Node("mul", o, [o.a, o.b], o.res))
        elif isinstance(o, AttentionOp):
            nodes.append(Node("attn", o, [o.q, o.k_new, o.v_new], o.res))
        elif isinstance(o, MoeFfnOp):
            nodes.append(Node("moe", o, [o.x], o.res))
        elif isinstance(o, RmsNormOp):
            nodes.append(Node("norm", o, [o.x], o.res))
        elif isinstance(o, LayerNormOp):
            nodes.append(Node("norm", o, [o.x], o.res))
        elif isinstance(o, RmsNormHeadOp):
            nodes.append(Node("norm", o, [o.x], o.res))
        elif isinstance(o, ShuffleOp):
            nodes.append(Node("shuffle", o, list(o.ins), o.res))
        elif isinstance(o, SparseAttentionOp):
            nodes.append(Node("sattn", o, [o.q, o.k_new], o.res))
        elif isinstance(o, TopkIndexOp):
            nodes.append(Node("topk", o, [o.qi], o.res))
        elif isinstance(o, Conv1dOp):
            nodes.append(Node("conv", o, [o.x], o.res))
        elif isinstance(o, EngramGateOp):
            nodes.append(Node("egate", o, [o.k, o.h, o.v], o.res))
        elif isinstance(o, GdnOp):
            n = Node("gdn", o, [o.q, o.k, o.v, o.a, o.b, o.z], o.res)
            n.extra = [o.state_out]                 # 第二个结果:更新后的 float32 状态(原地更新,host 取回)
            nodes.append(n)
        elif isinstance(o, func.ReturnOp):
            rets = list(o.arguments)
        else:
            raise LoweringError(f"不支持的 op: {o.name}")
    if pending:
        raise LoweringError("linalg.matmul 后面必须跟 tsp.requant")
    produced = {n.res for n in nodes} | {v for n in nodes for v in getattr(n, "extra", ())}
    if any(r not in produced for r in rets):
        raise LoweringError("返回值必须是某个算子的结果(不能直接返回函数参数)")
    return nodes, rets


def mm_x(mm):
    """矩阵乘的激活输入(linalg.matmul 或 tsp.matmul_nvfp4)。"""
    return mm.x if isinstance(mm, MatmulNvfp4Op) else mm.inputs[0]


def mm_w(mm):
    """矩阵乘的权重操作数:linalg.matmul 是 [W];NVFP4 是 [打包码字, 块 scale]。"""
    return [mm.wq, mm.ws] if isinstance(mm, MatmulNvfp4Op) else [mm.inputs[1]]


def weight_operands(n):
    """由 host 预置、不是激活的操作数(权重、KV cache、mask 等)。"""
    if n.kind == "matmul":
        return mm_w(n.mm) + [v for v in (n.bias, n.scales) if v is not None]
    if n.kind == "moe":
        return [n.op.wg, n.op.w1, n.op.w2]
    if n.kind == "attn":
        return [n.op.k_cache, n.op.v_cache, n.op.mask]
    if n.kind == "norm":
        return [n.op.w]
    if n.kind == "conv":
        return [n.op.hist, n.op.w]
    if n.kind == "sattn":
        return [n.op.k_cache, n.op.mask, n.op.ck]
    if n.kind == "topk":
        return [n.op.kit, n.op.valid]
    if n.kind == "gdn":
        return [n.op.state, n.op.a_log, n.op.dt_bias, n.op.w]
    return []


@dataclass(frozen=True)
class LowerToISA(ModulePass):
    name = "tsp-lower"
    target: Target = Target()
    n_chips: int = 1
    tp: int = 1

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        funcs = [o for o in op.ops if isinstance(o, func.FuncOp)]
        if len(funcs) != 1:
            raise LoweringError("目前只支持模块里恰好一个 func.func")
        fp = _Lowerer(self.target, self.n_chips, self.tp).run(funcs[0])
        prog = materialize_program(fp)
        op.body.block.erase_op(funcs[0])
        op.body.block.add_op(prog)


_EMPTY = ()


class _Lowerer:
    def __init__(self, t: Target, n_chips: int, tp: int, record_preloads: bool = True):
        if n_chips % tp:
            raise LoweringError(f"芯片数 {n_chips} 必须是 tp={tp} 的整数倍")
        if tp > t.chips_per_node:
            raise LoweringError(f"tp={tp} 超过一个 node 的芯片数 {t.chips_per_node}")
        self.t, self.n_chips, self.tp = t, n_chips, tp
        self.V = t.vl
        self._shadow_depth = t.shadow_depth
        self.record_preloads = record_preloads
        self.alloc = SramAllocator(t)
        self.ops, self.preloads, self.outputs = [], [], []
        self._writes = []            # 记录全部 WriteOp,用于调度器跳过只读权重地址的 mem 跟踪
        self._act_n = {}
        self._before_idx = None
        self.vslot = 0
        self.plane_rr = 0
        self.tag_src = False         # 给 VXM/route 指令标上来源节点号(层模板复用时据此替换各层的标量立即数)
        self.cur_src = 0
        self.ph = {}                 # 占位地址 -> (chip, slice, 入口地址)
        self.frame = {}              # (chip, slice) -> 本段占用的地址数(帧大小)
        self.extra_out = {}          # 非激活结果 -> [(chip, slice, addr, index, byte, shape)](按字节平面取回)
        self.idx_regs = {}           # tsp.topk_index 的结果 -> (起始索引寄存器, k)
        self.reg_rr = 0

    # ---------------- 轻量指令发射 ----------------
    def _push(self, op: FastOp) -> FastOp:
        if self._before_idx is not None:     # 插到当前刚性组的第一条指令之前(见 emit_out)
            self.ops.insert(self._before_idx, op)
            self._before_idx += 1
        else:
            self.ops.append(op)
        if op.ins:
            for p in op.ins:
                if p.user0 is None:
                    p.user0 = op
                elif p.users is None:
                    p.users = [p.user0, op]
                else:
                    p.users.append(op)
        if self._shadow_depth > 1 and (op.kind == OP_INSTALL or op.kind == OP_INSTALL4 or op.kind == OP_ACTIVATE):
            key = (op.chip, op.a0)
            t_id = self._act_n.get(key, 0)
            op.a2 = t_id
            if op.kind == OP_ACTIVATE:
                self._act_n[key] = t_id + 1
        return op

    def read(self, slice_: str, addr: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_READ, chip, slice_, slice_, addr, -1, None, _EMPTY, 1, FLAG_RES, self.cur_src))

    def read_ind(self, slice_: str, base: int, stride: int, reg: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_READ_IND, chip, slice_, slice_, reg, base, stride, _EMPTY, 1, FLAG_RES, self.cur_src))

    def write(self, val: FastOp, slice_: str, addr: int, chip: int = 0, byte: int | None = None) -> FastOp:
        op = self._push(FastOp(OP_WRITE, chip, slice_, slice_, addr, -1 if byte is None else byte, None,
                               (val,), 0, 0, self.cur_src))
        self._writes.append(op)
        return op

    def install(self, val: FastOp, plane: int, row: int, chip: int = 0, fmt=None) -> FastOp:
        return self._push(FastOp(OP_INSTALL, chip, mxm_name(plane), plane, row, -1,
                                 None if fmt == "i8" else fmt, (val,), 0, 0, self.cur_src))

    def install4(self, val: FastOp, scale: FastOp, plane: int, row: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_INSTALL4, chip, mxm_name(plane), plane, row, -1, None,
                                 (val, scale), 0, 0, self.cur_src))

    def activate(self, plane: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_ACTIVATE, chip, mxm_name(plane), plane, 0, -1, None, _EMPTY, 0, 0, self.cur_src))

    def matvec(self, x: FastOp, plane: int, slot: int, first: bool, chip: int = 0, fmt=None) -> FastOp:
        return self._push(FastOp(OP_MATVEC, chip, mxm_name(plane), plane, slot, 1 if first else 0,
                                 None if fmt == "i8" else fmt, (x,), 0, 0, self.cur_src))

    def matvec_out(self, x: FastOp, plane: int, slot: int, first: bool, chip: int = 0, fmt=None) -> FastOp:
        return self._push(FastOp(OP_MATVEC_OUT, chip, mxm_name(plane), plane, slot, 1 if first else 0,
                                 None if fmt == "i8" else fmt, (x,), 4, FLAG_RES, self.cur_src))

    def send(self, val: FastOp, link: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_SEND, chip, link_name(link), link, 0, -1, None,
                                 (val,), 0, FLAG_RES | FLAG_LINK, self.cur_src))

    def recv(self, msg: FastOp, link: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_RECV, chip, link_name(link), link, 0, -1, None,
                                 (msg,), 1, FLAG_RES, self.cur_src))

    def tload(self, ins, unit: str, row: int, perm=None, first: bool = False, chip: int = 0) -> FastOp:
        pm = list(perm.get_values()) if isinstance(perm, DenseArrayBase) else perm
        return self._push(FastOp(OP_TLOAD, chip, unit, unit, row, 1 if first else 0, pm,
                                 tuple(ins), 0, 0, self.cur_src))

    def temit(self, unit: str, col: int, chip: int = 0) -> FastOp:
        return self._push(FastOp(OP_TEMIT, chip, unit, unit, col, -1, None, _EMPTY, 1, FLAG_RES, self.cur_src))

    def perm(self, ins, unit: str, perm, chip: int = 0) -> FastOp:
        pm = list(perm.get_values()) if isinstance(perm, DenseArrayBase) else perm
        return self._push(FastOp(OP_PERM, chip, unit, unit, 0, -1, pm, tuple(ins), 1, FLAG_RES, self.cur_src))

    def route_op(self, logits: FastOp, k: int, n_experts: int, scale: float, reg0: int, chip: int = 0,
                 slot=None, off=None, merge: bool = False) -> FastOp:
        return self._push(FastOp(OP_ROUTE, chip, "VXM", reg0, k, -1 if slot is None else slot,
                                 (n_experts, scale, off or None, bool(merge)), (logits,), 0, 0, self.cur_src))

    def preload(self, chip, s, a, name, index, byte=None, xform=None):
        if self.record_preloads:
            self.preloads.append((chip, s, a, name, tuple(index), byte, xform))

    def interleave(self, work: dict):
        keys = sorted(work)
        for i in range(max((len(v) for v in work.values()), default=0)):
            for k in keys:
                if i < len(work[k]):
                    yield k, work[k][i]

    def chip_plane(self, node, nt):
        """第 nt 个输出列 tile 放在哪颗芯片的哪个 plane。
        chip0 在同 stage 多个 matmul 之间轮转(避免 NT % tp 余数总堆在芯片 0 上);
        plane 按该芯片各 plane 的负载升序轮转(避免 W / E 两侧失衡)。"""
        tp = len(node.chips)
        c0 = getattr(node, "chip0", 0)
        c = node.chips[(c0 + nt) % tp]
        order = getattr(node, "plane_order", None)
        if order is not None and c in order:
            return c, order[c][(nt // tp) % self.t.n_planes]
        return c, (getattr(node, "plane0", 0) + nt // tp) % self.t.n_planes

    # ---------------- 主流程 ----------------
    def run(self, f: func.FuncOp, seg: Segment | None = None) -> FastProgram | None:
        t, V = self.t, self.V
        self.ops, self.preloads, self.outputs = [], [], []
        self._writes = []
        self._act_n = {}
        self.names = {a: (a.name_hint or f"arg{i}") for i, a in enumerate(f.body.block.args)}
        nodes, rets = self.collect(f)
        if seg is not None:
            nodes = [n for n in nodes if n.op in seg.ops]
            ret_name = dict(seg.outputs)
            self.alloc.next.update(seg.base)
            for (c_, sl_), _ in seg.base.items():
                self.alloc.mark_imbalanced(c_, sl_[0])
        else:
            # 返回值命名:第一个叫 out,其余叫 out1、out2 ……
            ret_name = {}
            for i, r in enumerate(rets):
                ret_name.setdefault(r, "out" if i == 0 else f"out{i}")
        self.partition(nodes)
        if seg is not None and seg.chips is not None:
            for n in nodes:
                n.chips = list(seg.chips[:moe_shards(n.op)] if n.kind == "moe" else seg.chips)
        for n in nodes:                               # rms_r 跟着用它的矩阵乘走(流水线切分可能把它分到上一个 stage)
            if n.kind == "rmsr":
                user = next((m for m in nodes if getattr(m, "rr", None) is n.res), None)
                if user is not None:
                    n.chips = list(user.chips)
        self.mark_local_cols(nodes)
        self.balance_layout(nodes)
        weights = {v for n in nodes for v in self.weight_operands(n)}

        # 激活张量:函数参数(没被本段用到的参数直接忽略),以及段外产生的输入(段的边界)
        self.acts = {}
        used = {v for n in nodes for v in n.ins}
        for a in f.body.block.args:
            if a not in weights and a in used:
                self.acts[a] = self.new_act(self.names[a], a)
        produced = {n.res for n in nodes}
        for n in nodes:
            for v in n.ins:
                if v not in produced and v not in self.acts:
                    self.acts[v] = self.new_act(f"__in{len(self.acts)}", v)
        for n in nodes:
            if n.kind == "rmsr":                      # r 不是激活张量:存在各芯片的 VXM slot 里
                continue
            act = self.new_act(ret_name.get(n.res, f"t{len(self.acts)}"), n.res)
            if hasattr(n, "local_owner"):
                act.prod = (lambda node, a_: lambda nt: node.local_owner(a_.lt(nt)))(n, act)
            elif n.kind == "matmul":
                act.prod = (lambda node, a_: lambda nt: self.chip_plane(node, a_.lt(nt))[0])(n, act)
            elif n.kind in (("moe", "attn", "sattn", "topk", "norm", "rope", "shuffle", "conv", "gdn", "egate")):
                act.prod = (lambda c: lambda nt: c)(n.chips[0])
            else:
                act.prod = (lambda node, a_: lambda tt: node.chips[(getattr(node, "chip0", 0) + a_.lt(tt)) % len(node.chips)])(n, act)
            self.acts[n.res] = act
        for n in nodes:                               # 16 位激活目前用于:残差加、RMSNorm 的输入输出、矩阵乘的输出(如 logits)
            if n.kind == "matmul" and self.acts[n.ins[0]].x2:
                raise LoweringError("矩阵乘的输入暂不支持 16 位(bf16)激活")
            if n.kind not in ("add", "norm", "matmul") and any(self.acts[v].x2 for v in [*n.ins, n.res] if v in self.acts):
                raise LoweringError(f"{n.op.name} 暂不支持 16 位(bf16)激活")

        self.mark_add_fusion(nodes, list(ret_name))
        self.analyze_needs(nodes, list(ret_name), seg)
        if seg is not None:
            self.join_carry(seg)
            if seg.needs_only:
                return None
        self.place(seg)
        for i, n in enumerate(nodes):
            self.cur_src = i
            getattr(self, f"lower_{n.kind}")(n)
        if seg is not None and seg.carry:
            self.patch_carry()

        for r, name in ret_name.items():
            if r in self.extra_out:                    # 32 位结果(如 Gated DeltaNet 的状态):按字节平面取回
                for (c, s, a, index, byte, shape) in self.extra_out[r]:
                    self.outputs.append((c, s, a, name, tuple(index), tuple(shape), byte))
                continue
            out = self.acts[r]
            for b in range(out.B):
                for tt in range(out.T):
                    c = out.prod(tt)
                    s, a = out.loc[(c, "W", b, tt)]
                    self.outputs.append((c, s, a, name, (b, out.lt(tt)), (out.B, out.N),
                                         (tt // out.T1) if out.x2 else None))
        written = frozenset((w.chip, w.a0, w.a1) for w in self._writes)
        return FastProgram(f.sym_name.data, V, self.ops, self.preloads, self.outputs,
                           [n.kind for n in nodes], self.alloc.used_bytes(), self.n_chips, written_addrs=written)

    def new_act(self, name, v):
        B, N = _shape(v)
        return Act(name, B, N, x2=fmt_of(v) == "e4m3x2")

    def collect(self, f):
        return collect_nodes(f)

    def weight_operands(self, n):
        return weight_operands(n)

    def partition(self, nodes):
        stages = self.n_chips // self.tp
        n_weighted = sum(n.kind in ("matmul", "moe") for n in nodes)
        cur, rank = 0, 0
        for n in nodes:
            if n.kind in ("matmul", "moe"):
                cur = rank * stages // max(1, n_weighted)
                rank += 1
            n.chips = list(range(cur * self.tp, cur * self.tp + self.tp))
            if n.kind == "moe":
                if moe_shards(n.op) > len(n.chips):
                    raise LoweringError(f"MoE 专家张量并行 shards = {moe_shards(n.op)} 超过 stage 的芯片数 {len(n.chips)}")
                n.chips = n.chips[:moe_shards(n.op)]     # 专家张量并行用 stage 的前 shards 颗芯片(默认 1 颗)
            if n.kind == "matmul":             # plane 轮转起点接着上一个矩阵乘
                n.plane0 = self.plane_rr % self.t.n_planes
                self.plane_rr += cdiv(cdiv(_shape(n.res)[1], self.V), self.tp)

    def mark_add_fusion(self, nodes, rets):
        """残差加融进前面矩阵乘的输出:矩阵乘的结果只被这个加法用时,输出那条 VXM 指令顺带读残差、做加法,
        直接写出加法的结果(重量化的中间舍入照旧,数值与分开算逐位相同)。"""
        pnode = {n.res: n for n in nodes}
        uses = defaultdict(int)
        for n in nodes:
            for v in n.ins:
                uses[v] += 1
        for v in rets:
            uses[v] += 1
        for i, A in enumerate(nodes):
            if A.kind != "add":
                continue
            for first, (v, other) in ((True, (A.op.a, A.op.b)), (False, (A.op.b, A.op.a))):
                M = pnode.get(v)
                if (M is None or M.kind != "matmul" or uses[v] != 1 or hasattr(M, "local_owner")
                        or self.acts[v].x2 or M.chips != A.chips):
                    continue
                if kshards(M) and len(A.chips) == 1:
                    continue
                M.fuse = (A, i, other, first)
                A.fused = True
                if not kshards(M):
                    A.chip0 = getattr(M, "chip0", 0)
                break

    def balance_layout(self, nodes):
        """在每个 stage 内均衡各芯片、各 plane 的权重 SRAM 与计算负载:
          1. 将在逐元素算子(lut / mul)汇合的列切分 matmul 归为同一组(如 SwiGLU 的 gate / up),共用 chip0 保持零跨片通信;
          2. 按单输出 tile 权重行数(KT)降序为各组挑使 max(chip_load) 最小的 chip0,打破 NT % tp 余数总堆在芯片 0 的瓶颈;
          3. 为每个 matmul 的每颗芯片按当前 plane_load 升序排 plane_order,使余数 tile 自动落到最轻的 plane,消除 W/E 失衡;
          4. 逐元素算子(lut / mul)与非 k_block 行切分 matmul 沿用上游的 chip0,避免引入额外 C2C 跳数。"""
        t, V, P = self.t, self.V, self.t.n_planes
        pnode = {n.res: n for n in nodes}
        # 1. 用并查集把通过 lut / mul 汇合到同一逐元素节点的同 stage 列切分 matmul 绑成一组
        col_mms = [n for n in nodes if n.kind == "matmul" and not kshards(n) and not hasattr(n, "local_owner")]
        parent = {n: n for n in col_mms}

        def find(x):
            while parent[x] is not x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra is not rb:
                parent[rb] = ra

        ew_src = {}
        for n in nodes:
            if n.kind == "matmul" and n in parent:
                ew_src[n.res] = n
            elif n.kind in ("lut", "mul"):
                srcs = [ew_src[v] for v in n.ins if v in ew_src and ew_src[v].chips == n.chips]
                if srcs:
                    for s_ in srcs[1:]:
                        union(srcs[0], s_)
                    ew_src[n.res] = srcs[0]
        # 统计非 matmul(主要是注意力 KV cache / pt_loc / mask_loc)对各 (chip, plane) 的基础 SRAM 压力
        chip_load = defaultdict(int)
        plane_load = defaultdict(int)
        from .lower_attention import attn_dims, attn_prefix, head_shards, kv_ops, n_shards
        for n in nodes:
            if n.kind in ("attn", "sattn"):
                op = n.op
                kc_v, vc_v, _, _, KVH = kv_ops(op)
                H, hd = op.heads.value.data, op.head_dim.value.data
                Lc = _shape(kc_v)[0]
                B = _shape(op.q)[0]
                NL = attn_prefix(op) + Lc + B
                S, G = n_shards(op), head_shards(op)
                KT = cdiv(KVH * hd, V)
                alias = kc_v is vc_v
                part_chips = n.chips[:G * S] if G > 1 else n.chips[:S]
                per_seg = cdiv(NL, S)
                for c in part_chips:
                    for kt in range(KT):
                        add_v = per_seg * (1 if alias else 2)
                        plane_load[(c, kt)] += add_v
                        chip_load[c] += add_v
                    # pt_loc 与 mask_loc 都在西侧,分摊到西侧各 plane
                    for p_ in range(t.mxm_planes_per_side):
                        plane_load[(c, p_)] += (2 * per_seg) // t.mxm_planes_per_side
                        chip_load[c] += (2 * per_seg) // t.mxm_planes_per_side

        def tile_weight(n):
            K = _shape(mm_x(n.mm))[1]
            kt = cdiv(K, V)
            return kt * 180 if isinstance(n.mm, MatmulNvfp4Op) else kt * V

        # 2. 按 stage 对列切分 matmul 组选 chip0(按单组余数重量降序,大矩阵如 down/gate/up 优先定位置)
        groups_by_stage = defaultdict(list)
        seen_r = {}
        for n in col_mms:
            r = find(n)
            if r not in seen_r:
                seen_r[r] = []
                groups_by_stage[tuple(n.chips)].append(seen_r[r])
            seen_r[r].append(n)
        for chips_t, grps in groups_by_stage.items():
            chips = list(chips_t)
            tp = len(chips)
            if tp > 1:
                def grp_key(g):
                    return -sum(tile_weight(m) * (cdiv(_shape(m.res)[1], V) % tp) for m in g)
                for g in sorted(grps, key=grp_key):
                    best_c0, best_score = 0, None
                    for c0 in range(tp):
                        sim = {c: chip_load[c] for c in chips}
                        for m in g:
                            nt_tot = cdiv(_shape(m.res)[1], V)
                            w_t = tile_weight(m)
                            for nt in range(nt_tot):
                                sim[chips[(c0 + nt) % tp]] += w_t
                        score = (max(sim.values()), sum((v - sum(sim.values()) / tp) ** 2 for v in sim.values()), c0)
                        if best_score is None or score < best_score:
                            best_score = score
                            best_c0 = c0
                    for m in g:
                        m.chip0 = best_c0
                        nt_tot = cdiv(_shape(m.res)[1], V)
                        w_t = tile_weight(m)
                        for nt in range(nt_tot):
                            chip_load[chips[(best_c0 + nt) % tp]] += w_t
            else:
                for g in grps:
                    for m in g:
                        m.chip0 = 0

        # 3. 逐元素算子(lut / mul)与非 k_block 行切分 matmul 继承上游 chip0
        for n in nodes:
            if n.kind in ("lut", "mul"):
                for v in n.ins:
                    p = pnode.get(v)
                    if p is not None and p.chips == n.chips and hasattr(p, "chip0"):
                        n.chip0 = p.chip0
                        break
            elif n.kind == "matmul" and kshards(n):
                kb = n.op.k_block.value.data if getattr(n.op, "k_block", None) is not None else 0
                if not kb and kshards(n) == len(n.chips):
                    p = pnode.get(n.ins[0])
                    if p is not None and p.chips == n.chips and hasattr(p, "chip0"):
                        n.k_chip0 = p.chip0

        # 4. 按单 tile 重量降序为每个 matmul 分配交错的 W/E plane_order:
        #    较轻的一侧排在偶数位、较重的一侧排在奇数位 ->
        #    1 个 tile 落轻侧(平衡 W/E),2 个 tile 必是一 W 一 E(双侧带宽并行),3 个 tile 两轻一重!
        #    大矩阵(如 down)先定好,后续矩阵自动补齐较轻一侧,避免最后才产生大块 W/E 偏斜。
        mps = t.mxm_planes_per_side

        def alt_planes(c):
            w_ps = sorted(range(mps), key=lambda p_: (plane_load[(c, p_)], p_))
            e_ps = sorted(range(mps, P), key=lambda p_: (plane_load[(c, p_)], p_))
            w_tot = sum(plane_load[(c, p_)] for p_ in w_ps)
            e_tot = sum(plane_load[(c, p_)] for p_ in e_ps)
            a, b = (w_ps, e_ps) if w_tot <= e_tot else (e_ps, w_ps)
            return [p_ for pair in zip(a, b) for p_ in pair]

        def alt_planes_stage(chips):
            w_ps = sorted(range(mps), key=lambda p_: (sum(plane_load[(c, p_)] for c in chips), p_))
            e_ps = sorted(range(mps, P), key=lambda p_: (sum(plane_load[(c, p_)] for c in chips), p_))
            w_tot = sum(plane_load[(c, p_)] for c in chips for p_ in w_ps)
            e_tot = sum(plane_load[(c, p_)] for c in chips for p_ in e_ps)
            a, b = (w_ps, e_ps) if w_tot <= e_tot else (e_ps, w_ps)
            return [p_ for pair in zip(a, b) for p_ in pair]

        mm_nodes = [n for n in nodes if n.kind == "matmul"]
        for n in sorted(mm_nodes, key=lambda m: -tile_weight(m)):
            NT = cdiv(_shape(n.res)[1], V)
            w_t = tile_weight(n)
            S = kshards(n)
            if S:
                avg_p = alt_planes_stage(n.chips)
                n.kplane_order = avg_p
                K = _shape(mm_x(n.mm))[1]
                kb = n.op.k_block.value.data if getattr(n.op, "k_block", None) is not None else 0
                k0 = getattr(n, "k_chip0", 0)
                w_row = 180 if isinstance(n.mm, MatmulNvfp4Op) else V
                for s in range(S):
                    c = n.chips[(k0 + s) % len(n.chips)]
                    nk = len(kshard_tiles(K, S, s, V, kb))
                    for nt in range(NT):
                        plane_load[(c, avg_p[nt % P])] += nk * w_row
            elif hasattr(n, "local_owner"):
                n.plane_order = {c: alt_planes(c) for c in n.chips}
            else:
                n.plane_order = {c: alt_planes(c) for c in n.chips}
                for nt in range(NT):
                    c, p_ = self.chip_plane(n, nt)
                    plane_load[(c, p_)] += w_t

    def mark_local_cols(self, nodes):
        """按 head 切的注意力:q、k、v 的投影(以及中间的逐 head rmsnorm_head / rope)改成“谁要谁算”——
        每个输出列 tile 只在需要它的芯片上各算一份(跨两组的 tile 两边都算),省掉 QKV 的 all-gather 与芯片 0 的 RoPE 瓶颈。"""
        from .lower_attention import head_shards, kv_ops, n_shards
        pnode = {n.res: n for n in nodes}
        for n in nodes:
            if n.kind not in ("attn", "sattn") or head_shards(n.op) <= 1:
                continue
            op, G, S = n.op, head_shards(n.op), n_shards(n.op)
            H, hd, KVH = op.heads.value.data, op.head_dim.value.data, kv_ops(op)[4]
            hch_q = [n.chips[g * S] for g in range(G)]
            hch_kv = [n.chips[g * S + S - 1] for g in range(G)]      # 新 k/v 落在组内最后一段,host 读出也与该芯片对齐
            targets = [(op.q, H // G, hch_q)]
            if KVH >= G:                                             # MQA(KVH=1)各组共用一份 KV,只对 Q 做谁要谁算
                targets += [(op.k_new, KVH // G, hch_kv), (op.v_new, KVH // G, hch_kv)]
            for v, per, hch in targets:
                owner = (lambda hch, per: lambda nt: hch[min(len(hch) - 1, (nt * self.V // hd) // max(1, per))])(hch, per)
                cur = pnode.get(v)
                while cur is not None and cur.chips == n.chips:
                    if cur.kind == "rope" or (cur.kind == "norm" and isinstance(cur.op, RmsNormHeadOp)):
                        cur.local_owner = owner
                        cur = pnode.get(cur.op.x)
                        continue
                    if cur.kind == "matmul" and not kshards(cur):
                        cur.local_owner = owner
                    break

    def _tile_reps(self, n, out, tt):
        """某节点输出 tile tt 在本 stage 需要它的芯片列表与外部目标芯片集合(供 RoPE / rmsnorm_head 按需本地执行)。"""
        users = {c for b in range(out.B) for c, _ in out.needs[(b, tt)]}
        chips_set = set(n.chips)
        reps = sorted(users & chips_set)
        extern = users - set(reps)
        if not reps and extern:
            reps = [out.prod(tt)]
        return reps, extern

    def analyze_needs(self, nodes, rets, seg=None):
        t = self.t
        pnode = {n.res: n for n in nodes}
        # 先填返回值与段外需求,再按逆拓扑序回传需求,使 RoPE / rmsnorm_head 只在真正需要该 tile 的芯片上请求输入
        for r in rets:
            if r not in self.acts:                     # 非激活结果(Gated DeltaNet 的状态),由节点自己处理
                continue
            out = self.acts[r]
            for b in range(out.B):
                for tt in range(out.T):
                    out.needs[(b, tt)].add((out.prod(tt), "W"))
        if seg is not None:
            for v, extra in seg.extra_needs.items():
                if v in self.acts:
                    for key, s in extra.items():
                        self.acts[v].needs[key] |= set(s)
        for n in reversed(nodes):
            if n.kind == "rmsr":                   # norm 融进矩阵乘:每颗芯片各算一份 r(输入要在各芯片的西侧)
                x = self.acts[n.ins[0]]
                for b in range(x.B):
                    for tt in range(x.T):
                        for c in n.chips:
                            x.needs[(b, tt)].add((c, "W"))
            if n.kind == "norm" and isinstance(n.op, RmsNormHeadOp):
                out, x = self.acts[n.res], self.acts[n.op.x]
                D, hd, V = _shape(n.op.x)[1], n.op.head_dim.value.data, self.V
                for nt in range(out.T):
                    reps, extern = self._tile_reps(n, out, nt)
                    if not reps:
                        continue
                    h0, h1 = nt * V // hd, (min(D, (nt + 1) * V) - 1) // hd
                    kts = list(range(h0 * hd // V, ((h1 + 1) * hd - 1) // V + 1))
                    for ri, c in enumerate(reps):
                        only = ({c} | extern) if ri == 0 else {c}
                        for b in range(x.B):
                            if not self.wanted(out, b, nt, only):
                                continue
                            for kt in kts:
                                x.needs[(b, kt)].add((c, "W"))
            elif n.kind == "norm":                 # 一个 token 的所有 tile 都要在同一颗芯片的西侧(每个副本各一份)
                x = self.acts[n.ins[0]]
                for b in range(x.B):
                    for tt in range(x.T):
                        for c in self.norm_replicas(n):
                            x.needs[(b, tt)].add((c, "W"))
            if n.kind == "topk":                   # 稀疏注意力按 head 切时每组芯片各自写入相同的 top-k 索引寄存器
                tchips = getattr(n, "topk_chips", None) or [n.chips[0]]
                for v in n.ins:
                    a = self.acts[v]
                    for b in range(a.B):
                        for tt in range(a.T):
                            for c in tchips:
                                a.needs[(b, tt)].add((c, "W"))
            elif n.kind in ("conv", "gdn", "egate"):  # 激活输入都在西侧(gdn 的 q、k、a、b 经 SXM_W 广播)
                for v in n.ins:
                    a = self.acts[v]
                    for b in range(a.B):
                        for tt in range(a.T):
                            a.needs[(b, tt)].add((n.chips[0], "W"))
            if n.kind == "shuffle":                # 各输入都在西侧,经 SXM_W 置换
                for v in n.ins:
                    a = self.acts[v]
                    for b in range(a.B):
                        for tt in range(a.T):
                            a.needs[(b, tt)].add((n.chips[0], "W"))
            if n.kind == "rope":                   # x 在西侧(经 SXM_W 置换 + 直送 VXM),cos/sin 在东侧;多芯片时按需求本地执行
                V = self.V
                x, cs, sn, out = (self.acts[v] for v in (n.op.x, n.op.cos, n.op.sin, n.res))
                D, hd = x.N, n.op.head_dim.value.data
                partner = rope_partner(D, hd)
                for tt in range(x.T):
                    reps, extern = self._tile_reps(n, out, tt)
                    if not reps:
                        continue
                    lanes = range(tt * V, min(D, (tt + 1) * V))
                    srcs = sorted({int(partner[g]) // V for g in lanes} | {tt})
                    for ri, c in enumerate(reps):
                        only = ({c} | extern) if ri == 0 else {c}
                        for b in range(x.B):
                            if not self.wanted(out, b, tt, only):
                                continue
                            for s in srcs:
                                x.needs[(b, s)].add((c, "W"))
                            cs.needs[(b, tt)].add((c, "E"))
                            sn.needs[(b, tt)].add((c, "E"))
            if n.kind == "matmul" and kshards(n):    # 行切分:第 kt 块只在用到它的那一段的芯片上用
                x, S = self.acts[n.ins[0]], kshards(n)
                kb = n.op.k_block.value.data if getattr(n.op, "k_block", None) is not None else 0
                K = _shape(mm_x(n.mm))[1]
                sides = {t.plane_side(self.kplane(n, nt)) for nt in range(cdiv(_shape(n.res)[1], self.V))}
                src = pnode.get(n.ins[0])
                if kb and src is not None and src.kind in ("attn", "sattn"):
                    from .lower_attention import head_shards, n_shards
                    G, Sa = head_shards(src.op), n_shards(src.op)      # 按 head 切 G 组 × 每组序列并行 Sa 段
                    if G > 1 and G * Sa == S and src.op.heads.value.data // G * src.op.head_dim.value.data == kb * Sa:
                        n.kblock_ok = (S, kb)
                k0 = getattr(n, "k_chip0", 0)
                for s in range(S):
                    for kt in kshard_tiles(K, S, s, self.V, kb):
                        for b in range(x.B):
                            for sd in sides:
                                x.needs[(b, kt)].add((n.chips[(k0 + s) % len(n.chips)], sd))
            elif n.kind == "matmul" and hasattr(n, "local_owner"):    # 谁要谁算:输入在每颗芯片两侧都备一份
                x = self.acts[n.ins[0]]
                for b in range(x.B):
                    for kt in range(x.T):
                        for c in n.chips:
                            for sd in "WE":
                                x.needs[(b, kt)].add((c, sd))
            elif n.kind == "matmul":
                x = self.acts[n.ins[0]]
                N = _shape(n.res)[1]
                for nt in range(cdiv(N, self.V)):
                    c, p = self.chip_plane(n, nt)
                    for b in range(x.B):
                        for kt in range(x.T):
                            x.needs[(b, kt)].add((c, t.plane_side(p)))
            elif n.kind in ("attn", "sattn"):
                attn_needs(self, n, t)
                if n.kind == "sattn":
                    from .lower_attention import head_shards
                    Gs = head_shards(n.op)
                    if Gs > 1 and n.op.sel in pnode:
                        tk = pnode[n.op.sel]
                        tk.topk_chips = sorted(set(getattr(tk, "topk_chips", ())) | set(n.chips[:Gs]))
            elif n.kind == "add" and any(kshards(pnode[v]) for v in n.ins if v in pnode) and len(n.chips) > 1:
                n.replicate = True                     # 一个输入是行切分矩阵乘(各芯片都有):残差加也在各芯片上各做一遍
                for v in n.ins:
                    a = self.acts[v]
                    for b in range(a.B):
                        for tt in range(a.T):
                            for c in n.chips:
                                a.needs[(b, tt)].add((c, "W"))
            elif n.kind in ("add", "lut", "mul"):
                c0 = getattr(n, "chip0", 0)
                for v in n.ins:
                    a = self.acts[v]
                    for b in range(a.B):
                        for tt in range(a.T):            # 16 位的 hi、lo 两个 tile 放在同一颗芯片上
                            a.needs[(b, tt)].add((n.chips[(c0 + a.lt(tt)) % len(n.chips)], "W"))
            elif n.kind == "moe":
                x = self.acts[n.ins[0]]
                F = _shape(n.op.w1)[2]
                sides = {t.plane_side(0)} | {t.plane_side(ft % t.n_planes) for ft in range(cdiv(F, self.V))}
                for b in range(x.B):
                    for kt in range(x.T):
                        for c in n.chips:              # 专家张量并行:每颗芯片都要 x(各算 gate 和自己那段 F)
                            for s in sides:
                                x.needs[(b, kt)].add((c, s))

    def join_carry(self, seg):
        """帧出口与入口必须有完全相同的摆放(出口 = 下一层的入口),所以两者的需求取并集,再并上下一段的需求。"""
        for out_v, in_v in seg.carry.items():
            o, i = self.acts[out_v], self.acts[in_v]
            extra = seg.extra_needs.get(out_v, {})
            for key in set(o.needs) | set(i.needs) | set(extra):
                s = o.needs[key] | i.needs[key] | set(extra.get(key, ()))
                o.needs[key], i.needs[key] = set(s), set(s)
        for v, extra in seg.extra_needs.items():
            if v not in seg.carry:
                for key, s in extra.items():
                    self.acts[v].needs[key] |= set(s)

    def place(self, seg=None):
        carry = seg.carry if seg is not None else {}
        pins = seg.pins if seg is not None else {}
        order = [v for v in self.acts if v not in carry] + [v for v in self.acts if v in carry]
        for v in order:
            act = self.acts[v]
            for (b, tt), need in sorted(act.needs.items()):
                for (c, side) in sorted(need):
                    key = (c, side, b, tt)
                    if v in pins:                 # 前一段已经把它写在这里
                        act.loc[key] = pins[v][key]
                    elif v in carry:              # 帧出口:先占位,帧大小确定后改成 入口地址 + 帧大小
                        s, a = self.acts[carry[v]].loc[key]
                        ph = _PH + len(self.ph)
                        self.ph[ph] = (c, s, a)
                        act.loc[key] = (s, ph)
                    else:
                        s, a = self.alloc.alloc(c, side)
                        act.loc[key] = (s, a)
                        if act.prod is None:          # 函数输入:host 预置(16 位按字节平面:0 = hi,1 = lo)
                            self.preload(c, s, a, act.name, (b, act.lt(tt)), byte=(tt // act.T1) if act.x2 else None)

    def patch_carry(self):
        """帧大小 = 本段在每个 slice 上分配的地址数;出口地址 = 入口地址 + 帧大小(落在下一帧的入口上)。"""
        self.frame = {k: n for k, n in self.alloc.next.items() if n}
        real = {ph: a + self.frame[(c, s)] for ph, (c, s, a) in self.ph.items()}
        for act in self.acts.values():
            for key, (s, a) in act.loc.items():
                if a in real:
                    act.loc[key] = (s, real[a])
        for op in self.ops:
            if (op.kind == OP_READ or op.kind == OP_WRITE) and op.a1 >= _PH:
                op.a1 = real[op.a1]

    # ---------------- 投递 ----------------
    def deliver(self, make_vxm, act: Act, b, tt, p, only=None, stage=False):
        """把 (b, tt) 这个 tile 从芯片 p 送到它的所有需求位置;only 给定时只送到这些芯片(冗余计算的各副本各送各的)。
        stage:发往别的芯片的先落 SRAM、再读出来另起一个刚性组发送(见 deliver_parts)。"""
        t = self.t
        need = act.needs[(b, tt)] if only is None else {(c, s) for c, s in act.needs[(b, tt)] if c in only}
        by_dir = {-1: [], +1: []}
        for (c, side) in sorted(need):
            if c == p:
                by_dir[+1 if side == "E" else -1].append(("w", side))
        # 发往别的芯片:各目标的最短路径合成一棵树,每条 (芯片, 链路) 边只发一次
        tree = {}
        for c in sorted({c for c, _ in need if c != p}):
            node = tree
            for hop in self.route(p, c):
                node = node.setdefault(hop, {})
        for hop in tree:
            by_dir[+1 if t.link_pos(hop[1]) > t.vxm_pos else -1].append(("s", hop))

        def forward(val, frm, l, sub):
            """沿边 (frm, l) 发出 val;到达的芯片若需要就写下,再把值经 VXM 转给子树里的下一跳(无需落 SRAM)。"""
            snd = self.send(val, l, chip=frm)
            nxt, l2 = t.link_peer(frm, l)
            got = self.recv(snd, l2, chip=nxt)
            for side in sorted(s for cc, s in need if cc == nxt):
                s_, a_ = act.loc[(nxt, side, b, tt)]
                self.write(got, s_, a_, chip=nxt)
            for (frm2, l3), sub2 in sub.items():
                forward(self.vxm([got], "copy", nxt), frm2, l3, sub2)

        for d in (-1, +1):
            if not by_dir[d]:
                continue
            v = make_vxm()
            # 本芯片也要这个 tile 时直接从那份读回来再发;否则另找个地址暂存(同拍两次写同一个 slice 会撞写口)
            local = [act.loc[(p, it[1], b, tt)] for it in by_dir[d] if it[0] == "w"]
            tmp = local[0] if local else None
            for item in by_dir[d]:
                if item[0] == "w":
                    s, a = act.loc[(p, item[1], b, tt)]
                    self.write(v, s, a, chip=p)
                    continue
                (frm, l) = item[1]
                if stage:
                    if tmp is None:
                        tmp = self.alloc.alloc(p, "W" if d < 0 else "E")
                        self.write(v, *tmp, chip=p)
                    forward(self.read(*tmp, chip=p), frm, l, tree[item[1]])
                    continue
                forward(v, frm, l, tree[item[1]])

    def route(self, a, b):
        """芯片 a 到 b 的最短链路路径 [(发送芯片, 链路号), ...](node 内全互联,node 间只有 7 号芯片 -> 下一个 node 的 0 号芯片)。"""
        if not hasattr(self, "_routes"):
            self._routes = {}
        if (a, b) not in self._routes:
            t, prev, frontier = self.t, {a: None}, [a]
            while frontier and b not in prev:
                nxt = []
                for c in frontier:
                    for l in range(16):
                        pe = t.link_peer(c, l)
                        if pe is not None and pe[0] not in prev and 0 <= pe[0] < max(self.n_chips, a + 1, b + 1):
                            prev[pe[0]] = (c, l)
                            nxt.append(pe[0])
                frontier = nxt
            if b not in prev:
                raise LoweringError(f"芯片 {a} 到 {b} 没有链路可达")
            path, c = [], b
            while prev[c] is not None:
                path.append(prev[c])
                c = prev[c][0]
            self._routes[(a, b)] = path[::-1]
        return self._routes[(a, b)]

    def vxm(self, ins, fn, chip, result=True, f32_out=False, **kw):
        args = {"fn": fn}
        for k, v in kw.items():
            if v is None or v is False:
                continue
            if isinstance(v, DenseArrayBase):
                args[k] = list(v.get_values())
            else:
                args[k] = v
        slot = args.get("slot", -1)
        rslot = args.get("rslot", -1)
        w = 4 if f32_out else (1 if result else 0)
        flags = (FLAG_RES | FLAG_F32) if f32_out else (FLAG_RES if result else 0)
        op = self._push(FastOp(OP_VXM, chip, "VXM", fn, slot, rslot, args, tuple(ins), w, flags, self.cur_src))
        return op if result else None

    # ---------------- 各类节点 ----------------
    def install_tile(self, chip, plane, rows_loc, reg=None, fmt=None, n_rows=None):
        """装一个 320×320 的权重 tile。n_rows < V 时只装前 n_rows 行:其余行保留 plane 里的旧值,
        调用方必须保证输入向量在这些 lane 上为 0(SXM 广播 / 收集时未指定的 lane 填 0)。"""
        n_r = self.V if n_rows is None else n_rows
        if reg is None and self._before_idx is None:
            locs = (rows_loc if len(rows_loc) == n_r else rows_loc[:n_r]) if isinstance(rows_loc, list) else [rows_loc(r) for r in range(n_r)]
            f_norm = None if fmt == "i8" else fmt
            t_id = self._act_n.get((chip, plane), 0) if self._shadow_depth > 1 else -1
            self.ops.append(FastOp(OP_INSTALL_TILE, chip, mxm_name(plane), plane, len(locs), t_id,
                                   (locs, f_norm, None, None, None), _EMPTY, 0, 0, self.cur_src))
            self.activate(plane, chip)
            return
        for r in range(n_r):
            s, a = rows_loc[r] if isinstance(rows_loc, list) else rows_loc(r)
            rd = self.read(s, a, chip=chip) if reg is None else self.read_ind(s, a, 1, reg, chip=chip)
            self.install(rd, plane, r, chip=chip, fmt=fmt)
        self.activate(plane, chip=chip)

    def place_fp4_tile(self, n, c, p, kt, nt, wloc):
        """NVFP4 的一个 320×320 tile:160 个打包向量(每个两行)+ 20 个块 scale 向量。
        每个块(16 行 = 8 个打包向量)连同它的 scale 放在 9 个不同 slice 上 —— 它们在同一拍装进 MXM。"""
        V, side = self.V, self.t.plane_side(p)
        wq, ws = (self.names[v] for v in mm_w(n.mm))
        for blk in range(V // NVFP4_BLOCK):
            used = set()
            s, a = self.alloc.alloc(c, side, avoid=used)
            used.add(s)
            wloc[(kt, "s", blk, nt)] = (s, a)
            self.preload(c, s, a, ws, (kt * (V // NVFP4_BLOCK) + blk, nt))
            for j in range(NVFP4_BLOCK // 2):
                i = blk * NVFP4_BLOCK // 2 + j
                s, a = self.alloc.alloc(c, side, avoid=used)
                used.add(s)
                wloc[(kt, "q", i, nt)] = (s, a)
                self.preload(c, s, a, wq, (kt * V // 2 + i, nt))

    def install_fp4_tile(self, c, p, kt, nt, wloc):
        V = self.V
        for blk in range(V // NVFP4_BLOCK):
            sc = self.read(*wloc[(kt, "s", blk, nt)], chip=c)
            for j in range(NVFP4_BLOCK // 2):
                i = blk * NVFP4_BLOCK // 2 + j
                rd = self.read(*wloc[(kt, "q", i, nt)], chip=c)
                self.install4(rd, sc, p, 2 * i, chip=c)
        self.activate(p, chip=c)

    def kplane(self, n, nt):
        """行切分矩阵乘:第 nt 个输出列 tile 用哪个 plane(每颗芯片都算全部输出列)。"""
        order = getattr(n, "kplane_order", None)
        if order is not None:
            return order[nt % self.t.n_planes]
        return (getattr(n, "plane0", 0) + nt) % self.t.n_planes

    def lower_matmul_rows(self, n, S):
        """行切分(Megatron 式):K 按 320 行一块,第 kt 块归第 kt % S 段,在 chips[段 % tp] 上算(输入只用本地的块,
        不必 all-gather)。每段对全部输出列给出部分和,送到每颗要用输出的芯片,那里按段的顺序相加、重量化 ——
        一跳 all-reduce,输出在这些芯片上各有一份。支持普通 8 位权重、NVFP4 权重以及 fold_norm(requant_r)。
        部分和的传输格式(k_fmt):
          省略:舍入成 float32,4 个字节平面,归约后再乘 r(若有)和 scale 重量化;
          e4m3x2 / e4m3:各段先乘 scale 与 r(若有)再编码,2 个 / 1 个字节平面,流量减半 / 只剩 1/4。"""
        t, V = self.t, self.V
        x, out = self.acts[n.ins[0]], self.acts[n.res]
        K, N = _shape(mm_x(n.mm))[1], _shape(n.res)[1]
        KT, NT = cdiv(K, V), cdiv(N, V)
        fp4 = isinstance(n.mm, MatmulNvfp4Op)
        wname = None if fp4 else self.names[mm_w(n.mm)[0]]
        xf, fo = fmt_of(mm_x(n.mm)), fmt_of(n.res)
        wf = "nvfp4" if fp4 else fmt_of(mm_w(n.mm)[0])
        ush = UNIT_SHIFT[xf] + UNIT_SHIFT[wf]
        relu = n.op.relu is not None
        pc = getattr(n, "scales", None) is not None
        rr = getattr(n, "rr", None)
        scale = n.op.scale.value.data if getattr(n.op, "scale", None) is not None else 1.0
        kf = n.op.k_fmt.data if getattr(n.op, "k_fmt", None) is not None else None
        NP = KFMT_PLANES[kf] if kf else 4             # 每个部分和 tile 的字节平面数
        chips, B = n.chips, x.B
        if getattr(n, "fuse", None):                  # 融了残差加:输出的使用者看加法的结果
            out = self.acts[n.fuse[0].res]
        kb = n.op.k_block.value.data if getattr(n.op, "k_block", None) is not None else 0
        tiles_of = {s: kshard_tiles(K, S, s, V, kb) for s in range(S)}
        shards = [s for s in range(S) if tiles_of[s]]
        if kb and getattr(n, "kblock_ok", None) != (S, kb):
            raise LoweringError("k_block 行切分只能接在按 head 切、每组正好 k_block 列的注意力后面(输入 tile 在组外为 0)")
        users = sorted({c for need in out.needs.values() for c, _ in need})
        reps = [c for c in chips if c in users] or chips[:1]
        extern = set(users) - set(reps)

        cache = {}
        bcache = {}

        def scale_planes(c, nt):                       # 逐通道 scale 的 4 个字节平面(放东侧不同 slice,每颗芯片每个 tile 一份)
            if (c, nt) not in cache:
                used = {l[0] for l in bcache.get((c, nt), ())}
                locs = []
                for byte in range(4):
                    s_, a_ = self.alloc.alloc(c, "E", avoid=used)
                    used.add(s_)
                    locs.append((s_, a_))
                    self.preload(c, s_, a_, self.names[n.scales], (nt,), byte=byte)
                cache[(c, nt)] = locs
            return cache[(c, nt)]

        def bias_planes(c, nt):                        # bias(int32) 的 4 个字节平面(归约时加在输出上,与 scale 不撞 slice)
            if (c, nt) not in bcache:
                used = {l[0] for l in cache.get((c, nt), ())}
                locs = []
                for byte in range(4):
                    s_, a_ = self.alloc.alloc(c, "E", avoid=used)
                    used.add(s_)
                    locs.append((s_, a_))
                    self.preload(c, s_, a_, self.names[n.bias], (nt,), byte=byte)
                bcache[(c, nt)] = locs
            return bcache[(c, nt)]
        k0 = getattr(n, "k_chip0", 0)
        parts = {}
        for s in shards:                               # 第 s 段的部分和(NP 个字节平面)送到各个 reps
            pa = Act(f"{out.name}_kp{s}", NP * B, N)
            pa.prod = (lambda c: lambda tt: c)(chips[(k0 + s) % len(chips)])
            for r in range(NP * B):
                for nt in range(NT):
                    pa.needs[(r, nt)] = {(c, "W") for c in reps}
                    for c in reps:
                        pa.loc[(c, "W", r, nt)] = self.alloc.alloc(c, "W")
            parts[s] = pa
        rec = self.record_preloads
        pre_append = self.preloads.append
        for s in shards:
            c = chips[(k0 + s) % len(chips)]
            kts = tiles_of[s]
            wloc, work = {}, defaultdict(list)
            for nt in range(NT):
                p = self.kplane(n, nt)
                side = t.plane_side(p)
                for kt in kts:
                    work[p].append((nt, kt))
                    if fp4:
                        self.place_fp4_tile(n, c, p, kt, nt, wloc)
                        continue
                    locs = self.alloc.alloc_tile(c, side, V)
                    wloc[(kt, nt)] = locs
                    if rec:
                        base_r = kt * V
                        for r, (sl_, ad_) in enumerate(locs):
                            pre_append((c, sl_, ad_, wname, (base_r + r, nt), None, None))
            for p, (nt, kt) in self.interleave(work):
                side = t.plane_side(p)
                if fp4:
                    self.install_fp4_tile(c, p, kt, nt, wloc)
                else:
                    self.install_tile(c, p, wloc[(kt, nt)], fmt=wf)
                for b in range(B):
                    xr = self.read(*x.loc[(c, side, b, kt)], chip=c)
                    if kt != kts[-1]:
                        self.matvec(xr, p, b, kt == kts[0], chip=c, fmt=xf)
                        continue
                    mv = self.matvec_out(xr, p, b, kt == kts[0], chip=c, fmt=xf)
                    # 先存进 slot,各字节平面再各自从 slot 读出投递(同一组里几次发送会抢同一条链路)
                    fs_ = self.vslot
                    self.vslot += 1
                    if kf:
                        sp = [self.read(*l, chip=c) for l in scale_planes(c, nt)] if pc else []
                        rs = self.r_slot[(rr, c)] + b if rr is not None else None
                        self.vxm([mv, *sp], "kstore", c, result=False, slot=fs_, rslot=rs, ush=ush or None,
                                 scale=scale, pc=pc, fb=_f(kf), fs=_farr([kshard_headroom(S)]))
                    else:
                        self.vxm([mv], "fstore", c, result=False, slot=fs_, ush=ush or None)
                    for d in range(NP):
                        self.deliver(lambda c=c, d=d, fs_=fs_: self.vxm(
                            [], "kplane" if kf else "accp", c, slot=fs_, dim=d, fb=_f(kf) if kf else None),
                            parts[s], NP * b + d, nt, c)
        # 归约 + 重量化:每颗要用输出的芯片各做一遍(按段的顺序 float32 相加)
        fn = ("kout" if kf else "prq") + ("_relu" if relu else "")
        for ri, c in enumerate(reps):
            for b in range(B):
                for nt in range(NT):
                    only = {c} | (set(extern) if nt % len(reps) == ri else set())
                    if not self.wanted(out, b, nt, only):
                        continue
                    slot = self.vslot
                    self.vslot += 1
                    for i, s in enumerate(shards):
                        locs = self.distinct(c, [parts[s].loc[(c, "W", NP * b + d, nt)] for d in range(NP)], ["W"] * NP)
                        self.vxm([self.read(*l, chip=c) for l in locs], "kadd" if kf else "padd", c,
                                 result=False, slot=slot, first=(i == 0), alus=2, fb=_f(kf) if kf else None,
                                 fs=_farr([kshard_headroom(S)]) if kf else None)
                    extra, av = [], set()
                    if n.bias is not None:
                        bp = bias_planes(c, nt)
                        extra.extend(self.read(*l, chip=c) for l in bp)
                        av.update(l[0] for l in bp)
                    if pc and not kf:
                        sp = scale_planes(c, nt)
                        extra.extend(self.read(*l, chip=c) for l in sp)
                        av.update(l[0] for l in sp)
                    rs = self.r_slot[(rr, c)] + b if (rr is not None and not kf) else None
                    self.emit_out(n, c, b, nt, extra, fn,
                                  dict(slot=slot, rslot=rs, scale=scale, pc=pc and not kf, fo=_f(fo)), only,
                                  avoid=av)

    def lower_matmul(self, n):
        S = kshards(n)
        if S:
            return self.lower_matmul_rows(n, S)
        t, V = self.t, self.V
        x, out = self.acts[n.ins[0]], self.acts[n.res]
        K, N = _shape(mm_x(n.mm))[1], _shape(n.res)[1]
        KT, NT = cdiv(K, V), cdiv(N, V)
        wname = self.names[mm_w(n.mm)[0]]
        fn = "requant_relu" if n.op.relu is not None else "requant"
        scale = n.op.scale.value.data if getattr(n.op, "scale", None) is not None else 1.0
        rr = getattr(n, "rr", None)
        if rr is not None:                            # norm 融进矩阵乘:输出重量化时再乘本芯片 slot 里的 r
            fn = "requant_r_relu" if n.op.relu is not None else "requant_r"
        fp4 = isinstance(n.mm, MatmulNvfp4Op)
        # 每个输出列 tile 在哪些 (芯片, plane) 上算:普通列切分各算一份;“谁要谁算”时需要它的每颗芯片各算一份
        assign, only_of = [], {}
        if hasattr(n, "local_owner"):
            cnt = defaultdict(int)
            for nt in range(NT):
                users = {c for b in range(x.B) for c, _ in out.needs[(b, nt)]}
                cs = sorted(users & set(n.chips)) or [n.local_owner(nt)]
                extern = users - set(cs)
                for i, c in enumerate(cs):
                    ord_c = getattr(n, "plane_order", {}).get(c)
                    p_ = ord_c[cnt[c] % t.n_planes] if ord_c else (getattr(n, "plane0", 0) + cnt[c]) % t.n_planes
                    assign.append((nt, c, p_))
                    cnt[c] += 1
                    only_of[(nt, c)] = {c} | (extern if i == 0 else set())
        else:
            assign = [(nt, *self.chip_plane(n, nt)) for nt in range(NT)]
        wlocs = defaultdict(dict)                     # 芯片 -> {(kt, nt): [V 个位置] 或 FP4 的键: 位置}
        work = defaultdict(list)
        rec = self.record_preloads
        pre_append = self.preloads.append
        for nt, c, p in assign:
            wloc = wlocs[c]
            side = t.plane_side(p)
            for kt in range(KT):
                work[(c, p)].append((nt, kt))
                if fp4:
                    self.place_fp4_tile(n, c, p, kt, nt, wloc)
                    continue
                locs = self.alloc.alloc_tile(c, side, V)
                wloc[(kt, nt)] = locs
                if rec:
                    base_r = kt * V
                    for r, (sl_, ad_) in enumerate(locs):
                        pre_append((c, sl_, ad_, wname, (base_r + r, nt), None, None))
        # bias(int32)和逐通道 scale(float32)都拆成 4 个字节平面,放在 plane 对侧、互不相同的 slice 上
        # (同拍读出、互不抢读口,也不会和本组里读 x 的那个 slice 冲突)
        planes = {}                                  # (nt, 芯片, 名字) -> [4 个位置]
        extras = [(nm_, v) for nm_, v in (("bias", n.bias), ("scales", getattr(n, "scales", None))) if v is not None]
        for nt, c, p in assign:
            other = "E" if t.plane_side(p) == "W" else "W"
            used = set()
            for key, v in extras:
                locs = []
                for byte in range(4):
                    s, a = self.alloc.alloc(c, other, avoid=used)
                    used.add(s)
                    locs.append((s, a))
                    self.preload(c, s, a, self.names[v], (nt,), byte=byte)
                planes[(nt, c, key)] = locs
        pc = getattr(n, "scales", None) is not None
        xf, fo = fmt_of(mm_x(n.mm)), fmt_of(n.res)
        wf = "nvfp4" if fp4 else fmt_of(mm_w(n.mm)[0])
        ush = UNIT_SHIFT[xf] + UNIT_SHIFT[wf]
        for (c, p), (nt, kt) in self.interleave(work):
            side = t.plane_side(p)
            wloc = wlocs[c]
            if fp4:
                self.install_fp4_tile(c, p, kt, nt, wloc)
            else:
                self.install_tile(c, p, wloc[(kt, nt)], fmt=wf)
            for b in range(x.B):
                xr = self.read(*x.loc[(c, side, b, kt)], chip=c)
                if kt < KT - 1:
                    self.matvec(xr, p, b, kt == 0, chip=c, fmt=xf)
                    continue
                mv = self.matvec_out(xr, p, b, kt == 0, chip=c, fmt=xf)
                extra = [self.read(*loc, chip=c) for key, _ in extras for loc in planes[(nt, c, key)]]
                rs = self.r_slot[(rr, c)] + b if rr is not None else None
                self.emit_out(n, c, b, nt, [mv, *extra], fn, dict(scale=scale, pc=pc, fo=_f(fo), ush=ush or None, slot=rs),
                              only_of.get((nt, c)), avoid={l[0] for key, _ in extras for l in planes[(nt, c, key)]})

    def read_operands(self, c, b, tt, acts):
        """读逐元素算子的多个操作数;若两个操作数恰好在同一个 slice(读口冲突且必须同拍到达),
        先把其中一个搬到别的 slice。"""
        locs = [a.loc[(c, "W", b, tt)] for a in acts]
        if len(locs) == 2 and locs[0][0] == locs[1][0]:
            if locs[0] == locs[1]:
                rd = self.read(*locs[0], chip=c)
                return [rd, rd]
            s2, a2 = self.alloc.alloc(c, "W", avoid={locs[0][0]})
            rd = self.read(*locs[1], chip=c)
            self.write(self.vxm([rd], "copy", c), s2, a2, chip=c)
            locs[1] = (s2, a2)
        return [self.read(s, a, chip=c) for s, a in locs]

    def read_tiles(self, c, b, tt, acts, avoid=()):
        """读逐元素算子各操作数的逻辑 tile tt(16 位操作数读 hi、lo 两个);同组读口冲突的先搬走。
        avoid:同一组里别的读已经占用的 slice。"""
        locs = [a.loc[(c, "W", b, p)] for a in acts for p in a.tiles(tt)]
        if len(locs) == 2 and locs[0] == locs[1] and locs[0][0] not in avoid:     # 同一个值用两次:读一次
            rd = self.read(*locs[0], chip=c)
            return [rd, rd]
        locs = self.distinct(c, locs, ["W"] * len(locs), avoid)
        return [self.read(s, a, chip=c) for s, a in locs]

    def emit_out(self, M, c, b, tt, ins, fn, kw, only=None, avoid=()):
        """矩阵乘输出的那条 VXM 指令(重量化)。M 融了残差加时:同一条指令顺带读残差 tile、做加法,
        投递的是加法的结果(指令归到加法节点名下,层模板复用据此替换各层的残差系数)。"""
        fz = getattr(M, "fuse", None)
        if fz is None:
            self.deliver_parts(lambda part: self.vxm(ins, fn, c, part=part, **kw), self.acts[M.res], b, tt, c, only)
            return
        A, ai, other, first = fz
        saved, self.cur_src = self.cur_src, ai
        # 残差 tile 的读(以及读口冲突时先搬到别的 slice 的那几条)插到本组第一条指令之前:调度器按程序顺序
        # 排刚性组,搬运若排在组后面,组里的读会被排到搬运的写之前
        self._before_idx = self._group_head_idx(ins)
        try:
            resid = self.read_tiles(c, b, tt, [self.acts[other]], avoid)     # 避开本组 bias / scale 字节平面占用的 slice
        finally:
            self._before_idx = None
        relu = fn.endswith("_relu")
        base = fn[:-5] if relu else fn
        ffn = {"requant": "rqadd", "requant_r": "rqadd", "kout": "koadd", "prq": "pqadd"}[base]
        kw = dict(kw, fa=_f(fmt_of(M.res)), fb=_f(fmt_of(other)), fo=_f(fmt_of(A.res)),
                  fs=_farr([A.op.scale_a.value.data, A.op.scale_b.value.data, float(first), float(relu),
                            float(base == "requant_r" or getattr(M, "rr", None) is not None)]))
        self.deliver_parts(lambda part: self.vxm(ins + resid, ffn, c, part=part, **kw), self.acts[A.res], b, tt, c, only)
        self.cur_src = saved

    def _group_head_idx(self, vals):
        """vals(及其直接操作数)里程序顺序最早的那条指令在 self.ops 中的下标 —— 都是本节点刚发出的,往回找几条就到。"""
        if not vals:
            return None
        want = set()
        for op in vals:
            want.add(op)
            want.update(op.ins)
        ops = self.ops
        head = None
        for idx in range(len(ops) - 1, -1, -1):
            op = ops[idx]
            if op in want:
                want.discard(op)
                head = idx
                if not want:
                    break
        return head

    def wanted(self, out, b, tt, only):
        """only 给定时:这个 tile 在 only 里的芯片上有没有需求(没有就不必算,免得读出的值没人用)。"""
        return only is None or any(c in only for c, _ in out.needs[(b, out.tiles(tt)[0])])

    def deliver_parts(self, make, out, b, tt, c, only=None):
        """输出 16 位时 hi、lo 各一条 VXM 指令(part = 0 / 1),分别投递到物理 tile tt 和 T1 + tt。"""
        if not out.x2:
            self.deliver(lambda: make(None), out, b, tt, c, only)
            return
        # hi、lo 两条 VXM 读同一批操作数,落在同一个刚性组里、同拍出结果;若都直接发往别的芯片,
        # 同一条链路在同一拍要两个发送口(一次发送占链路 c2c_ser 拍)。lo 发往别的芯片的先落 SRAM,另起一组再发。
        for part in (0, 1):
            self.deliver(lambda part=part: make(part), out, b, out.tiles(tt)[part], c, only, stage=part == 1)

    def lower_add(self, n):
        if getattr(n, "fused", False):              # 已融进前面矩阵乘的输出
            return
        a, b_, out = self.acts[n.op.a], self.acts[n.op.b], self.acts[n.res]
        sa, sb = n.op.scale_a.value.data, n.op.scale_b.value.data
        fk = dict(fa=_f(fmt_of(n.op.a)), fb=_f(fmt_of(n.op.b)), fo=_f(fmt_of(n.res)))
        if getattr(n, "replicate", False):            # 两个输入各芯片都有:每颗要用输出的芯片各算一遍,不再 all-gather
            users = {c for need in out.needs.values() for c, _ in need}
            reps = [c for c in n.chips if c in users] or n.chips[:1]
            extern = users - set(reps)
            for ri, c in enumerate(reps):
                for b in range(out.B):
                    for tt in range(out.T1):
                        only = {c} | (extern if tt % len(reps) == ri else set())   # 送往别的 stage 的按 tile 分给各副本
                        if not self.wanted(out, b, tt, only):
                            continue
                        rd = self.read_tiles(c, b, tt, [a, b_])
                        self.deliver_parts(lambda part, rd=rd, c=c: self.vxm(rd, "add2", c, scale=sa, scale_b=sb,
                                                                             part=part, **fk), out, b, tt, c, only)
            return
        for b in range(out.B):
            for tt in range(out.T1):
                c = out.prod(tt)
                rd = self.read_tiles(c, b, tt, [a, b_])
                self.deliver_parts(lambda part, rd=rd, c=c: self.vxm(rd, "add2", c, scale=sa, scale_b=sb, part=part,
                                                                     **fk), out, b, tt, c)

    def lower_mul(self, n):
        a, b_, out = self.acts[n.op.a], self.acts[n.op.b], self.acts[n.res]
        sc = n.op.scale.value.data
        fk = dict(fa=_f(fmt_of(n.op.a)), fb=_f(fmt_of(n.op.b)), fo=_f(fmt_of(n.res)))
        for b in range(out.B):
            for tt in range(out.T):
                c = out.prod(tt)
                ra, rb = self.read_operands(c, b, tt, [a, b_])
                self.deliver(lambda ra=ra, rb=rb, c=c: self.vxm([ra, rb], "mul2", c, scale=sc, **fk), out, b, tt, c)

    def lower_attn(self, n):
        lower_attention(self, n)

    def distinct(self, c, locs, sides, avoid=()):
        """同一刚性组里的多个读如果落在同一个 slice 上(读口冲突且必须同拍发出),先把冲突的搬到别的 slice。
        avoid:本组别的读已经占用的 slice。"""
        used, out = set(avoid), []
        for loc, sd in zip(locs, sides):
            if loc[0] in used:
                s2, a2 = self.alloc.alloc(c, sd, avoid=used)
                rd = self.read(*loc, chip=c)
                self.write(self.vxm([rd], "copy", c), s2, a2, chip=c)
                loc = (s2, a2)
            used.add(loc[0])
            out.append(loc)
        return out

    def lower_rope(self, n):
        """RoPE:配对 lane 的值由 SXM 置换得到(可来自相邻 tile),与 x、cos、sin 同拍到达 VXM。
        多芯片时按需求在用到该 tile 的各芯片上本地执行(消除芯片 0 汇聚/广播瓶颈)。"""
        V = self.V
        x, cs, sn, out = (self.acts[v] for v in (n.op.x, n.op.cos, n.op.sin, n.res))
        D, hd = x.N, n.op.head_dim.value.data
        partner = rope_partner(D, hd)
        for tt in range(x.T):
            reps, extern = self._tile_reps(n, out, tt)
            if not reps:
                continue
            lanes = range(tt * V, min(D, (tt + 1) * V))
            srcs = sorted({int(partner[g]) // V for g in lanes})
            perm = [-1] * V
            for g in lanes:
                perm[g - tt * V] = srcs.index(int(partner[g]) // V) * V + int(partner[g]) % V
            for ri, c in enumerate(reps):
                only = ({c} | extern) if ri == 0 else {c}
                for b in range(x.B):
                    if not self.wanted(out, b, tt, only):
                        continue
                    src_locs = self.distinct(c, [x.loc[(c, "W", b, s)] for s in srcs], ["W"] * len(srcs))
                    xs = self.perm([self.read(*l, chip=c) for l in src_locs], "SXM_W", perm, chip=c)
                    rx = self.read(*x.loc[(c, "W", b, tt)], chip=c)
                    lc, ls = self.distinct(c, [cs.loc[(c, "E", b, tt)], sn.loc[(c, "E", b, tt)]], ["E", "E"])
                    rc = self.read(*lc, chip=c)
                    rs = self.read(*ls, chip=c)
                    self.deliver(lambda rx=rx, xs=xs, rc=rc, rs=rs, c=c: self.vxm(
                        [rx, xs, rc, rs], "rope", c, fa=_f(fmt_of(n.op.x)), fo=_f(fmt_of(n.res))), out, b, tt, c, only)

    def _install_ones(self, c, planes):
        """在芯片 c 的西侧准备全 1 矩阵并装进 planes(如 (0,) 或 (0, 1))。
        多个 plane 时各用互不重叠的 slice 池,避免抢读口、让两 plane 并行装载;
        slice 数随 install_rows_per_cycle 扩展(不再写死上限 8)。"""
        t = self.t
        n_p = len(planes)
        ns = t.mem_slices_per_side
        if ns < n_p:
            ones, used = [], set()
            for _ in range(ns):
                s, a = self.alloc.alloc(c, "W", avoid=used)
                used.add(s)
                ones.append((s, a))
                self.preload(c, s, a, "__ones__", (0, 0), xform="ones")
            for p in planes:
                self.install_tile(c, p, lambda r: ones[r % len(ones)])
            return
        per = max(1, min(ns // n_p, t.install_rows_per_cycle))
        ones, used = [], set()
        for _ in range(per * n_p):
            s, a = self.alloc.alloc(c, "W", avoid=used)
            used.add(s)
            ones.append((s, a))
            self.preload(c, s, a, "__ones__", (0, 0), xform="ones")
        for idx_p, p in enumerate(planes):
            base = idx_p * per
            self.install_tile(c, p, lambda r, base=base, per=per: ones[base + r % per])

    def lower_layernorm(self, n, c, only=None):
        """LayerNorm:在 RMSNorm 的做法上再用全 1 矩阵求 Σx。
        int8:x² 的高低字节走 plane 0 / 1,x 本身走 plane 0 的另一个累加器 slot —— Σx、Σx² 都是精确整数;
        FP8:x²/SQ_SCALE 编码成 E4M3 走 plane 0,x 走 plane 1(按 FP8 整数单位精确累加);
        16 位(双 E4M3):x² 走 plane 0,lo 字节走 plane 1(slot B+b)先存 lnsx,hi 字节走 plane 1(slot b)进 lnst 精确求和。
        μ 和 1/σ 存进 VXM slot,再逐 tile 算 (x − μ)·w·r·scale_out + b·scale_b。"""
        t, V, op = self.t, self.V, n.op
        x, out = self.acts[op.x], self.acts[n.res]
        D, T, B = _shape(op.x)[1], x.T1, x.B
        s_in, s_out, s_b, eps = (getattr(op, k).value.data for k in ("scale_in", "scale_out", "scale_b", "eps"))
        self._install_ones(c, (0, 1))
        wloc, bloc = {}, {}
        for tt in range(T):                            # w、b 放在东侧不同 slice 上
            wloc[tt] = self.alloc.alloc(c, "E")
            bloc[tt] = self.alloc.alloc(c, "E", avoid={wloc[tt][0]})
            self.preload(c, *wloc[tt], self.names[op.w], (tt,))
            self.preload(c, *bloc[tt], self.names[op.b], (tt,))
        vs = self.vslot
        self.vslot += B
        fa, fo = fmt_of(op.x), fmt_of(n.res)
        for b in range(B):
            for tt in range(T):
                last, first = tt == T - 1, tt == 0
                mv = (lambda v, p, s, f=None: self.matvec_out(v, p, s, first, chip=c, fmt=f)) if last \
                    else (lambda v, p, s, f=None: self.matvec(v, p, s, first, chip=c, fmt=f))
                if fa == "i8":
                    # x 另读一次直接流向西侧 MXM 求 Σx(VXM 在东边,一条 stream 只能往一个方向)
                    rx2 = self.read_tiles(c, b, tt, [x])[0]
                    sx = mv(rx2, 0, B + b)                    # Σx 与 hi 同在 plane 0:先单独交给 VXM 存起来(先发,保证先排)
                    if last:
                        self.vxm([sx], "lnsx", c, result=False, slot=vs + b)
                    (rx,) = self.read_tiles(c, b, tt, [x])
                    hi, lo = self.vxm([rx], "sqhi", c), self.vxm([rx], "sqlo", c)
                    res = [mv(hi, 0, b), mv(lo, 1, b)]
                    if last:
                        self.vxm(res, "lnst", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D, lanes=T * V)
                elif fa == "e4m3x2":
                    rlo2 = self.read(*x.loc[(c, "W", b, T + tt)], chip=c)
                    slo = mv(rlo2, 1, B + b, "e4m3")          # Σlo 先存进 slot,再由 lnst 与 Σhi 精确合并
                    if last:
                        self.vxm([slo], "lnsx", c, result=False, slot=vs + b)
                    rxs = self.read_tiles(c, b, tt, [x])
                    sq = self.vxm(rxs, "sqf", c, fa=fa)
                    rhi2 = self.read(*x.loc[(c, "W", b, tt)], chip=c)
                    res = [mv(sq, 0, b, SQ_FMT), mv(rhi2, 1, b, "e4m3")]
                    if last:
                        self.vxm(res, "lnst", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D,
                                 fa=fa, ush=UNIT_SHIFT[SQ_FMT])
                else:
                    rx2 = self.read_tiles(c, b, tt, [x])[0]
                    (rx,) = self.read_tiles(c, b, tt, [x])
                    sq = self.vxm([rx], "sqf", c, fa=fa)
                    res = [mv(sq, 0, b, SQ_FMT), mv(rx2, 1, b, fa)]
                    if last:
                        self.vxm(res, "lnst", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D,
                                 fa=fa, ush=UNIT_SHIFT[SQ_FMT])
        for b in range(B):
            for tt in range(T):
                if not self.wanted(out, b, tt, only):
                    continue
                rxs = self.read_tiles(c, b, tt, [x])
                rw = self.read(*wloc[tt], chip=c)
                rb = self.read(*bloc[tt], chip=c)
                self.deliver_parts(lambda part, rxs=rxs, rw=rw, rb=rb, b=b: self.vxm(
                    rxs + [rw, rb], "lnmul", c, slot=vs + b, scale=s_out, scale_b=s_b, fa=_f(fa), fo=_f(fo), part=part),
                    out, b, tt, c, only)

    def norm_replicas(self, n):
        """RMSNorm / LayerNorm 在 stage 的每颗芯片上各算一遍:输入照样要 all-gather 一跳,
        但输出就在本地,省掉“算完再广播给各芯片的矩阵乘”那一跳链路(约 500 拍)。"""
        return list(n.chips) if len(n.chips) > 1 else n.chips[:1]

    def lower_norm(self, n):
        if isinstance(n.op, RmsNormHeadOp):
            self.lower_rmsnorm_head(n)
            return
        out = self.acts[n.res]
        users = {c for need in out.needs.values() for c, _ in need}
        reps = [c for c in self.norm_replicas(n) if c in users] or n.chips[:1]   # 只在用得到输出的芯片上算
        extern = users - set(reps)
        for i, c in enumerate(reps):
            only = None if len(reps) == 1 else ({c} | extern if i == 0 else {c})
            fn = self.lower_layernorm if isinstance(n.op, LayerNormOp) else self.lower_rmsnorm
            fn(n, c, only)

    def lower_rmsr(self, n):
        """norm 融进矩阵乘:只算 r = 1/rms(x)(方法同 RMSNorm 的前半段),在 stage 的每颗芯片上各存一份在 VXM slot 里;
        norm 的权重已折进后面矩阵乘的权重,r 在那些矩阵乘输出重量化时乘上 —— 矩阵乘不必等 norm,直接从 x 开始。"""
        t, V, op = self.t, self.V, n.op
        x = self.acts[op.x]
        if x.x2:
            raise LoweringError("rms_r 暂不支持 16 位输入")
        D, T = _shape(op.x)[1], x.T1
        s_in, eps = op.scale_in.value.data, op.eps.value.data
        fa = fmt_of(op.x)
        slots = self.__dict__.setdefault("r_slot", {})
        for c in n.chips:
            self._install_ones(c, (0,) if fa != "i8" else (0, 1))
            vs = self.vslot
            self.vslot += x.B
            slots[(n.res, c)] = vs
            for b in range(x.B):
                for tt in range(T):
                    (rx,) = self.read_tiles(c, b, tt, [x])
                    last = tt == T - 1
                    if fa != "i8":
                        sq = self.vxm([rx], "sqf", c, fa=fa)
                        if not last:
                            self.matvec(sq, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                            continue
                        ms = self.matvec_out(sq, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                        self.vxm([ms], "rms", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D,
                                 lanes=T * V, fa=fa, ush=UNIT_SHIFT[SQ_FMT])
                        continue
                    hi, lo = self.vxm([rx], "sqhi", c), self.vxm([rx], "sqlo", c)
                    if not last:
                        self.matvec(hi, 0, b, tt == 0, chip=c)
                        self.matvec(lo, 1, b, tt == 0, chip=c)
                        continue
                    mh = self.matvec_out(hi, 0, b, tt == 0, chip=c)
                    ml = self.matvec_out(lo, 1, b, tt == 0, chip=c)
                    self.vxm([mh, ml], "rms", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D, lanes=T * V)

    def lower_rmsnorm_head(self, n):
        """逐 head 的 RMSNorm(Qwen3 的 q_norm / k_norm)。按需只在真正用到该输出 tile 的芯片上计算,
        跳过不需要的 tile(与按 head 切结合时省去 75~85% 的群矩阵装载与跨片通信)。"""
        t, V, op = self.t, self.V, n.op
        x, out = self.acts[op.x], self.acts[n.res]
        if x.x2:
            raise LoweringError("逐 head 的 RMSNorm 暂不支持 16 位输入")
        D, T, B = _shape(op.x)[1], x.T, x.B
        hd = op.head_dim.value.data
        if D % hd:
            raise LoweringError(f"逐 head 的 RMSNorm:{D} 不是 head_dim {hd} 的整数倍")
        s_in, s_out, eps = (getattr(op, k).value.data for k in ("scale_in", "scale_out", "eps"))
        fa, fo = fmt_of(op.x), fmt_of(n.res)
        i8 = fa == "i8"
        P = t.n_planes

        def near(nt):                               # 与输出 tile nt 有共同 head 的输入 tile
            h0, h1 = nt * V // hd, (min(D, (nt + 1) * V) - 1) // hd
            return list(range(h0 * hd // V, ((h1 + 1) * hd - 1) // V + 1))

        per_chip = defaultdict(list)
        for nt in range(T):
            reps, extern = self._tile_reps(n, out, nt)
            for ri, c in enumerate(reps):
                only = ({c} | extern) if ri == 0 else {c}
                if any(self.wanted(out, b, nt, only) for b in range(B)):
                    per_chip[c].append((nt, only))
        for c, items in sorted(per_chip.items()):
            wloc = {}
            for nt, _ in items:
                wloc[nt] = self.alloc.alloc(c, "E")
                self.preload(c, *wloc[nt], self.names[op.w], (nt,), xform=f"tile:{D // hd}")
            vs = self.vslot
            self.vslot += B * len(items)
            for idx_nt, (nt, only) in enumerate(items):
                ps = [(2 * idx_nt) % P, (2 * idx_nt + 1) % P] if i8 else [idx_nt % P]
                kts = near(nt)
                bs = [b for b in range(B) if self.wanted(out, b, nt, only)]
                for ki, kt in enumerate(kts):
                    for p in ps:
                        side = t.plane_side(p)
                        rows = self.alloc.alloc_tile(c, side, V)
                        for r, loc in enumerate(rows):
                            self.preload(c, *loc, "__grp__", (r, 0), xform=f"grp:{hd}:{kt}:{nt}:{D}")
                        self.install_tile(c, p, rows)
                    for b in bs:
                        last = ki == len(kts) - 1
                        (rx,) = self.read_tiles(c, b, kt, [x])
                        parts = [self.vxm([rx], "sqhi", c), self.vxm([rx], "sqlo", c)] if i8 else [self.vxm([rx], "sqf", c, fa=fa)]
                        res = []
                        for p, v in zip(ps, parts):
                            f_ = None if i8 else SQ_FMT
                            if last:
                                res.append(self.matvec_out(v, p, b, ki == 0, chip=c, fmt=f_))
                            else:
                                self.matvec(v, p, b, ki == 0, chip=c, fmt=f_)
                        if last:
                            kw = dict(lanes=hd) if i8 else dict(fa=fa, ush=UNIT_SHIFT[SQ_FMT])
                            self.vxm(res, "rms", c, result=False, slot=vs + b * len(items) + idx_nt,
                                     scale=s_in, scale_b=eps, dim=hd, **kw)
            for b in range(B):
                for idx_nt, (nt, only) in enumerate(items):
                    if not self.wanted(out, b, nt, only):
                        continue
                    rxs = self.read_tiles(c, b, nt, [x])
                    rw = self.read(*wloc[nt], chip=c)
                    self.deliver_parts(lambda part, rxs=rxs, rw=rw, b=b, idx_nt=idx_nt: self.vxm(
                        rxs + [rw], "rmsmul", c, slot=vs + b * len(items) + idx_nt, scale=s_out,
                        fa=_f(fa), fo=_f(fo), part=part), out, b, nt, c, only)

    def lower_rmsnorm(self, n, c, only=None):
        """RMSNorm:Σx² 用 MXM 的全 1 矩阵求和(结果自动广播到所有 lane)。x² 超出 int8,拆成高低两个字节,
        分别走 plane 0 / plane 1 同拍求和,VXM 精确拼回;1/rms 存在 VXM slot 里,再逐 tile 乘 x 和 w。"""
        t, V = self.t, self.V
        x, out = self.acts[n.op.x], self.acts[n.res]
        D = _shape(n.op.x)[1]
        T = x.T1                                     # 逻辑 tile 数(16 位输入每个逻辑 tile 读 hi、lo 两个)
        wname = self.names[n.op.w]
        s_in, s_out, eps = (getattr(n.op, k).value.data for k in ("scale_in", "scale_out", "eps"))
        fa, fo = fmt_of(n.op.x), fmt_of(n.res)
        # 全 1 矩阵:FP8 / 16 位只用到 plane 0,不再白装 plane 1;int8 两 plane 分用互不重叠的 slice 并行装载
        self._install_ones(c, (0,) if fa != "i8" else (0, 1))
        # w 放在东侧,和西侧的 x 不会抢读口
        wloc = {}
        for tt in range(T):
            wloc[tt] = self.alloc.alloc(c, "E")
            self.preload(c, *wloc[tt], wname, (tt,))
        vs = self.vslot
        self.vslot += x.B
        for b in range(x.B):
            for tt in range(T):
                rxs = self.read_tiles(c, b, tt, [x])
                rx = rxs[0]
                if fa != "i8":
                    # FP8 / 16 位:x² / SQ_SCALE 编码成 E4M3,经全 1 矩阵(plane 0)求和
                    sq = self.vxm(rxs, "sqf", c, fa=fa)
                    if tt < T - 1:
                        self.matvec(sq, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                        continue
                    ms = self.matvec_out(sq, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                    self.vxm([ms], "rms", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D,
                             lanes=T * V, fa=fa, ush=UNIT_SHIFT[SQ_FMT])
                    continue
                hi, lo = self.vxm([rx], "sqhi", c), self.vxm([rx], "sqlo", c)
                if tt < T - 1:
                    self.matvec(hi, 0, b, tt == 0, chip=c)
                    self.matvec(lo, 1, b, tt == 0, chip=c)
                    continue
                mh = self.matvec_out(hi, 0, b, tt == 0, chip=c)
                ml = self.matvec_out(lo, 1, b, tt == 0, chip=c)
                self.vxm([mh, ml], "rms", c, result=False, slot=vs + b, scale=s_in, scale_b=eps, dim=D, lanes=T * V)
        for b in range(x.B):
            for tt in range(T):
                if not self.wanted(out, b, tt, only):
                    continue
                rxs = self.read_tiles(c, b, tt, [x])
                rw = self.read(*wloc[tt], chip=c)
                self.deliver_parts(lambda part, rxs=rxs, rw=rw, b=b: self.vxm(
                    rxs + [rw], "rmsmul", c, slot=vs + b, scale=s_out, fa=_f(fa), fo=_f(fo), part=part), out, b, tt, c, only)

    def lower_shuffle(self, n):
        """每个输出 tile:来源 tile 各经一次 SXM 置换(互不重叠的 lane),VXM 把它们相加(码字与 0 相加不变)。"""
        t, V, c = self.t, self.V, n.chips[0]
        ins, out = [self.acts[v] for v in n.op.ins], self.acts[n.res]
        perm = [int(x) for x in n.op.perm.get_values()]
        base = [0]
        for a in ins:
            base.append(base[-1] + a.N)
        for b in range(out.B):
            for ot in range(out.T):
                groups = {}                               # (输入号, 来源 tile) -> {输出 lane: 来源 lane}
                for j in range(ot * V, min(out.N, (ot + 1) * V)):
                    g = perm[j]
                    if g < 0:
                        continue
                    i = max(k for k in range(len(ins)) if base[k] <= g)
                    col = g - base[i]
                    groups.setdefault((i, col // V), {})[j - ot * V] = col % V
                keys = sorted(groups)
                if len(keys) > t.sxm_perms_per_cycle:
                    raise LoweringError(f"tsp.shuffle 的一个输出 tile 需要 {len(keys)} 个来源 tile,超过 SXM 每拍置换数")
                if not keys:                              # 整个 tile 都是 0
                    keys, groups = ["zero"], {"zero": {}}
                    locs = [self.zero_row(c)]
                else:
                    locs = self.distinct(c, [ins[i].loc[(c, "W", b, tt)] for i, tt in keys], ["W"] * len(keys))
                perms = []
                for k, lc in zip(keys, locs):
                    pm = [-1] * V
                    for o, s in groups[k].items():
                        pm[o] = s
                    rd = self.read(*lc, chip=c)
                    perms.append(self.perm([rd], "SXM_W", pm, chip=c))
                self.deliver(lambda perms=perms: self.vxm(perms, "sum" if len(perms) > 1 else "copy", c),
                             out, b, ot, c)

    # ---------------- Gated DeltaNet 与短卷积 ----------------
    def lower_conv(self, n):
        """因果深度卷积:输出第 b 行 = Σ_t xx[b+t·dil]·w[t],xx = [hist((K-1)·dil 行) | x]。
        K 个输入行 + K 个权重行同拍进 VXM。"""
        V, c, op = self.V, n.chips[0], n.op
        pars = [int(v) for v in op.parents.get_values()] if op.parents is not None else None
        dil = op.dilation.value.data if op.dilation is not None else 1
        x, out = self.acts[op.x], self.acts[n.res]
        K, C = _shape(op.w)
        T = cdiv(C, V)
        Hn = (K - 1) * dil                              # 历史行数
        if _shape(op.hist)[0] != Hn:
            raise LoweringError(f"conv1d 的 hist 应有 (K-1)·dilation = {Hn} 行")
        hloc, wloc = {}, {}
        for tt in range(T):
            for r in range(Hn):
                hloc[(r, tt)] = self.alloc.alloc(c, "W")
                self.preload(c, *hloc[(r, tt)], self.names[op.hist], (r, tt))
            for r in range(K):
                wloc[(r, tt)] = self.alloc.alloc(c, "E")
                self.preload(c, *wloc[(r, tt)], self.names[op.w], (r, tt))
        fs = _farr([op.scale_x.value.data, op.scale_w.value.data, op.scale_out.value.data,
                    1.0 if op.silu is not None else 0.0])
        fa, fo = _f(fmt_of(op.x)), _f(fmt_of(n.res))
        G = max(1, self.t.vxm_alus // 2)               # 一条 VXM 指令最多 G 个抽头(每个抽头 2 个 ALU)
        for b in range(out.B):
            for tt in range(out.T):
                win = conv_window(b, K, pars, dil)         # 树式时沿祖先链取窗口
                rows = [hloc[(i, tt)] if i < Hn else x.loc[(c, "W", i - Hn, tt)] for i in win]

                def reads(t0, t1, rows=rows, tt=tt):
                    locs = self.distinct(c, rows[t0:t1] + [wloc[(t, tt)] for t in range(t0, t1)],
                                         ["W"] * (t1 - t0) + ["E"] * (t1 - t0))
                    return [self.read(*l, chip=c) for l in locs]
                if K <= G:
                    ins = reads(0, K)
                    self.deliver(lambda ins=ins: self.vxm(ins, "conv", c, fa=fa, fo=fo, fs=fs, alus=2 * K), out, b, tt, c)
                    continue
                # K 大(如 V4 压缩器 r = 128):按 G 个抽头一组,经累加器 slot 接力(逐项累加顺序不变),最后一组输出
                vs = self.vslot
                self.vslot += 1
                starts = list(range(0, K, G))
                for t0 in starts[:-1]:
                    self.vxm(reads(t0, t0 + G), "cacc", c, result=False, slot=vs, first=(t0 == 0), fa=fa, fs=fs,
                             alus=2 * G)
                ins = reads(starts[-1], K)
                self.deliver(lambda ins=ins, vs=vs: self.vxm(ins, "cfin", c, slot=vs, fa=fa, fo=fo, fs=fs, alus=len(ins)),
                             out, b, tt, c)

    def lower_egate(self, n):
        """Engram 门控:每个 token 的 Σ k·h 同 FP8 RMSNorm 的 Σx² —— 逐元素乘积 / SQ_SCALE 编码成 E4M3,经 plane 0 的
        全 1 矩阵求和(结果广播到所有 lane);g = σ(sgn·√|s|) 存进 VXM slot,再逐 tile 输出 v·g。整个算子在一颗芯片上。"""
        t, V, op, c = self.t, self.V, n.op, n.chips[0]
        k, h, v, out = self.acts[op.k], self.acts[op.h], self.acts[op.v], self.acts[n.res]
        if any(a.x2 for a in (k, h, v, out)):
            raise LoweringError("tsp.engram_gate 暂不支持 16 位激活")
        fk, fh, fv, fo = fmt_of(op.k), fmt_of(op.h), fmt_of(op.v), fmt_of(n.res)
        if "i8" in (fk, fh):
            raise LoweringError("tsp.engram_gate 的 k、h 须为 FP8")
        D, T = _shape(op.k)[1], k.T
        if D * 448 * 2 ** UNIT_SHIFT[SQ_FMT] >= 2 ** 31:
            raise LoweringError(f"tsp.engram_gate:D = {D} 时 MXM 的 int32 累加可能溢出")
        sc, so = op.scale.value.data, op.scale_out.value.data
        self._install_ones(c, (0,))
        vs = self.vslot
        self.vslot += k.B
        for b in range(k.B):
            for tt in range(T):
                rk, rh = self.read_tiles(c, b, tt, [k, h])
                p = self.vxm([rk, rh], "gprod", c, fa=fk, fb=fh)
                if tt < T - 1:
                    self.matvec(p, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                    continue
                ms = self.matvec_out(p, 0, b, tt == 0, chip=c, fmt=SQ_FMT)
                self.vxm([ms], "gate", c, result=False, slot=vs + b, scale=sc, ush=UNIT_SHIFT[SQ_FMT])
            for tt in range(out.T):
                (rv,) = self.read_tiles(c, b, tt, [v])
                self.deliver(lambda rv=rv, b=b: self.vxm([rv], "gmul", c, slot=vs + b, scale=so, fa=fv, fo=_f(fo)),
                             out, b, tt, c)

    def bcast(self, c, srcs, lanes):
        """SXM 广播 / 收集:输出 lane l 取 srcs(若干源 tile 的位置,已保证互不同 slice)拼接后的第 lanes[l] 个元素。"""
        V = self.V
        ins = [self.read(*l, chip=c) for l in srcs]
        perm = list(lanes) + [-1] * (V - len(lanes))
        return self.perm(ins, "SXM_W", perm, chip=c)

    def lower_gdn(self, n):
        """Gated DeltaNet 递推(每个 token、每个输出 tile):
          1. 第 i 行:SXM 把 k_i、q_i 广播到各 head 的 dv 个 lane,VXM 一次累加 u、w、|k|²、|q|²、q·k(5 个 ALU)
          2. 门控 α、β(a、b 广播到 lane;A_log、dt_bias 是 float32 常量)
          3. δ、o(l2norm 化为每个 head 的标量,无需跨 lane 规约)
          4. 门控 RMSNorm:o² 经 MXM 块对角全 1 矩阵得到每个 head 的平方和并广播回 lane
          5. 第 i 行原地更新 S_i ← α·S_i + k̂_i·δ(32 位结果占 4 条 stream,4 个字节平面分别写回)
        VXM 中间量存在累加器 slot(每个 tile 9 个);状态行按 [dk, H·dv] 存成 4 个字节平面。"""
        t, V, c, op = self.t, self.V, n.chips[0], n.op
        q, k, v, a, b_, z = (self.acts[x] for x in (op.q, op.k, op.v, op.a, op.b, op.z))
        out = self.acts[n.res]
        H, KH, dk, dv = (getattr(op, x).value.data for x in ("heads", "kv_heads", "dk", "dv"))
        s_q, s_k, s_v, s_a, s_b, s_z, s_w, s_o, s_out, eps = [float(x) for x in op.scales.get_values()]
        if V % dv:
            raise LoweringError(f"Gated DeltaNet:dv = {dv} 必须整除 {V}(每个 head 不跨 tile)")
        grp, lanes = H // KH, H * dv
        T = cdiv(lanes, V)
        fq, fk, fv, fa, fb, fz, fo = (_f(fmt_of(x)) for x in (op.q, op.k, op.v, op.a, op.b, op.z, n.res))

        def planes(name, index, xform=None, used=None):
            used = set() if used is None else used
            locs = []
            for byte in range(4):
                s_, a_ = self.alloc.alloc(c, "E", avoid=used)
                used.add(s_)
                locs.append((s_, a_))
                self.preload(c, s_, a_, name, index, byte=byte, xform=xform)
            return locs
        sname = self.names[op.state]
        sloc = {(i, tt): planes(sname, (i, tt)) for i in range(dk) for tt in range(T)}
        # 状态结果声明成 [N·dk, H·dv] 时返回每个 token 之后的状态(投机解码按接受长度回滚)
        allst = _shape(op.state_out)[0] != dk
        if allst and _shape(op.state_out)[0] != out.B * dk:
            raise LoweringError(f"Gated DeltaNet:状态结果的行数应为 dk 或 N·dk,得到 {_shape(op.state_out)[0]}")
        pars = [int(v) for v in op.parents.get_values()] if op.parents is not None else None
        if pars is not None and not (allst or out.B == 1):
            raise LoweringError("树式 Gated DeltaNet 的状态结果必须是 [N·dk, H·dv](每个节点一份)")
        tree = pars is not None and out.B > 1

        def src(bb, i, tt):                         # 第 bb 个节点递推前的状态行:链式 = 原地;树式 = 父节点的快照
            if not tree or pars[bb] < 0:
                return sloc[(i, tt)]
            return snap[(pars[bb], i, tt)]
        snap = {}
        if allst or tree:
            for bb in range(out.B if tree else out.B - 1):     # 树式:每个节点各一份快照,输入状态不动
                for i in range(dk):
                    for tt in range(T):
                        used, snap[(bb, i, tt)] = set(), []
                        for byte in range(4):
                            s_, a_ = self.alloc.alloc(c, "E", avoid=used)
                            used.add(s_)
                            snap[(bb, i, tt)].append((s_, a_))
        const = {}
        for tt in range(T):
            used = set()
            const[("alog", tt)] = planes(self.names[op.a_log], (tt,), f"hb:{dv}", used)
            const[("dtb", tt)] = planes(self.names[op.dt_bias], (tt,), f"hb:{dv}", used)
            const[("w", tt)] = self.alloc.alloc(c, "E")
            self.preload(c, *const[("w", tt)], self.names[op.w], (tt,), xform=f"tile:{H}")
        # 块对角全 1 矩阵(dv 整除 320,所以每个 tile 的图案相同,装一次即可)
        blk = []
        for r in range(V):
            blk.append(self.alloc.alloc(c, "W"))
            self.preload(c, *blk[-1], "__blk__", (r, 0), xform=f"blk:{dv}")
        P = 0
        self.install_tile(c, P, lambda r: blk[r])
        vbase = self.vslot
        self.vslot += 9 * T * out.B                  # 每个 token 各一组 slot:下一个 token 的递推不必等这个 token 的输出端 norm
        ush = UNIT_SHIFT[SQ_FMT]

        def tiles_of(act, gl):                      # 一组全局 lane -> (需要的源 tile 列表, 每个 lane 在拼接后的下标)
            ts = sorted({g // V for g in gl if g >= 0})
            return ts, [ts.index(g // V) * V + g % V if g >= 0 else -1 for g in gl]

        for bb in range(out.B):
            for tt in range(T):
                base = vbase + 9 * (bb * T + tt)
                gl = [tt * V + l for l in range(V) if tt * V + l < lanes]
                heads = [g // dv for g in gl]
                # k、q 的源 tile 每个 token 只整理一次(保证同组读不撞 slice)
                kts = sorted({((h // grp) * dk + i) // V for h in heads for i in range(dk)})
                qts = kts
                kq = self.distinct(c, [k.loc[(c, "W", bb, x)] for x in kts] + [q.loc[(c, "W", bb, x)] for x in qts],
                                   ["W"] * (len(kts) + len(qts)))
                kl, ql = kq[:len(kts)], kq[len(kts):]

                def row_lanes(i):
                    return [kts.index(((h // grp) * dk + i) // V) * V + ((h // grp) * dk + i) % V for h in heads]

                for i in range(dk):
                    kb = self.bcast(c, kl, row_lanes(i))
                    qb = self.bcast(c, ql, row_lanes(i))
                    sp = [self.read(*l, chip=c) for l in src(bb, i, tt)]
                    self.vxm([kb, qb] + sp, "gdn_acc", c, result=False, slot=base, first=(i == 0), fa=fk, fb=fq,
                             fs=_farr([s_k, s_q]), alus=5)
                ats, alanes = tiles_of(a, heads)
                abl = self.distinct(c, [a.loc[(c, "W", bb, x)] for x in ats] + [b_.loc[(c, "W", bb, x)] for x in ats],
                                    ["W"] * (2 * len(ats)))
                ga = self.bcast(c, abl[:len(ats)], alanes)
                gb = self.bcast(c, abl[len(ats):], alanes)
                cp = [self.read(*l, chip=c) for l in const[("alog", tt)] + const[("dtb", tt)]]
                self.vxm([ga, gb] + cp, "gdn_gate", c, result=False, slot=base, fa=fa, fb=fb,
                         fs=_farr([s_a, s_b]), alus=6)
                rv = self.read(*v.loc[(c, "W", bb, tt)], chip=c)
                self.vxm([rv], "gdn_mix", c, result=False, slot=base, fa=fv, fs=_farr([s_v, float(dk)]), alus=8)
                sq = self.vxm([], "gdn_sq", c, slot=base, fs=_farr([s_o]), alus=2)
                ms = self.matvec_out(sq, P, tt, True, chip=c, fmt=SQ_FMT)
                rz = self.read(*z.loc[(c, "W", bb, tt)], chip=c)
                rw = self.read(*const[("w", tt)], chip=c)
                self.deliver(lambda ms=ms, rz=rz, rw=rw, base=base: self.vxm(
                    [ms, rz, rw], "gdn_norm", c, slot=base, fa=fz, fo=fo, ush=ush,
                    fs=_farr([s_o, eps, float(dv), s_z, s_w, s_out]), alus=8), out, bb, tt, c)
                for i in range(dk):
                    kb = self.bcast(c, kl, row_lanes(i))
                    sp = [self.read(*l, chip=c) for l in src(bb, i, tt)]
                    upd = self.vxm([kb] + sp, "gdn_upd", c, f32_out=True, slot=base, fa=fk,
                                   fs=_farr([s_k]), alus=3)
                    if tree:                           # 树式:只写本节点的快照
                        for byte, (s_, a_) in enumerate(snap[(bb, i, tt)]):
                            self.write(upd, s_, a_, chip=c, byte=byte)
                        continue
                    for byte, (s_, a_) in enumerate(sloc[(i, tt)]):
                        self.write(upd, s_, a_, chip=c, byte=byte)
                    if allst and bb < out.B - 1:       # 中间状态:这一行再写一份到第 bb 个 token 的快照
                        for byte, (s_, a_) in enumerate(snap[(bb, i, tt)]):
                            self.write(upd, s_, a_, chip=c, byte=byte)
        if allst:                                      # [N·dk, H·dv]:第 bb 个 token 之后的状态;最后一个就是原地更新的那份
            locs_of = lambda bb, i, tt: snap[(bb, i, tt)] if tree or bb < out.B - 1 else sloc[(i, tt)]     # noqa: E731
            self.extra_out[op.state_out] = [(c, s_, a_, (bb * dk + i, tt), byte, (out.B * dk, lanes))
                                            for bb in range(out.B) for i in range(dk) for tt in range(T)
                                            for byte, (s_, a_) in enumerate(locs_of(bb, i, tt))]
        else:
            self.extra_out[op.state_out] = [(c, s_, a_, (i, tt), byte, (dk, lanes))
                                            for (i, tt), locs in sloc.items() for byte, (s_, a_) in enumerate(locs)]

    # ---------------- 稀疏注意力(DeepSeek V3.2 DSA / V4 CSA)----------------
    def lower_topk(self, n):
        """indexer:转置的 key cache(每个维度一行,lane = 位置)装进 MXM,每个 indexer head 一次矩阵向量乘
        得到全部位置的分数;VXM 累加 w_h·ReLU(·);再转成保序整数键,由 route 取 top-k 写进索引寄存器。
        位置数超过一个向量(S > 320)时按 320 个位置一个 tile:各 tile 轮流装进西侧的两个 plane(装下一个 tile
        与算这一个重叠),route 做流式 top-k —— 第一个 tile 直接取 top-k,之后每个 tile 与寄存器里已有的
        k 个(位置, 键)合并再取 top-k;(键降序, 位置升序)是全序,逐 tile 合并与一次全局取 top-k 逐位一致。"""
        t, V, op = self.t, self.V, n.op
        chips = getattr(n, "topk_chips", None) or [n.chips[0]]
        qi = self.acts[op.qi]
        H, di, k = op.heads.value.data, op.dim.value.data, op.k.value.data
        S = _shape(op.kit)[1]
        if di > V:
            raise LoweringError(f"indexer:维数 {di} 不能超过 {V}")
        if k > min(S, V):
            raise LoweringError(f"indexer:top-{k} 超过位置数 {S} 或向量长度 {V}")
        Bq = qi.B
        if k * Bq > t.n_idx_regs:
            raise LoweringError(f"{Bq} 个 token × top-{k} 超过索引寄存器个数 {t.n_idx_regs}")
        fq, fk = fmt_of(op.qi), fmt_of(op.kit)
        hw = [float(x) for x in op.head_w.get_values()]
        ush = UNIT_SHIFT[fq] + UNIT_SHIFT[fk]
        reg0 = self.reg_rr % t.n_idx_regs
        self.reg_rr += k * Bq
        ST = cdiv(S, V)
        for c in chips:
            qh = {}
            for bq in range(Bq):                      # q 的各 head 只广播一次,所有位置 tile 共用
                for h in range(H):
                    gl = [h * di + r for r in range(di)]
                    ts = sorted({g // V for g in gl})
                    locs = self.distinct(c, [qi.loc[(c, "W", bq, x)] for x in ts], ["W"] * len(ts))
                    qh[(bq, h)] = (locs, [ts.index(g // V) * V + g % V for g in gl])
            for st in range(ST):
                P = st % t.mxm_planes_per_side        # 西侧 plane 轮流用
                rows = self.alloc.alloc_tile(c, "W", di)
                for r, loc in enumerate(rows):
                    self.preload(c, *loc, self.names[op.kit], (r, st))
                self.install_tile(c, P, rows, fmt=_f(fk), n_rows=di)    # q_h 只占前 di 个 lane,其余为 0
                vloc = self.alloc.alloc(c, "W")
                self.preload(c, *vloc, self.names[op.valid], (0, st))
                for bq in range(Bq):                  # 每个 token 各选各的 top-k,写进各自的一段索引寄存器
                    vs = self.vslot
                    self.vslot += 1
                    for h in range(H):
                        q = self.bcast(c, *qh[(bq, h)])
                        mv = self.matvec_out(q, P, 0, True, chip=c, fmt=_f(fq))
                        self.vxm([mv], "iacc", c, result=False, slot=vs, first=(h == 0), ush=ush or None,
                                 fs=_farr([op.scale.value.data, hw[h]]), alus=3)
                    self.route_op(self.read(*vloc, chip=c), k, min(V, S - st * V), 0.0,
                                  (reg0 + bq * k) % t.n_idx_regs, chip=c, slot=vs, off=st * V, merge=st > 0)
        self.idx_regs[op.res] = (reg0, k)

    def lower_sattn(self, n):
        lower_attention(self, n)

    def zero_row(self, c):
        if not hasattr(self, "_zero"):
            self._zero = {}
        if c not in self._zero:
            self._zero[c] = self.alloc.alloc(c, "W")
            self.preload(c, *self._zero[c], "__zero__", (0, 0), xform="zero")
        return self._zero[c]

    def lower_lut(self, n):
        x, out = self.acts[n.op.inp], self.acts[n.res]
        for b in range(out.B):
            for tt in range(out.T):
                c = out.prod(tt)
                (rx,) = self.read_operands(c, b, tt, [x])
                self.deliver(lambda rx=rx, c=c: self.vxm([rx], "lut", c, table=n.op.table), out, b, tt, c)

    def lower_moe(self, n):
        """MoE FFN:gate + route 选 k 个专家,k 个专家槽的权重地址由索引寄存器决定(时序与选中哪个专家无关)。
        shards = S > 1(专家张量并行):F 按 320 列一块连续均分到 stage 的前 S 颗芯片。每颗芯片各自算 gate 和路由
        (结果相同),对自己那段 F 跑完 k 个专家槽,得到 float32 部分和;部分和拆成 4 个字节平面送到第一颗芯片,
        按芯片顺序相加后重量化。权重容量与装权重带宽都按 S 摊开,单 token 延迟随之下降。"""
        t, V = self.t, self.V
        op = n.op
        x, out = self.acts[op.x], self.acts[n.res]
        D, E = _shape(op.wg)
        F = _shape(op.w1)[2]
        k = op.k.value.data
        if E > V:
            raise LoweringError(f"专家数 {E} 超过向量长度 {V}")
        if k > t.n_idx_regs:
            raise LoweringError("top-k 超过索引寄存器个数")
        KT, FT, DT = cdiv(D, V), cdiv(F, V), cdiv(D, V)
        S = moe_shards(op)
        if S > FT:
            raise LoweringError(f"MoE 专家张量并行:F 只有 {FT} 个 320 列的块,分不成 {S} 段")
        chips = n.chips[:S]
        if len(chips) < S:
            raise LoweringError(f"MoE 专家张量并行需要 {S} 颗芯片,stage 里只有 {len(n.chips)} 颗")
        P = t.n_planes
        wg, w1, w2 = (self.names[v] for v in (op.wg, op.w1, op.w2))
        fn1 = "requant_relu" if op.relu is not None else "requant"
        s1, s2, sg = op.scale1.value.data, op.scale2.value.data, op.scale_gate.value.data
        c0, B = chips[0], x.B
        vbase = self.vslot
        self.vslot += S * B * DT
        slot = lambda i, b, dt: vbase + (i * B + b) * DT + dt       # noqa: E731

        def expert_rows(c, name, kts, nts):
            loc = {}
            for nt in nts:
                side = t.plane_side(nt % P)
                for kt in kts:
                    for r in range(V):
                        s, base = self.alloc.alloc(c, side, n=E)     # E 个专家的同一行放在同一个 slice
                        loc[(kt, r, nt)] = (s, base)
                        for e in range(E):
                            self.preload(c, s, base + e, name, (e, kt * V + r, nt))
            return loc

        # 部分和(float32,4 个字节平面)从第 i 颗芯片送到第一颗芯片
        parts = {}
        for i in range(1, S):
            pa = Act(f"{out.name}_mp{i}", 4 * B, D)
            pa.prod = (lambda ci: lambda tt: ci)(chips[i])
            for r in range(4 * B):
                for dt in range(DT):
                    pa.needs[(r, dt)] = {(c0, "W")}
                    pa.loc[(c0, "W", r, dt)] = self.alloc.alloc(c0, "W")
            parts[i] = pa

        for i, (flo, fhi) in enumerate(shard_ranges(FT, S)):
            c, fts = chips[i], range(flo, fhi)
            gloc = {}
            for kt in range(KT):
                for r in range(V):
                    gloc[(kt, r)] = self.alloc.alloc(c, t.plane_side(0))
                    self.preload(c, *gloc[(kt, r)], wg, (kt * V + r, 0))
            w1loc = expert_rows(c, w1, range(KT), fts)
            w2loc = expert_rows(c, w2, fts, range(DT))
            hs = []
            for j in range(k):                    # 每个专家槽一块中间缓冲 h_j(只有本段的 F)
                h = Act(f"{out.name}_h{j}_{i}", B, F)
                for b in range(B):
                    for ft in fts:
                        h.needs[(b, ft)] = {(c, t.plane_side(dt % P)) for dt in range(DT)}
                        for (_, side) in sorted(h.needs[(b, ft)]):
                            h.loc[(c, side, b, ft)] = self.alloc.alloc(c, side)
                hs.append(h)
            for b in range(B):
                reg0 = (b * k) % t.n_idx_regs
                # ---- gate + 路由(每颗芯片各算一遍,结果相同)----
                for kt in range(KT):
                    self.install_tile(c, 0, lambda r: gloc[(kt, r)])
                    xr = self.read(*x.loc[(c, t.plane_side(0), b, kt)], chip=c)
                    if kt < KT - 1:
                        self.matvec(xr, 0, b, kt == 0, chip=c)
                    else:
                        mv = self.matvec_out(xr, 0, b, kt == 0, chip=c)
                        self.route_op(mv, k, E, sg, reg0, chip=c)
                # ---- k 个专家槽 ----
                for j in range(k):
                    reg = (reg0 + j) % t.n_idx_regs
                    work = defaultdict(list)
                    for ft in fts:
                        for kt in range(KT):
                            work[ft % P].append((ft, kt))
                    for p, (ft, kt) in self.interleave(work):
                        self.install_tile(c, p, lambda r: w1loc[(kt, r, ft)], reg=reg)
                        xr = self.read(*x.loc[(c, t.plane_side(p), b, kt)], chip=c)
                        if kt < KT - 1:
                            self.matvec(xr, p, b, kt == 0, chip=c)
                            continue
                        mv = self.matvec_out(xr, p, b, kt == 0, chip=c)
                        self.deliver(lambda mv=mv, c=c: self.vxm([mv], fn1, c, scale=s1), hs[j], b, ft, c)
                    work = defaultdict(list)
                    for dt in range(DT):
                        for ft in fts:
                            work[dt % P].append((dt, ft))
                    for p, (dt, ft) in self.interleave(work):
                        self.install_tile(c, p, lambda r: w2loc[(ft, r, dt)], reg=reg)
                        hr = self.read(*hs[j].loc[(c, t.plane_side(p), b, ft)], chip=c)
                        if ft < fhi - 1:
                            self.matvec(hr, p, b, ft == flo, chip=c)
                            continue
                        mv = self.matvec_out(hr, p, b, ft == flo, chip=c)
                        self.vxm([mv], "gacc", c, result=False, slot=slot(i, b, dt), reg=reg, first=(j == 0))
                if i > 0:                         # 部分和送去第一颗芯片
                    for dt in range(DT):
                        for byte in range(4):
                            self.deliver(lambda dt=dt, byte=byte, c=c, b=b: self.vxm(
                                [], "accp", c, slot=slot(i, b, dt), dim=byte), parts[i], 4 * b + byte, dt, c)
        # ---- 合并输出(第一颗芯片):按芯片顺序加上各段部分和,再重量化 ----
        for b in range(B):
            for dt in range(DT):
                for i in range(1, S):
                    locs = self.distinct(c0, [parts[i].loc[(c0, "W", 4 * b + byte, dt)] for byte in range(4)], ["W"] * 4)
                    planes = [self.read(*l, chip=c0) for l in locs]
                    self.vxm(planes, "accadd", c0, result=False, slot=slot(0, b, dt), alus=2)
                self.deliver(lambda dt=dt, b=b: self.vxm([], "gout", c0, slot=slot(0, b, dt), scale=s2),
                             out, b, dt, c0)
