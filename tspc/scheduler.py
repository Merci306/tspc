"""Pass 2: tsp-schedule —— 时空调度。给每条指令定发射周期,给每个 stream 值分配 stream 编号。

核心模型
--------
stream 是每拍移动一格的传送带。值在第 t 拍写在位置 p、方向 d,第 t' 拍就在 p + d·(t'-t)。
所以 k = p - d·t 沿轨迹不变 —— 一个值就是一条“时空对角线”。
一个值占用的资源 = (芯片, d, stream 号, k, 位置区间[生产者+1 .. 最远消费者])。
同一 (芯片, d, s, k) 上位置区间重叠的两个值互相覆盖 => 冲突。

刚性组(rigid group)
--------------------
SSA 相连的指令之间没有缓冲:生产者 P 在 t 发射、延迟 L,位于 q 的消费者必须恰好在
    t + L + |q - p|                (同一芯片内,经 stream)
    t + 串行化拍数 + 链路延迟        (send -> recv,跨芯片)
那一拍执行。所以一个 SSA 连通分量(可以跨多颗芯片)的相对时间是钉死的,只剩起始周期一个自由度。
解耦点只有:SRAM、MXM 权重/累加器、VXM 累加器、索引寄存器 —— 它们给出组与组之间的先后约束。

算法:带资源预约表的贪心表调度。按程序顺序逐组处理:
  1. 由延迟、距离、链路时间算出组内相对时间(不一致 => 需要经 SRAM 中转,报错)
  2. 由状态依赖(上面那些解耦点)算出起始周期的下界
  3. 从下界开始逐拍尝试,直到所有发射端口、链路、stream 对角线都空闲,然后提交
"""
from collections import defaultdict
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, i64
from xdsl.passes import ModulePass

from .dialect import (
    ActivateOp, Install4Op, InstallOp, LinkType, MatvecOp, MatvecOutOp, OutputOp, PermOp, PreloadOp, ProgramOp,
    ReadIndOp, ReadOp, RecvOp, RouteOp, SendOp, TEmitOp, TLoadOp, VxmOp, WriteOp, _i, _ints,
)

_VACC_FNS = ("gacc", "gout", "smax", "ssum", "sprob", "rms", "rmsmul",
             "gdn_acc", "gdn_gate", "gdn_mix", "gdn_sq", "gdn_norm", "gdn_upd", "iacc", "ikey", "sexp", "lsum", "anorm", "lsep", "spm", "spw", "cacc", "cfin", "lnsx", "lnst", "lnmul", "accp", "accadd", "padd", "prq", "prq_relu", "fstore", "kstore", "kplane", "kadd", "kout", "kout_relu", "requant_r", "requant_r_relu", "rqadd", "koadd", "pqadd", "gate", "gmul")     # 使用 VXM 累加器 slot 的函数
# 只读 slot、不改它的函数(彼此之间不必按程序顺序)
_VACC_READERS = frozenset({"gdn_sq", "gdn_norm", "gdn_upd", "requant_r", "requant_r_relu", "rqadd", "gmul"})
from .target import Target


class ScheduleError(Exception):
    pass


def chip_of(op) -> int:
    c = op.properties.get("chip")
    return c.value.data if c is not None else 0


def unit_of(op) -> str:
    if isinstance(op, (ReadOp, ReadIndOp, WriteOp)):
        return op.slice.data
    if isinstance(op, (InstallOp, Install4Op, ActivateOp, MatvecOp, MatvecOutOp)):
        return f"MXM{op.plane.value.data}"
    if isinstance(op, (VxmOp, RouteOp)):
        return "VXM"
    if isinstance(op, (SendOp, RecvOp)):
        return f"L{op.link.value.data}"
    if isinstance(op, (TLoadOp, TEmitOp, PermOp)):
        return op.unit.data
    raise ScheduleError(f"未知指令 {op.name}")


_PORT = {ReadOp: "rd", ReadIndOp: "rd", WriteOp: "wr", InstallOp: "install", Install4Op: "install", ActivateOp: "activate",
         MatvecOp: "mv", MatvecOutOp: "mv", VxmOp: "alu", RouteOp: "alu", SendOp: "tx", RecvOp: "rx",
         TLoadOp: "tload", TEmitOp: "temit", PermOp: "perm"}


def port_of(op) -> str:
    return _PORT[type(op)]


def port_duration(op, t: Target) -> int:
    """指令占用发射端口的拍数:链路收发要占满一个向量的串行化时间,其余 1 拍。"""
    return t.c2c_ser if isinstance(op, (SendOp, RecvOp)) else 1


def port_count(op) -> int:
    """每拍占用端口的份数:融合 VXM 运算占多个 ALU,其余 1。"""
    if isinstance(op, VxmOp) and op.alus is not None:
        return op.alus.value.data
    return 1


def out_latency(op, t: Target) -> int:
    return {ReadOp: t.lat_mem_read, ReadIndOp: t.lat_mem_read, MatvecOutOp: t.lat_mxm,
            VxmOp: t.lat_vxm, RecvOp: t.lat_recv, TEmitOp: t.lat_sxm, PermOp: t.lat_sxm}.get(type(op), 0)


def value_width(v) -> int:
    """一个值占几条 stream:vector<320 x iN> 占 N/8 条;链路上的值不占 stream。"""
    if isinstance(v.type, LinkType):
        return 0
    return max(1, v.type.element_type.bitwidth // 8)


@dataclass
class ScheduleStats:
    makespan: int
    n_instr: int
    n_groups: int
    busy: dict          # (chip, unit, port) -> 占用拍数

    def summary(self, t: Target) -> str:
        mv = sum(v for (c, u, p), v in self.busy.items() if p == "mv")
        inst = sum(v for (c, u, p), v in self.busy.items() if p == "install")
        tx = sum(v for (c, u, p), v in self.busy.items() if p == "tx") // max(1, t.c2c_ser)
        return (f"总周期 {self.makespan} 拍 = {t.cycles_to_us(self.makespan):.3f} us | "
                f"指令 {self.n_instr} 条 / 刚性组 {self.n_groups} 个 | "
                f"matvec {mv} 次, 装权重 {inst} 行, 芯片间传输 {tx} 个向量")


class _Scheduler:
    def __init__(self, t: Target):
        self.t = t
        self.cap = t.port_capacity()
        self.slots = {}                        # (chip, unit, port, cycle) -> 已占用数
        self.full = {}                         # 已占满的 (chip, unit, port, cycle) -> 下一个候选周期(并查集式跳转)
        self.streams = defaultdict(list)       # (chip, d, s, k) -> [(lo, hi)]
        self.plane = defaultdict(lambda: {"activate": -1, "install": -1, "mv": -1})
        self.acts = defaultdict(list)                # (chip, plane) -> 各次 activate 的周期(影子缓冲多于 1 个时用)
        self.mem = defaultdict(lambda: [-1, -1])     # (chip, slice, addr) -> [last_write, last_read]
        self.regs = defaultdict(lambda: {"route": -1, "use": -1})   # (chip, reg)
        self.vacc = defaultdict(lambda: -1)          # (chip, slot) -> 最后一次访问
        self.vacc_w = defaultdict(lambda: -1)        # (chip, slot) -> 最后一次写(只读的指令只需排在它之后)
        self.macc = defaultdict(lambda: -1)          # (chip, plane, slot) -> 最后一次 matvec(累加必须按程序顺序)
        self.tr = defaultdict(lambda: {"load": -1, "first": -1, "emit": -1})   # (chip, SXM) 转置缓冲
        self.busy = defaultdict(int)
        self.makespan = 0

    # ---------- 组内相对时间 ----------
    def delta(self, prod, cons, pos):
        if isinstance(cons, RecvOp):
            return self.t.c2c_ser + self.t.c2c_latency
        if pos[cons] == pos[prod]:
            raise ScheduleError(f"{prod.name} 与消费者 {cons.name} 在同一位置,stream 无法传递")
        return out_latency(prod, self.t) + abs(pos[cons] - pos[prod])

    def relative_times(self, group):
        pos = {op: self.t.unit_pos(unit_of(op)) for op in group}
        rel = {group[0]: 0}
        changed = True
        while changed:
            changed = False
            for op in group:
                for res in op.results:
                    for use in res.uses:
                        c = use.operation
                        dlt = self.delta(op, c, pos)
                        if op in rel and c not in rel:
                            rel[c] = rel[op] + dlt; changed = True
                        elif c in rel and op not in rel:
                            rel[op] = rel[c] - dlt; changed = True
                        elif op in rel and c in rel and rel[c] - rel[op] != dlt:
                            raise ScheduleError(
                                f"{c.name} 的多个操作数无法同时到达(差 {rel[c] - rel[op] - dlt} 拍),"
                                "需要经 SRAM 中转 —— 尚未实现")
        base = min(rel.values())
        return {op: r - base for op, r in rel.items()}, pos

    # ---------- 状态依赖给出的下界 ----------
    def lower_bound(self, op) -> int:
        ch = chip_of(op)
        if isinstance(op, (InstallOp, Install4Op)):
            if op.tile is not None:            # 多个影子缓冲:第 j 个 tile 等第 j - shadow_depth 个 tile 激活(腾出缓冲)
                j, acts = op.tile.value.data - self.t.shadow_depth, self.acts[(ch, op.plane.value.data)]
                return acts[j] + 1 if j >= 0 else 0
            return self.plane[(ch, op.plane.value.data)]["activate"] + 1
        if isinstance(op, ActivateOp):
            s = self.plane[(ch, op.plane.value.data)]
            return max(s["install"], s["mv"]) + 1
        if isinstance(op, (MatvecOp, MatvecOutOp)):
            p, s = op.plane.value.data, op.slot.value.data
            # 同一个累加器 slot 的 matvec 必须按程序顺序:否则“累加”可能跑到“清零(first)”前面
            return max(self.plane[(ch, p)]["activate"], self.macc[(ch, p, s)]) + 1
        if isinstance(op, ReadOp):
            return self.mem[(ch, op.slice.data, op.addr.value.data)][0] + 1
        if isinstance(op, ReadIndOp):      # 间接读只访问只读的权重区,只需等索引寄存器就绪
            return self.regs[(ch, op.reg.value.data)]["route"] + 1
        if isinstance(op, WriteOp):
            w, r = self.mem[(ch, op.slice.data, op.addr.value.data)]
            return max(w, r) + 1
        if isinstance(op, RouteOp):
            regs = self.route_regs(op)
            lb = max(max(self.regs[(ch, r)]["route"], self.regs[(ch, r)]["use"]) for r in regs) + 1
            if op.slot is not None:
                lb = max(lb, self.vacc[(ch, op.slot.value.data)] + 1)
            return lb
        if isinstance(op, VxmOp) and op.fn.data == "gacc":
            return max(self.vacc[(ch, op.slot.value.data)], self.regs[(ch, op.reg.value.data)]["route"]) + 1
        if isinstance(op, VxmOp) and op.fn.data in _VACC_FNS:
            if op.slot is None:
                return 0
            key = (ch, op.slot.value.data)
            # 只读 slot 的指令之间不必排队,只要在上一次写之后;写要在之前所有读写之后
            return (self.vacc_w[key] if op.fn.data in _VACC_READERS else self.vacc[key]) + 1
        if isinstance(op, TLoadOp):
            s = self.tr[(ch, op.unit.data)]
            # 块的第一行:等上一块全部读出;其余行:等本块第一行(它负责清零)
            return (max(s["load"], s["emit"]) if op.first is not None else s["first"]) + 1
        if isinstance(op, TEmitOp):
            return self.tr[(ch, op.unit.data)]["load"] + 1
        return 0

    def route_regs(self, op):
        r0, k = op.reg0.value.data, op.k.value.data
        return [(r0 + j) % self.t.n_idx_regs for j in range(k)]

    def commit_state(self, op, c):
        ch = chip_of(op)
        if isinstance(op, (InstallOp, Install4Op)):
            s = self.plane[(ch, op.plane.value.data)]; s["install"] = max(s["install"], c)
        elif isinstance(op, ActivateOp):
            self.plane[(ch, op.plane.value.data)]["activate"] = c
            self.acts[(ch, op.plane.value.data)].append(c)
        elif isinstance(op, (MatvecOp, MatvecOutOp)):
            s = self.plane[(ch, op.plane.value.data)]; s["mv"] = max(s["mv"], c)
            k = (ch, op.plane.value.data, op.slot.value.data)
            self.macc[k] = max(self.macc[k], c)
        elif isinstance(op, ReadOp):
            m = self.mem[(ch, op.slice.data, op.addr.value.data)]; m[1] = max(m[1], c)
        elif isinstance(op, ReadIndOp):
            r = self.regs[(ch, op.reg.value.data)]; r["use"] = max(r["use"], c)
        elif isinstance(op, WriteOp):
            m = self.mem[(ch, op.slice.data, op.addr.value.data)]; m[0] = max(m[0], c)
        elif isinstance(op, RouteOp):
            for r in self.route_regs(op):
                self.regs[(ch, r)]["route"] = c
            if op.slot is not None:
                key = (ch, op.slot.value.data)
                self.vacc[key] = max(self.vacc[key], c)
        elif isinstance(op, VxmOp) and op.fn.data in _VACC_FNS and op.slot is not None:
            key = (ch, op.slot.value.data)
            self.vacc[key] = max(self.vacc[key], c)
            if op.fn.data not in _VACC_READERS:
                self.vacc_w[key] = max(self.vacc_w[key], c)
            if op.fn.data == "gacc":
                r = self.regs[(ch, op.reg.value.data)]; r["use"] = max(r["use"], c)
        elif isinstance(op, TLoadOp):
            s = self.tr[(ch, op.unit.data)]
            s["load"] = max(s["load"], c)
            if op.first is not None:
                s["first"] = c
        elif isinstance(op, TEmitOp):
            s = self.tr[(ch, op.unit.data)]; s["emit"] = max(s["emit"], c)

    # ---------- 值在 stream 上的轨迹 ----------
    def value_tracks(self, group, rel, pos):
        tracks = []
        for op in group:
            for res in op.results:
                users = [u.operation for u in res.uses]
                if not users:
                    raise ScheduleError(f"{op.name} 的结果没有消费者")
                w = value_width(res)
                if w == 0:
                    continue
                p = pos[op]
                dirs = {1 if pos[u] > p else -1 for u in users}
                if len(dirs) != 1:
                    raise ScheduleError(f"{op.name} 的消费者分在两侧,需拆成两个值")
                d = dirs.pop()
                far = max(pos[u] for u in users) if d > 0 else min(pos[u] for u in users)
                lo, hi = (p + 1, far) if d > 0 else (far, p - 1)
                tracks.append((res, chip_of(op), d, p, rel[op] + out_latency(op, self.t), lo, hi, w))
        return tracks

    def _free_streams(self, ch, d, k, lo, hi, width, taken):
        free = []
        for s in range(self.t.streams_per_dir):
            key = (ch, d, s, k)
            if key in taken:
                continue
            if all(hi < a or lo > b for a, b in self.streams.get(key, ())):
                free.append(s)
                if len(free) == width:
                    return free
        return None

    def _skip_full(self, key3, c):
        """从第 c 拍起,跳过该端口已占满的周期(带路径压缩)。"""
        path = []
        while True:
            j = self.full.get(key3 + (c,))
            if j is None:
                break
            path.append(key3 + (c,))
            c = j
        for k in path:
            self.full[k] = c
        return c

    def _next_free(self, key3, c, n):
        """>= c 的第一个还能再放 n 条指令的周期。"""
        cap = self.cap[key3[2]]
        c = self._skip_full(key3, c)
        while self.slots.get(key3 + (c,), 0) + n > cap:
            c = self._skip_full(key3, c + 1)
        return c

    def try_place(self, need_rel, tracks, t0):
        """在 t0 尝试放置。端口冲突时返回 ("bump", 下一个值得尝试的起点);stream 冲突返回 ("bump", t0+1)。"""
        bump = t0
        for (key3, rc), n in need_rel.items():
            c = self._next_free(key3, t0 + rc, n)
            if c != t0 + rc:
                bump = max(bump, c - rc)
        if bump != t0:
            return "bump", bump
        assign, taken = {}, set()
        for (res, ch, d, p, enter, lo, hi, w) in tracks:
            k = p - d * (t0 + enter)
            ss = self._free_streams(ch, d, k, lo, hi, w, taken)
            if ss is None:
                return "bump", t0 + 1
            taken.update((ch, d, s, k) for s in ss)
            assign[res] = (ch, d, k, lo, hi, ss)
        return "ok", assign

    def schedule_group(self, group):
        t_ = self.t
        rel, pos = self.relative_times(group)
        tracks = self.value_tracks(group, rel, pos)
        need_rel = defaultdict(int)               # ((chip, unit, port), 相对周期) -> 条数
        for op in group:
            key3 = (chip_of(op), unit_of(op), port_of(op))
            for dc in range(port_duration(op, t_)):
                need_rel[(key3, rel[op] + dc)] += port_count(op)
        for (key3, rc), n_ in need_rel.items():
            if n_ > self.cap[key3[2]]:          # 同一组在同一拍要的端口份数超过容量:任何起始周期都放不下
                raise ScheduleError(f"芯片 {key3[0]} 的 {key3[1]} 在同一拍需要 {n_} 个 {key3[2]} 口,超过容量 {self.cap[key3[2]]}")
        t0 = max([0] + [self.lower_bound(op) - rel[op] for op in group])
        t, limit = t0, t0 + 200000
        while True:
            kind, val = self.try_place(need_rel, tracks, t)
            if kind == "ok":
                break
            t = val
            if t > limit:
                raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {group[0].name})")
        assign = val
        for (key3, rc), n in need_rel.items():
            key = key3 + (t + rc,)
            v = self.slots.get(key, 0) + n
            self.slots[key] = v
            if v >= self.cap[key3[2]]:
                self.full[key] = t + rc + 1
            self.busy[key3] += n
        for res, (ch, d, k, lo, hi, ss) in assign.items():
            for s in ss:
                self.streams[(ch, d, s, k)].append((lo, hi))
            res.owner.attributes["dir"] = _i(d)
            res.owner.attributes["streams"] = _ints(tuple(ss))
        for op in group:
            c = t + rel[op]
            op.attributes["cycle"] = _i(c)
            self.commit_state(op, c)
            has_out = any(value_width(r) > 0 for r in op.results)
            end = c + out_latency(op, t_) + 1 if has_out else c + port_duration(op, t_)
            self.makespan = max(self.makespan, end)


def rigid_groups(ops):
    """SSA 连通分量(可跨芯片),按首条指令的程序顺序排列。"""
    parent = {op: op for op in ops}

    def find(x):
        while parent[x] is not x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for op in ops:
        for res in op.results:
            for use in res.uses:
                a, b = find(op), find(use.operation)
                if a is not b:
                    parent[b] = a
    groups = defaultdict(list)
    for op in ops:
        groups[find(op)].append(op)
    return list(groups.values())


def schedule_program(prog: ProgramOp, t: Target) -> ScheduleStats:
    ops = [o for o in prog.body.block.ops if not isinstance(o, (PreloadOp, OutputOp))]
    groups = rigid_groups(ops)
    s = _Scheduler(t)
    for g in groups:
        s.schedule_group(g)
    prog.attributes["makespan"] = IntegerAttr(s.makespan, i64)
    return ScheduleStats(s.makespan, len(ops), len(groups), dict(s.busy))


@dataclass(frozen=True)
class ScheduleISA(ModulePass):
    name = "tsp-schedule"
    target: Target = Target()

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        for prog in op.ops:
            if isinstance(prog, ProgramOp):
                schedule_program(prog, self.target)
