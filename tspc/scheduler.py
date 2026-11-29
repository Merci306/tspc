"""Pass 2: tsp-schedule —— 时空调度。给每条指令定发射周期,给每个 stream 值分配 stream 编号。

核心模型
--------
stream 是每拍移动一格的传送带。值在第 t 拍写在位置 p、方向 d,第 t' 拍就在 p + d·(t'-t)。
所以 k = p - d·t 沿轨迹不变 —— 一个值就是一条“时空对角线”。
一个值占用的资源 = (d, stream 号, k, 位置区间[生产者+1 .. 最远消费者])。
同一 (d, s, k) 上位置区间重叠的两个值互相覆盖 => 冲突。

刚性组(rigid group)
--------------------
通过 SSA 相连的指令之间没有缓冲:生产者 P 在 t 发射、延迟 L,位于 q 的消费者必须恰好在
    t + L + |q - p|
那一拍取数,早一拍晚一拍都拿不到。因此一个 SSA 连通分量里的所有指令,相对时间是钉死的,
整组只有一个自由度:组的起始周期。唯一的“解耦点”是 SRAM(写进去以后什么时候读都行)和
MXM 内部状态(权重装好以后什么时候用都行)。

算法
----
按程序顺序逐组处理:
  1. 由延迟和距离算出组内相对时间(不一致 => 需要插入 SRAM 中转,目前报错)
  2. 由非 SSA 依赖(MXM 双缓冲状态、SRAM 读写顺序)算出起始周期的下界
  3. 从下界开始逐拍尝试,直到所有指令的发射槽和所有值的 stream 对角线都空闲 —— 然后提交
这是带资源预约表的贪心表调度(list scheduling)。
"""
from collections import defaultdict
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, i64
from xdsl.passes import ModulePass

from .dialect import (
    ActivateOp, InstallOp, MatvecOp, MatvecOutOp, OutputOp, PreloadOp, ProgramOp,
    ReadOp, VxmOp, WriteOp,
)
from .target import Target


class ScheduleError(Exception):
    pass


def unit_of(op) -> str:
    if isinstance(op, (ReadOp, WriteOp)):
        return op.slice.data
    if isinstance(op, (InstallOp, ActivateOp, MatvecOp, MatvecOutOp)):
        return f"MXM{op.plane.value.data}"
    if isinstance(op, VxmOp):
        return "VXM"
    raise ScheduleError(f"未知指令 {op.name}")


def port_of(op) -> str:
    """同一单元内的发射端口(容量各自独立)。"""
    return {ReadOp: "rd", WriteOp: "wr", InstallOp: "install", ActivateOp: "activate",
            MatvecOp: "mv", MatvecOutOp: "mv", VxmOp: "alu"}[type(op)]


def out_latency(op, t: Target) -> int:
    return {ReadOp: t.lat_mem_read, MatvecOutOp: t.lat_mxm, VxmOp: t.lat_vxm}.get(type(op), 0)


def value_width(v) -> int:
    """一个 vector<320 x iN> 占几条 stream(每条 320 字节)。"""
    return max(1, v.type.element_type.width.data // 8)


@dataclass
class ScheduleStats:
    makespan: int
    n_instr: int
    n_groups: int
    busy: dict          # (unit, port) -> 发射次数

    def summary(self, t: Target) -> str:
        mx = sum(v for (u, p), v in self.busy.items() if p == "mv")
        inst = sum(v for (u, p), v in self.busy.items() if p == "install")
        return (f"总周期 {self.makespan} 拍 = {t.cycles_to_us(self.makespan):.3f} us | "
                f"指令 {self.n_instr} 条 / 刚性组 {self.n_groups} 个 | "
                f"MXM matvec {mx} 次, 装权重 {inst} 行")


class _Scheduler:
    def __init__(self, t: Target):
        self.t = t
        self.cap = t.port_capacity()
        self.slots = defaultdict(int)          # (unit, port, cycle) -> 已占用数
        self.streams = defaultdict(list)       # (d, s, k) -> [(lo, hi)]
        self.plane = defaultdict(lambda: {"activate": -1, "install": -1, "mv": -1})
        self.mem = defaultdict(lambda: [-1, -1])   # (slice, addr) -> [last_write, last_read]
        self.busy = defaultdict(int)
        self.makespan = 0

    # ---------- 组内相对时间 ----------
    def relative_times(self, group):
        t = self.t
        pos = {op: t.unit_pos(unit_of(op)) for op in group}
        rel = {group[0]: 0}
        changed = True
        while changed:                 # 沿 SSA 边双向传播,组很小,直接迭代到不动点
            changed = False
            for op in group:
                for res in op.results:
                    for use in res.uses:
                        c = use.operation
                        if pos[c] == pos[op]:
                            raise ScheduleError(f"{op.name} 与消费者 {c.name} 在同一位置,stream 无法传递")
                        delta = out_latency(op, t) + abs(pos[c] - pos[op])
                        if op in rel and c not in rel:
                            rel[c] = rel[op] + delta; changed = True
                        elif c in rel and op not in rel:
                            rel[op] = rel[c] - delta; changed = True
                        elif op in rel and c in rel and rel[c] - rel[op] != delta:
                            raise ScheduleError(
                                f"{c.name} 的多个操作数无法同时到达(差 {rel[c] - rel[op] - delta} 拍),"
                                "需要经 SRAM 中转 —— 尚未实现")
        base = min(rel.values())
        return {op: r - base for op, r in rel.items()}, pos

    # ---------- 非 SSA 依赖给出的下界 ----------
    def lower_bound(self, op) -> int:
        if isinstance(op, InstallOp):
            return self.plane[op.plane.value.data]["activate"] + 1
        if isinstance(op, ActivateOp):
            s = self.plane[op.plane.value.data]
            return max(s["install"], s["mv"]) + 1
        if isinstance(op, (MatvecOp, MatvecOutOp)):
            return self.plane[op.plane.value.data]["activate"] + 1
        if isinstance(op, ReadOp):
            return self.mem[(op.slice.data, op.addr.value.data)][0] + 1
        if isinstance(op, WriteOp):
            w, r = self.mem[(op.slice.data, op.addr.value.data)]
            return max(w, r) + 1
        return 0

    # ---------- 值在 stream 上的轨迹 ----------
    def value_tracks(self, group, rel, pos):
        """每个组内生产的值 -> (方向, 相对对角线偏移, 位置区间, 宽度)"""
        tracks = []
        for op in group:
            for res in op.results:
                users = [u.operation for u in res.uses]
                if not users:
                    raise ScheduleError(f"{op.name} 的结果没有消费者")
                p = pos[op]
                dirs = {1 if pos[u] > p else -1 for u in users}
                if len(dirs) != 1:
                    raise ScheduleError(f"{op.name} 的消费者分在两侧,需拆成两个值")
                d = dirs.pop()
                far = max(pos[u] for u in users) if d > 0 else min(pos[u] for u in users)
                lo, hi = (p + 1, far) if d > 0 else (far, p - 1)
                enter = rel[op] + out_latency(op, self.t)        # 相对“上 stream”时刻
                tracks.append((op, res, d, p, enter, lo, hi, value_width(res)))
        return tracks

    def _free_streams(self, d, k, lo, hi, width, taken):
        free = []
        for s in range(self.t.streams_per_dir):
            if (d, s, k) in taken:
                continue
            if all(hi < a or lo > b for a, b in self.streams.get((d, s, k), ())):
                free.append(s)
                if len(free) == width:
                    return free
        return None

    def try_place(self, group, rel, pos, tracks, t0):
        need = defaultdict(int)
        for op in group:
            need[(unit_of(op), port_of(op), t0 + rel[op])] += 1
        for (u, p, c), n in need.items():
            if self.slots[(u, p, c)] + n > self.cap[p]:
                return None
        assign, taken = {}, set()
        for (op, res, d, p, enter, lo, hi, w) in tracks:
            k = p - d * (t0 + enter)
            ss = self._free_streams(d, k, lo, hi, w, taken)
            if ss is None:
                return None
            taken.update((d, s, k) for s in ss)
            assign[res] = (d, k, lo, hi, ss)
        return need, assign

    def schedule_group(self, group):
        rel, pos = self.relative_times(group)
        tracks = self.value_tracks(group, rel, pos)
        t0 = max([0] + [self.lower_bound(op) - rel[op] for op in group])
        for t in range(t0, t0 + 200000):
            placed = self.try_place(group, rel, pos, tracks, t)
            if placed is not None:
                break
        else:
            raise ScheduleError("20 万拍内找不到可行位置")
        need, assign = placed
        for key, n in need.items():
            self.slots[key] += n
            self.busy[key[:2]] += n
        for res, (d, k, lo, hi, ss) in assign.items():
            for s in ss:
                self.streams[(d, s, k)].append((lo, hi))
            owner = res.owner
            owner.attributes["dir"] = IntegerAttr(d, i64)
            owner.attributes["streams"] = ArrayAttr([IntegerAttr(s, i64) for s in ss])
        for op in group:
            c = t + rel[op]
            op.attributes["cycle"] = IntegerAttr(c, i64)
            self.commit_state(op, c)
            self.makespan = max(self.makespan, c + out_latency(op, self.t) + 1)

    def commit_state(self, op, c):
        if isinstance(op, InstallOp):
            s = self.plane[op.plane.value.data]; s["install"] = max(s["install"], c)
        elif isinstance(op, ActivateOp):
            self.plane[op.plane.value.data]["activate"] = c
        elif isinstance(op, (MatvecOp, MatvecOutOp)):
            s = self.plane[op.plane.value.data]; s["mv"] = max(s["mv"], c)
        elif isinstance(op, ReadOp):
            m = self.mem[(op.slice.data, op.addr.value.data)]; m[1] = max(m[1], c)
        elif isinstance(op, WriteOp):
            m = self.mem[(op.slice.data, op.addr.value.data)]; m[0] = max(m[0], c)


def rigid_groups(ops):
    """SSA 连通分量,按首条指令的程序顺序排列。"""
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
    for op in ops:                        # ops 按程序顺序,组内顺序也是程序顺序
        groups[find(op)].append(op)
    return list(groups.values())          # dict 保持插入顺序 = 各组首条指令的程序顺序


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
