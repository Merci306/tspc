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

_VACC_FNS = frozenset({"gacc", "gout", "smax", "ssum", "sprob", "rms", "rmsmul",
             "gdn_acc", "gdn_gate", "gdn_mix", "gdn_sq", "gdn_norm", "gdn_upd", "iacc", "ikey", "sexp", "lsum", "anorm", "lsep", "spm", "spw", "cacc", "cfin", "lnsx", "lnst", "lnmul", "accp", "accadd", "padd", "prq", "prq_relu", "fstore", "kstore", "kplane", "kadd", "kout", "kout_relu", "requant_r", "requant_r_relu", "rqadd", "koadd", "pqadd", "gate", "gmul"})     # 使用 VXM 累加器 slot 的函数
# 只读 slot、不改它的函数(彼此之间不必按程序顺序)
_VACC_READERS = frozenset({"gdn_sq", "gdn_norm", "gdn_upd", "requant_r", "requant_r_relu", "rqadd", "gmul"})
from .target import Target


class ScheduleError(Exception):
    pass


def chip_of(op) -> int:
    c = op.properties.get("chip")
    return c.value.data if c is not None else 0


_MXM_NAMES = tuple(f"MXM{i}" for i in range(64))
_LINK_NAMES = tuple(f"L{i}" for i in range(64))


def unit_of(op) -> str:
    tp = type(op)
    p = op.properties
    if tp is ReadOp or tp is WriteOp or tp is ReadIndOp:
        return p["slice"].data
    if tp is InstallOp or tp is MatvecOp or tp is MatvecOutOp or tp is ActivateOp or tp is Install4Op:
        pl = p["plane"].value.data
        return _MXM_NAMES[pl] if pl < 64 else f"MXM{pl}"
    if tp is VxmOp or tp is RouteOp:
        return "VXM"
    if tp is SendOp or tp is RecvOp:
        lk = p["link"].value.data
        return _LINK_NAMES[lk] if lk < 64 else f"L{lk}"
    if tp is TLoadOp or tp is TEmitOp or tp is PermOp:
        return p["unit"].data
    raise ScheduleError(f"未知指令 {op.name}")


_PORT = {ReadOp: "rd", ReadIndOp: "rd", WriteOp: "wr", InstallOp: "install", Install4Op: "install", ActivateOp: "activate",
         MatvecOp: "mv", MatvecOutOp: "mv", VxmOp: "alu", RouteOp: "alu", SendOp: "tx", RecvOp: "rx",
         TLoadOp: "tload", TEmitOp: "temit", PermOp: "perm"}


def port_of(op) -> str:
    return _PORT[type(op)]


def port_duration(op, t: Target) -> int:
    """指令占用发射端口的拍数:链路收发要占满一个向量的串行化时间,其余 1 拍。"""
    tp = type(op)
    return t.c2c_ser if (tp is SendOp or tp is RecvOp) else 1


def port_count(op) -> int:
    """每拍占用端口的份数:融合 VXM 运算占多个 ALU,其余 1。"""
    if type(op) is VxmOp:
        a = op.properties.get("alus")
        if a is not None:
            return a.value.data
    return 1


def out_latency(op, t: Target) -> int:
    tp = type(op)
    if tp is ReadOp or tp is ReadIndOp:
        return t.lat_mem_read
    if tp is MatvecOutOp:
        return t.lat_mxm
    if tp is VxmOp:
        return t.lat_vxm
    if tp is RecvOp:
        return t.lat_recv
    if tp is TEmitOp or tp is PermOp:
        return t.lat_sxm
    return 0


_WIDTH_CACHE = {}


def value_width(v) -> int:
    """一个值占几条 stream:vector<320 x iN> 占 N/8 条;链路上的值不占 stream。"""
    vt = v.type
    w = _WIDTH_CACHE.get(vt)
    if w is None:
        w = 0 if type(vt) is LinkType else max(1, vt.element_type.bitwidth // 8)
        _WIDTH_CACHE[vt] = w
    return w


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
        self.slots = defaultdict(dict)         # (chip, unit, port) -> {cycle: 已占用数}
        self.full = defaultdict(dict)          # (chip, unit, port) -> {已占满 cycle: 下一个候选周期(并查集式跳转)}
        self.streams = {}                      # (chip, d, k) -> {stream 号: [(lo, hi)]}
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
        self._lat = {ReadOp: t.lat_mem_read, ReadIndOp: t.lat_mem_read, MatvecOutOp: t.lat_mxm,
                     VxmOp: t.lat_vxm, RecvOp: t.lat_recv, TEmitOp: t.lat_sxm, PermOp: t.lat_sxm}
        self._pos = {}
        self._c2c_hop = t.c2c_ser + t.c2c_latency
        self._c2c_ser = t.c2c_ser
        self._n_streams = t.streams_per_dir
        self._shadow_depth = t.shadow_depth
        self._n_idx_regs = t.n_idx_regs
        self._s_single = tuple((s,) for s in range(t.streams_per_dir))

    def _unit_pos(self, u: str) -> int:
        p = self._pos.get(u)
        if p is None:
            p = self._pos[u] = self.t.unit_pos(u)
        return p

    # ---------- 组内相对时间 ----------
    def delta(self, prod, cons, pos):
        if type(cons) is RecvOp:
            return self._c2c_hop
        pc, pp = pos[cons], pos[prod]
        if pc == pp:
            raise ScheduleError(f"{prod.name} 与消费者 {cons.name} 在同一位置,stream 无法传递")
        return self._lat.get(type(prod), 0) + (pc - pp if pc > pp else pp - pc)

    def relative_times(self, group):
        pos = {op: self._unit_pos(unit_of(op)) for op in group}
        rel = {group[0]: 0}
        changed = True
        while changed:
            changed = False
            for op in group:
                ro = rel.get(op)
                for res in op.results:
                    for use in res.uses:
                        c = use.operation
                        dlt = self.delta(op, c, pos)
                        rc = rel.get(c)
                        if ro is not None and rc is None:
                            rel[c] = ro + dlt
                            changed = True
                        elif rc is not None and ro is None:
                            ro = rel[op] = rc - dlt
                            changed = True
                        elif ro is not None and rc is not None and rc - ro != dlt:
                            raise ScheduleError(
                                f"{c.name} 的多个操作数无法同时到达(差 {rc - ro - dlt} 拍),"
                                "需要经 SRAM 中转 —— 尚未实现")
        base = min(rel.values())
        if base:
            return {op: r - base for op, r in rel.items()}, pos
        return rel, pos

    # ---------- 状态依赖给出的下界 ----------
    def lower_bound(self, op) -> int:
        tp = type(op)
        pr = op.properties
        ch_a = pr.get("chip")
        ch = ch_a.value.data if ch_a is not None else 0
        if tp is ReadOp:
            m = self.mem.get((ch, pr["slice"].data, pr["addr"].value.data))
            return m[0] + 1 if m is not None else 0
        if tp is InstallOp or tp is Install4Op:
            tile = pr.get("tile")
            if tile is not None:            # 多个影子缓冲:第 j 个 tile 等第 j - shadow_depth 个 tile 激活(腾出缓冲)
                j = tile.value.data - self._shadow_depth
                return self.acts[(ch, pr["plane"].value.data)][j] + 1 if j >= 0 else 0
            s = self.plane.get((ch, pr["plane"].value.data))
            return s["activate"] + 1 if s is not None else 0
        if tp is WriteOp:
            m = self.mem.get((ch, pr["slice"].data, pr["addr"].value.data))
            if m is None:
                return 0
            return (m[0] if m[0] > m[1] else m[1]) + 1
        if tp is MatvecOp or tp is MatvecOutOp:
            p, s = pr["plane"].value.data, pr["slot"].value.data
            ps = self.plane.get((ch, p))
            a = ps["activate"] if ps is not None else -1
            m = self.macc.get((ch, p, s), -1)
            return (a if a > m else m) + 1
        if tp is ActivateOp:
            s = self.plane.get((ch, pr["plane"].value.data))
            if s is None:
                return 0
            i_, mv = s["install"], s["mv"]
            return (i_ if i_ > mv else mv) + 1
        if tp is VxmOp:
            fn = pr["fn"].data
            lb = 0
            if fn == "gacc":
                v = self.vacc.get((ch, pr["slot"].value.data), -1)
                r = self.regs[(ch, pr["reg"].value.data)]["route"]
                lb = (v if v > r else r) + 1
            elif fn in _VACC_FNS:
                sl = pr.get("slot")
                if sl is not None:
                    key = (ch, sl.value.data)
                    # 只读 slot 的指令之间不必排队,只要在上一次写之后;写要在之前所有读写之后
                    lb = (self.vacc_w.get(key, -1) if fn in _VACC_READERS else self.vacc.get(key, -1)) + 1
            rsl = pr.get("rslot")
            if rsl is not None:
                rlb = self.vacc_w.get((ch, rsl.value.data), -1) + 1
                if rlb > lb:
                    lb = rlb
            return lb
        if tp is ReadIndOp:      # 间接读只访问只读的权重区,只需等索引寄存器就绪
            return self.regs[(ch, pr["reg"].value.data)]["route"] + 1
        if tp is TLoadOp:
            s = self.tr[(ch, pr["unit"].data)]
            # 块的第一行:等上一块全部读出;其余行:等本块第一行(它负责清零)
            if "first" in pr:
                l_, e_ = s["load"], s["emit"]
                return (l_ if l_ > e_ else e_) + 1
            return s["first"] + 1
        if tp is TEmitOp:
            return self.tr[(ch, pr["unit"].data)]["load"] + 1
        if tp is RouteOp:
            r0, k = pr["reg0"].value.data, pr["k"].value.data
            n_r = self._n_idx_regs
            lb = 0
            for j in range(k):
                rg = self.regs[(ch, (r0 + j) % n_r)]
                m = rg["route"] if rg["route"] > rg["use"] else rg["use"]
                if m + 1 > lb:
                    lb = m + 1
            sl = pr.get("slot")
            if sl is not None:
                v = self.vacc.get((ch, sl.value.data), -1) + 1
                if v > lb:
                    lb = v
            return lb
        return 0

    def route_regs(self, op):
        pr = op.properties
        r0, k = pr["reg0"].value.data, pr["k"].value.data
        return [(r0 + j) % self._n_idx_regs for j in range(k)]

    def commit_state(self, op, c):
        tp = type(op)
        pr = op.properties
        ch_a = pr.get("chip")
        ch = ch_a.value.data if ch_a is not None else 0
        if tp is ReadOp:
            m = self.mem[(ch, pr["slice"].data, pr["addr"].value.data)]
            if c > m[1]:
                m[1] = c
        elif tp is InstallOp or tp is Install4Op:
            s = self.plane[(ch, pr["plane"].value.data)]
            if c > s["install"]:
                s["install"] = c
        elif tp is WriteOp:
            m = self.mem[(ch, pr["slice"].data, pr["addr"].value.data)]
            if c > m[0]:
                m[0] = c
        elif tp is MatvecOp or tp is MatvecOutOp:
            pl = pr["plane"].value.data
            s = self.plane[(ch, pl)]
            if c > s["mv"]:
                s["mv"] = c
            k = (ch, pl, pr["slot"].value.data)
            if c > self.macc[k]:
                self.macc[k] = c
        elif tp is ActivateOp:
            pl = pr["plane"].value.data
            self.plane[(ch, pl)]["activate"] = c
            self.acts[(ch, pl)].append(c)
        elif tp is VxmOp:
            fn = pr["fn"].data
            if fn in _VACC_FNS:
                sl = pr.get("slot")
                if sl is not None:
                    key = (ch, sl.value.data)
                    if c > self.vacc[key]:
                        self.vacc[key] = c
                    if fn not in _VACC_READERS and c > self.vacc_w[key]:
                        self.vacc_w[key] = c
                    if fn == "gacc":
                        r = self.regs[(ch, pr["reg"].value.data)]
                        if c > r["use"]:
                            r["use"] = c
            rsl = pr.get("rslot")
            if rsl is not None:
                rkey = (ch, rsl.value.data)
                if c > self.vacc[rkey]:
                    self.vacc[rkey] = c
        elif tp is ReadIndOp:
            r = self.regs[(ch, pr["reg"].value.data)]
            if c > r["use"]:
                r["use"] = c
        elif tp is TLoadOp:
            s = self.tr[(ch, pr["unit"].data)]
            if c > s["load"]:
                s["load"] = c
            if "first" in pr:
                s["first"] = c
        elif tp is TEmitOp:
            s = self.tr[(ch, pr["unit"].data)]
            if c > s["emit"]:
                s["emit"] = c
        elif tp is RouteOp:
            for r in self.route_regs(op):
                self.regs[(ch, r)]["route"] = c
            sl = pr.get("slot")
            if sl is not None:
                key = (ch, sl.value.data)
                if c > self.vacc[key]:
                    self.vacc[key] = c

    # ---------- 值在 stream 上的轨迹 ----------
    def value_tracks(self, group, rel, pos):
        tracks = []
        lat_map = self._lat
        for op in group:
            if not op.results:
                continue
            p = pos[op]
            ch_a = op.properties.get("chip")
            ch = ch_a.value.data if ch_a is not None else 0
            enter = rel[op] + lat_map.get(type(op), 0)
            for res in op.results:
                w = value_width(res)
                users = [u.operation for u in res.uses]
                if not users:
                    raise ScheduleError(f"{op.name} 的结果没有消费者")
                if w == 0:
                    continue
                if len(users) == 1:
                    up = pos[users[0]]
                    d = 1 if up > p else -1
                    lo, hi = (p + 1, up) if d > 0 else (up, p - 1)
                else:
                    p0 = pos[users[0]]
                    d = 1 if p0 > p else -1
                    far = p0
                    for u in users[1:]:
                        up = pos[u]
                        if (up > p) != (d > 0):
                            raise ScheduleError(f"{op.name} 的消费者分在两侧,需拆成两个值")
                        if d > 0:
                            if up > far:
                                far = up
                        else:
                            if up < far:
                                far = up
                    lo, hi = (p + 1, far) if d > 0 else (far, p - 1)
                tracks.append((res, ch, d, p, enter, lo, hi, w))
        return tracks

    def _free_streams(self, ch, d, k, lo, hi, width, taken):
        by_k = self.streams.get((ch, d))
        dk = by_k.get(k) if by_k is not None else None
        if dk is None and not taken:
            return self._s_single[0] if width == 1 else tuple(range(width))
        n_s = self._n_streams
        if width == 1:
            for s in range(n_s):
                if taken and (ch, d, s, k) in taken:
                    continue
                if dk is not None:
                    ivs = dk.get(s)
                    if ivs is not None:
                        conflict = False
                        for a, b in ivs:
                            if not (hi < a or lo > b):
                                conflict = True
                                break
                        if conflict:
                            continue
                return self._s_single[s]
            return None
        free = []
        for s in range(n_s):
            if taken and (ch, d, s, k) in taken:
                continue
            if dk is not None:
                ivs = dk.get(s)
                if ivs is not None:
                    conflict = False
                    for a, b in ivs:
                        if not (hi < a or lo > b):
                            conflict = True
                            break
                    if conflict:
                        continue
            free.append(s)
            if len(free) == width:
                return tuple(free)
        return None

    @staticmethod
    def _skip_full(full_d, c):
        """从第 c 拍起,跳过该端口已占满的周期(带路径压缩)。"""
        j = full_d.get(c)
        if j is None:
            return c
        path = [c]
        c = j
        while True:
            j = full_d.get(c)
            if j is None:
                break
            path.append(c)
            c = j
        for k in path:
            full_d[k] = c
        return c

    def _next_free(self, key3, c, n):
        """>= c 的第一个还能再放 n 条指令的周期。"""
        cap = self.cap[key3[2]]
        full_d = self.full[key3]
        slots_d = self.slots[key3]
        c = self._skip_full(full_d, c)
        while slots_d.get(c, 0) + n > cap:
            c = self._skip_full(full_d, c + 1)
        return c

    def _schedule_pair(self, op0, op1):
        """常见 2-op 刚性组快速路径(如 ReadOp -> InstallOp,占全部刚性组 90% 以上)。"""
        u0, u1 = unit_of(op0), unit_of(op1)
        p0, p1 = self._unit_pos(u0), self._unit_pos(u1)
        if p0 == p1:
            raise ScheduleError(f"{op0.name} 与消费者 {op1.name} 在同一位置,stream 无法传递")
        tp0, tp1 = type(op0), type(op1)
        enter = self._lat.get(tp0, 0)
        if p1 > p0:
            d, lo, hi, rel1 = 1, p0 + 1, p1, enter + p1 - p0
        else:
            d, lo, hi, rel1 = -1, p1, p0 - 1, enter + p0 - p1
        res = op0.results[0]
        w = value_width(res)
        ch0 = chip_of(op0)
        ch1 = chip_of(op1)
        pt0, pt1 = _PORT[tp0], _PORT[tp1]
        k0, k1 = (ch0, u0, pt0), (ch1, u1, pt1)
        cap0, cap1 = self.cap[pt0], self.cap[pt1]
        n0 = port_count(op0)
        n1 = port_count(op1)
        if n0 > cap0:
            raise ScheduleError(f"芯片 {ch0} 的 {u0} 在同一拍需要 {n0} 个 {pt0} 口,超过容量 {cap0}")
        if n1 > cap1:
            raise ScheduleError(f"芯片 {ch1} 的 {u1} 在同一拍需要 {n1} 个 {pt1} 口,超过容量 {cap1}")
        lb0 = self.lower_bound(op0)
        lb1 = self.lower_bound(op1) - rel1
        t = lb0 if lb0 > lb1 else lb1
        if t < 0:
            t = 0
        limit = t + 200000
        s0, f0 = self.slots[k0], self.full[k0]
        s1, f1 = self.slots[k1], self.full[k1]
        skip = self._skip_full
        streams = self.streams
        n_s = self._n_streams
        single = self._s_single
        while True:
            c0 = skip(f0, t)
            while s0.get(c0, 0) + n0 > cap0:
                c0 = skip(f0, c0 + 1)
            t1 = t + rel1
            c1 = skip(f1, t1)
            while s1.get(c1, 0) + n1 > cap1:
                c1 = skip(f1, c1 + 1)
            b1 = c1 - rel1
            bump = c0 if c0 > b1 else b1
            if bump != t:
                t = bump
                if t > limit:
                    raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
                continue
            k = p0 - d * (t + enter)
            dk = streams.get((ch0, d, k))
            if dk is None:
                ss = single[0] if w == 1 else tuple(range(w))
                break
            if w == 1:
                ss = None
                for s in range(n_s):
                    ivs = dk.get(s)
                    if ivs is None:
                        ss = single[s]
                        break
                    ok = True
                    for a, b in ivs:
                        if not (hi < a or lo > b):
                            ok = False
                            break
                    if ok:
                        ss = single[s]
                        break
            else:
                ss = self._free_streams(ch0, d, k, lo, hi, w, None)
            if ss is not None:
                break
            t += 1
            if t > limit:
                raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
        v0 = s0.get(t, 0) + n0
        s0[t] = v0
        if v0 >= cap0:
            f0[t] = t + 1
        self.busy[k0] += n0
        t1 = t + rel1
        v1 = s1.get(t1, 0) + n1
        s1[t1] = v1
        if v1 >= cap1:
            f1[t1] = t1 + 1
        self.busy[k1] += n1
        cdk = (ch0, d, k)
        dk = streams.get(cdk)
        if dk is None:
            streams[cdk] = {s: [(lo, hi)] for s in ss}
        else:
            for s in ss:
                ivs = dk.get(s)
                if ivs is None:
                    dk[s] = [(lo, hi)]
                else:
                    ivs.append((lo, hi))
        op0.attributes["dir"] = _i(d)
        op0.attributes["streams"] = _ints(ss)
        op0.attributes["cycle"] = _i(t)
        op1.attributes["cycle"] = _i(t1)
        self.commit_state(op0, t)
        self.commit_state(op1, t1)
        end0 = t + enter + 1
        end1 = t1 + 1
        end = end0 if end0 > end1 else end1
        if end > self.makespan:
            self.makespan = end

    def try_place(self, need_rel, tracks, t0):
        """在 t0 尝试放置。端口冲突时返回 ("bump", 下一个值得尝试的起点);stream 冲突返回 ("bump", t0+1)。"""
        bump = t0
        for (key3, rc), n in need_rel.items():
            c = self._next_free(key3, t0 + rc, n)
            if c != t0 + rc:
                b = c - rc
                if b > bump:
                    bump = b
        if bump != t0:
            return "bump", bump
        assign = {}
        taken = set() if len(tracks) > 1 else None
        for (res, ch, d, p, enter, lo, hi, w) in tracks:
            k = p - d * (t0 + enter)
            ss = self._free_streams(ch, d, k, lo, hi, w, taken)
            if ss is None:
                return "bump", t0 + 1
            if taken is not None:
                for s in ss:
                    taken.add((ch, d, s, k))
            assign[res] = (ch, d, k, lo, hi, ss)
        return "ok", assign

    def schedule_group(self, group):
        if len(group) == 2:
            op0, op1 = group
            tp0, tp1 = type(op0), type(op1)
            if (tp0 is not SendOp and tp0 is not RecvOp and tp1 is not SendOp and tp1 is not RecvOp
                    and len(op0.results) == 1 and not op1.results):
                r0 = op0.results[0]
                if r0.has_one_use() and r0.first_use.operation is op1:
                    self._schedule_pair(op0, op1)
                    return
        t_ = self.t
        rel, pos = self.relative_times(group)
        tracks = self.value_tracks(group, rel, pos)
        need_rel = defaultdict(int)               # ((chip, unit, port), 相对周期) -> 条数
        for op in group:
            tp = type(op)
            key3 = (chip_of(op), unit_of(op), _PORT[tp])
            dur = self._c2c_ser if (tp is SendOp or tp is RecvOp) else 1
            cnt = port_count(op)
            ro = rel[op]
            for dc in range(dur):
                need_rel[(key3, ro + dc)] += cnt
        for (key3, rc), n_ in need_rel.items():
            if n_ > self.cap[key3[2]]:          # 同一组在同一拍要的端口份数超过容量:任何起始周期都放不下
                raise ScheduleError(f"芯片 {key3[0]} 的 {key3[1]} 在同一拍需要 {n_} 个 {key3[2]} 口,超过容量 {self.cap[key3[2]]}")
        t0 = 0
        for op in group:
            lb = self.lower_bound(op) - rel[op]
            if lb > t0:
                t0 = lb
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
            c = t + rc
            sd = self.slots[key3]
            v = sd.get(c, 0) + n
            sd[c] = v
            if v >= self.cap[key3[2]]:
                self.full[key3][c] = c + 1
            self.busy[key3] += n
        streams = self.streams
        for res, (ch, d, k, lo, hi, ss) in assign.items():
            cdk = (ch, d, k)
            dk = streams.get(cdk)
            if dk is None:
                streams[cdk] = {s: [(lo, hi)] for s in ss}
            else:
                for s in ss:
                    ivs = dk.get(s)
                    if ivs is None:
                        dk[s] = [(lo, hi)]
                    else:
                        ivs.append((lo, hi))
            res.owner.attributes["dir"] = _i(d)
            res.owner.attributes["streams"] = _ints(ss)
        lat_map = self._lat
        for op in group:
            c = t + rel[op]
            op.attributes["cycle"] = _i(c)
            self.commit_state(op, c)
            has_out = any(value_width(r) > 0 for r in op.results)
            end = c + lat_map.get(type(op), 0) + 1 if has_out else c + (self._c2c_ser if type(op) in (SendOp, RecvOp) else 1)
            if end > self.makespan:
                self.makespan = end


def rigid_groups(ops):
    """SSA 连通分量(可跨芯片),按首条指令的程序顺序排列。"""
    parent = {op: op for op in ops}

    def find(x):
        r = x
        while parent[r] is not r:
            r = parent[r]
        while x is not r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for op in ops:
        if not op.results:
            continue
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
    ops = [o for o in prog.body.block.ops if type(o) is not PreloadOp and type(o) is not OutputOp]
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


# ======================= 轻量 FastOp 调度器(零 xDSL IR 开销) =======================
def _op_vid(op):
    return op.vid


_INF = 1 << 60


class _FastScheduler:
    """与 _Scheduler 完全等价的时空调度器,直接操作 FastOp 整数标签与槽位,避免任何 xDSL 属性/IR 访问。"""

    def __init__(self, t: Target, written_addrs=None, track_profile: bool = False, iface=frozenset()):
        self.t = t
        self.cap = t.port_capacity()
        self._pstate = {}                    # (chip, unit, port) -> [slots_d, full_d, cap, busy, min_free]
        self.streams = {}                    # (chip, d) -> {k: list[list[(lo, hi)] | None]} (长 streams_per_dir)
        self.plane = {}                      # (chip, plane) -> [act_l, inst_l, mv_l, act_f, inst_f, mv_f]
        self.acts = defaultdict(list)
        self.mem_w = {}                      # (chip, slice, addr) -> last_write
        self.mem_r = {}                      # (chip, slice, addr) -> last_read
        self.written = written_addrs
        self._iface = iface if iface else None
        self._tracked = None if written_addrs is None else (written_addrs | iface if iface else written_addrs)
        self._track_prof = track_profile
        self._first = {}
        self._last = {}
        self.regs = {}                       # (chip, reg) -> [route, use]
        self.vacc = {}                       # (chip, slot) -> last access
        self.vacc_w = {}                     # (chip, slot) -> last write
        self.macc = {}                       # (chip, plane, slot) -> [last, first]
        self.tr = {}                         # (chip, SXM) -> [load, first, emit]
        self.makespan = 0
        self._lat = (
            t.lat_mem_read, t.lat_mem_read, 0, 0, 0, 0,
            0, t.lat_mxm, t.lat_vxm, 0, 0, t.lat_sxm, t.lat_sxm, 0, t.lat_recv,
        )
        self._pos = {}
        self._pair_geom = {}                 # (u0, u1) -> (d, lo, hi, rel1, p0, enter)
        self._c2c_hop = t.c2c_ser + t.c2c_latency
        self._c2c_ser = t.c2c_ser
        self._n_streams = t.streams_per_dir
        self._shadow_depth = t.shadow_depth
        self._n_idx_regs = t.n_idx_regs
        self._s_single = tuple((s,) for s in range(t.streams_per_dir))

    def _ev(self, key, c: int):
        f_ = self._first.get(key)
        if f_ is None or c < f_:
            self._first[key] = c
        if c > self._last.get(key, -1):
            self._last[key] = c

    def _get_ps(self, key3):
        ps = self._pstate.get(key3)
        if ps is None:
            ps = self._pstate[key3] = [{}, {}, self.cap[key3[2]], 0, 0]
        return ps

    def _unit_pos(self, u: str) -> int:
        p = self._pos.get(u)
        if p is None:
            p = self._pos[u] = self.t.unit_pos(u)
        return p

    @staticmethod
    def _skip_full(full_d, c):
        j = full_d.get(c)
        if j is None:
            return c
        path = [c]
        c = j
        while True:
            j = full_d.get(c)
            if j is None:
                break
            path.append(c)
            c = j
        for k in path:
            full_d[k] = c
        return c

    def _next_free(self, key3, c, n):
        ps = self._pstate.get(key3)
        if ps is None:
            return c
        sd, fd, cap, _, mf = ps
        if c < mf:
            c = mf
        if c in fd:
            c = self._skip_full(fd, c)
        while sd.get(c, 0) + n > cap:
            c += 1
            if c in fd:
                c = self._skip_full(fd, c)
        return c

    def _free_streams(self, ch, d, k, lo, hi, width, taken):
        by_k = self.streams.get((ch, d))
        dk = by_k.get(k) if by_k is not None else None
        if dk is None and not taken:
            return self._s_single[0] if width == 1 else tuple(range(width))
        n_s = self._n_streams
        if width == 1:
            for s in range(n_s):
                if taken and (ch, d, s, k) in taken:
                    continue
                if dk is not None:
                    ivs = dk[s]
                    if ivs is not None:
                        conflict = False
                        for a, b in ivs:
                            if not (hi < a or lo > b):
                                conflict = True
                                break
                        if conflict:
                            continue
                return self._s_single[s]
            return None
        free = []
        for s in range(n_s):
            if taken and (ch, d, s, k) in taken:
                continue
            if dk is not None:
                ivs = dk[s]
                if ivs is not None:
                    conflict = False
                    for a, b in ivs:
                        if not (hi < a or lo > b):
                            conflict = True
                            break
                    if conflict:
                        continue
            free.append(s)
            if len(free) == width:
                return tuple(free)
        return None

    def lower_bound(self, op) -> int:
        from .fast_ir import (
            OP_ACTIVATE, OP_INSTALL, OP_INSTALL4, OP_MATVEC, OP_MATVEC_OUT, OP_READ, OP_READ_IND,
            OP_ROUTE, OP_TEMIT, OP_TLOAD, OP_VXM, OP_WRITE,
        )
        k = op.kind
        ch = op.chip
        if k == OP_READ:
            m = self.mem_w.get((ch, op.a0, op.a1))
            return m + 1 if m is not None else 0
        if k == OP_INSTALL or k == OP_INSTALL4:
            if op.a2 >= 0:
                j = op.a2 - self._shadow_depth
                return self.acts[(ch, op.a0)][j] + 1 if j >= 0 else 0
            s = self.plane.get((ch, op.a0))
            return s[0] + 1 if s is not None else 0
        if k == OP_WRITE:
            key = (ch, op.a0, op.a1)
            w = self.mem_w.get(key, -1)
            r = self.mem_r.get(key, -1)
            return (w if w > r else r) + 1
        if k == OP_MATVEC or k == OP_MATVEC_OUT:
            ps = self.plane.get((ch, op.a0))
            a = ps[0] if ps is not None else -1
            mc = self.macc.get((ch, op.a0, op.a1))
            m = mc[0] if mc is not None else -1
            return (a if a > m else m) + 1
        if k == OP_ACTIVATE:
            s = self.plane.get((ch, op.a0))
            if s is None:
                return 0
            i_, mv = s[1], s[2]
            return (i_ if i_ > mv else mv) + 1
        if k == OP_VXM:
            fn = op.a0
            lb = 0
            if fn == "gacc":
                v = self.vacc.get((ch, op.a1), -1)
                rg = self.regs.get((ch, op.extra["reg"]))
                r = rg[0] if rg is not None else -1
                lb = (v if v > r else r) + 1
            elif fn in _VACC_FNS and op.a1 >= 0:
                key = (ch, op.a1)
                lb = (self.vacc_w.get(key, -1) if fn in _VACC_READERS else self.vacc.get(key, -1)) + 1
            if op.a2 >= 0:
                rlb = self.vacc_w.get((ch, op.a2), -1) + 1
                if rlb > lb:
                    lb = rlb
            return lb
        if k == OP_READ_IND:
            rg = self.regs.get((ch, op.a1))
            return rg[0] + 1 if rg is not None else 0
        if k == OP_TLOAD:
            s = self.tr.get((ch, op.a0))
            if s is None:
                return 0
            if op.a2:
                l_, e_ = s[0], s[2]
                return (l_ if l_ > e_ else e_) + 1
            return s[1] + 1
        if k == OP_TEMIT:
            s = self.tr.get((ch, op.a0))
            return s[0] + 1 if s is not None else 0
        if k == OP_ROUTE:
            r0, kk, n_r = op.a0, op.a1, self._n_idx_regs
            lb = 0
            for j in range(kk):
                rg = self.regs.get((ch, (r0 + j) % n_r))
                if rg is not None:
                    m = rg[0] if rg[0] > rg[1] else rg[1]
                    if m + 1 > lb:
                        lb = m + 1
            if op.a2 >= 0:
                v = self.vacc.get((ch, op.a2), -1) + 1
                if v > lb:
                    lb = v
            return lb
        return 0

    def commit_state(self, op, c: int):
        from .fast_ir import (
            OP_ACTIVATE, OP_INSTALL, OP_INSTALL4, OP_MATVEC, OP_MATVEC_OUT, OP_READ, OP_READ_IND,
            OP_ROUTE, OP_TEMIT, OP_TLOAD, OP_VXM, OP_WRITE,
        )
        k = op.kind
        ch = op.chip
        if k == OP_READ:
            key = (ch, op.a0, op.a1)
            if self._tracked is None or key in self._tracked:
                if c > self.mem_r.get(key, -1):
                    self.mem_r[key] = c
                if self._iface is not None and key in self._iface:
                    self._ev(("rd", ch, op.a0, op.a1), c)
        elif k == OP_INSTALL or k == OP_INSTALL4:
            pk = (ch, op.a0)
            s = self.plane.get(pk)
            if s is None:
                self.plane[pk] = [-1, c, -1, _INF, c, _INF]
            else:
                if c > s[1]:
                    s[1] = c
                if c < s[4]:
                    s[4] = c
        elif k == OP_WRITE:
            key = (ch, op.a0, op.a1)
            if c > self.mem_w.get(key, -1):
                self.mem_w[key] = c
            if self._iface is not None and key in self._iface:
                self._ev(("wr", ch, op.a0, op.a1), c)
        elif k == OP_MATVEC or k == OP_MATVEC_OUT:
            pk = (ch, op.a0)
            s = self.plane.get(pk)
            if s is None:
                self.plane[pk] = [-1, -1, c, _INF, _INF, c]
            else:
                if c > s[2]:
                    s[2] = c
                if c < s[5]:
                    s[5] = c
            mk = (ch, op.a0, op.a1)
            mc = self.macc.get(mk)
            if mc is None:
                self.macc[mk] = [c, c]
            else:
                if c > mc[0]:
                    mc[0] = c
                if c < mc[1]:
                    mc[1] = c
        elif k == OP_ACTIVATE:
            pk = (ch, op.a0)
            s = self.plane.get(pk)
            if s is None:
                self.plane[pk] = [c, -1, -1, c, _INF, _INF]
            else:
                s[0] = c
                if c < s[3]:
                    s[3] = c
            self.acts[pk].append(c)
        elif k == OP_VXM:
            fn = op.a0
            if fn in _VACC_FNS and op.a1 >= 0:
                key = (ch, op.a1)
                if c > self.vacc.get(key, -1):
                    self.vacc[key] = c
                if fn not in _VACC_READERS and c > self.vacc_w.get(key, -1):
                    self.vacc_w[key] = c
                if self._track_prof:
                    self._ev(("vslot", ch, op.a1), c)
                if fn == "gacc":
                    reg = op.extra["reg"]
                    rk = (ch, reg)
                    rg = self.regs.get(rk)
                    if rg is None:
                        self.regs[rk] = [-1, c]
                    elif c > rg[1]:
                        rg[1] = c
                    if self._track_prof:
                        self._ev(("reg", ch, reg), c)
            if op.a2 >= 0:
                rkey = (ch, op.a2)
                if c > self.vacc.get(rkey, -1):
                    self.vacc[rkey] = c
                if self._track_prof:
                    self._ev(("vslot", ch, op.a2), c)
        elif k == OP_READ_IND:
            rk = (ch, op.a1)
            rg = self.regs.get(rk)
            if rg is None:
                self.regs[rk] = [-1, c]
            elif c > rg[1]:
                rg[1] = c
            if self._track_prof:
                self._ev(("reg", ch, op.a1), c)
        elif k == OP_TLOAD:
            tk = (ch, op.a0)
            s = self.tr.get(tk)
            if s is None:
                self.tr[tk] = [c, c if op.a2 else -1, -1]
            else:
                if c > s[0]:
                    s[0] = c
                if op.a2:
                    s[1] = c
            if self._track_prof:
                self._ev(("tr", ch, op.a0), c)
        elif k == OP_TEMIT:
            tk = (ch, op.a0)
            s = self.tr.get(tk)
            if s is None:
                self.tr[tk] = [-1, -1, c]
            elif c > s[2]:
                s[2] = c
            if self._track_prof:
                self._ev(("tr", ch, op.a0), c)
        elif k == OP_ROUTE:
            r0, kk, n_r = op.a0, op.a1, self._n_idx_regs
            for j in range(kk):
                ri = (r0 + j) % n_r
                rk = (ch, ri)
                rg = self.regs.get(rk)
                if rg is None:
                    self.regs[rk] = [c, -1]
                else:
                    rg[0] = c
                if self._track_prof:
                    self._ev(("reg", ch, ri), c)
            if op.a2 >= 0:
                key = (ch, op.a2)
                if c > self.vacc.get(key, -1):
                    self.vacc[key] = c
                if self._track_prof:
                    self._ev(("vslot", ch, op.a2), c)

    def _schedule_single(self, op):
        """1-op 独立刚性组快速路径(主要是 ActivateOp)。"""
        from .fast_ir import OP_PORTS, OP_VXM
        pt = OP_PORTS[op.kind]
        key3 = (op.chip, op.unit, pt)
        n = op.extra.get("alus", 1) if op.kind == OP_VXM else 1
        ps = self._get_ps(key3)
        sd, fd, cap, _, mf = ps
        if n > cap:
            raise ScheduleError(f"芯片 {op.chip} 的 {op.unit} 在同一拍需要 {n} 个 {pt} 口,超过容量 {cap}")
        t0 = self.lower_bound(op)
        if t0 < 0:
            t0 = 0
        t = t0 if t0 >= mf else mf
        if t in fd:
            t = self._skip_full(fd, t)
        while sd.get(t, 0) + n > cap:
            t += 1
            if t in fd:
                t = self._skip_full(fd, t)
        if t > t0 + 200000:
            raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op.name})")
        v = sd.get(t, 0) + n
        sd[t] = v
        ps[3] += n
        if v >= cap:
            fd[t] = t + 1
            if t == ps[4]:
                mf = t + 1
                while sd.get(mf, 0) >= cap:
                    mf += 1
                ps[4] = mf
        op.cycle = t
        self.commit_state(op, t)
        end = t + 1
        if end > self.makespan:
            self.makespan = end

    def _schedule_install_tile(self, op):
        """批量调度整块权重 tile(OP_INSTALL_TILE:最多 320 组连续 Read -> Install):
        将端口/平面/流表字典与每 slice 几何参数提到循环外,零对象分配、纯整数流键查表,结果与逐行调度逐拍一致。"""
        ch, pl, n_r, t_id = op.chip, op.a0, op.a1, op.a2
        rows_loc, f_norm, _, _, _ = op.extra
        if n_r == 0:
            op.cycle = 0
            op.extra = (rows_loc, f_norm, [], [], [])
            return
        u1 = op.unit
        p1 = self._unit_pos(u1)
        enter = self._lat[0]
        pstate = self._pstate
        k1 = (ch, u1, "install")
        ps1 = pstate.get(k1)
        if ps1 is None:
            ps1 = pstate[k1] = [{}, {}, self.cap["install"], 0, 0]
        s1, f1, cap1 = ps1[0], ps1[1], ps1[2]
        mf1 = ps1[4]
        pk = (ch, pl)
        if t_id >= 0:
            j = t_id - self._shadow_depth
            lb1_base = self.acts[pk][j] + 1 if j >= 0 else 0
        else:
            pst = self.plane.get(pk)
            lb1_base = pst[0] + 1 if pst is not None else 0
        mem_w = self.mem_w
        has_mw = bool(mem_w)
        tracked = self._tracked
        iface = self._iface
        mem_r = self.mem_r
        skip = self._skip_full
        n_s = self._n_streams
        cap_rd = self.cap["rd"]
        pair_geom = self._pair_geom
        streams = self.streams
        sl_info = {}
        rd_cycs = [0] * n_r
        inst_cycs = [0] * n_r
        row_st = [0] * n_r
        min_rd = _INF
        max_rd = -1
        min_in = _INF
        max_in = -1
        d_last = 0
        for r in range(n_r):
            u0, addr = rows_loc[r]
            info = sl_info.get(u0)
            if info is None:
                gkey = (u0, u1)
                geom = pair_geom.get(gkey)
                if geom is None:
                    p0 = self._unit_pos(u0)
                    if p0 == p1:
                        raise ScheduleError(f"tsp.read 与消费者 tsp.install 在同一位置,stream 无法传递")
                    if p1 > p0:
                        geom = (1, p0 + 1, p1, enter + p1 - p0, p0, enter)
                    else:
                        geom = (-1, p1, p0 - 1, enter + p0 - p1, p0, enter)
                    pair_geom[gkey] = geom
                d_, lo_, hi_, rel1_, p0_, _ = geom
                k0 = (ch, u0, "rd")
                ps0_ = pstate.get(k0)
                if ps0_ is None:
                    ps0_ = pstate[k0] = [{}, {}, cap_rd, 0, 0]
                st_chd = streams.get((ch, d_))
                if st_chd is None:
                    st_chd = streams[(ch, d_)] = {}
                info = (d_, lo_, hi_, rel1_, p0_, ps0_, ps0_[0], ps0_[1], ps0_[2], st_chd)
                sl_info[u0] = info
            d, lo, hi, rel1, p0, ps0, s0, f0, cap0, st_chd = info
            d_last = d
            if has_mw:
                mw = mem_w.get((ch, u0, addr))
                lb0 = mw + 1 if mw is not None else 0
            else:
                lb0 = 0
            lb1 = lb1_base - rel1
            t = lb0 if lb0 > lb1 else lb1
            mf0 = ps0[4]
            if t < mf0:
                t = mf0
            m1 = mf1 - rel1
            if t < m1:
                t = m1
            limit = t + 200000
            while True:
                c0 = f0.get(t, t)
                if c0 in f0:
                    c0 = f0[t] = skip(f0, c0)
                t1 = t + rel1
                c1 = f1.get(t1, t1)
                if c1 in f1:
                    c1 = f1[t1] = skip(f1, c1)
                b1 = c1 - rel1
                bump = c0 if c0 > b1 else b1
                if bump != t:
                    t = bump
                    if t > limit:
                        raise ScheduleError("20 万拍内找不到可行位置(组首指令 tsp.read)")
                    continue
                k = p0 - d * (t + enter)
                dk = st_chd.get(k)
                if dk is None:
                    s_id = 0
                    break
                s_id = -1
                for s_i in range(n_s):
                    ivs = dk[s_i]
                    if ivs is None:
                        s_id = s_i
                        break
                    for a, b in ivs:
                        if not (hi < a or lo > b):
                            break
                    else:
                        s_id = s_i
                        break
                if s_id >= 0:
                    break
                t += 1
                if t > limit:
                    raise ScheduleError("20 万拍内找不到可行位置(组首指令 tsp.read)")
            v0 = s0.get(t, 0) + 1
            s0[t] = v0
            ps0[3] += 1
            if v0 >= cap0:
                f0[t] = t + 1
                if t == mf0:
                    mf = t + 1
                    while s0.get(mf, 0) >= cap0:
                        mf += 1
                    ps0[4] = mf
            t1 = t + rel1
            v1 = s1.get(t1, 0) + 1
            s1[t1] = v1
            if v1 >= cap1:
                f1[t1] = t1 + 1
                if t1 == mf1:
                    mf = t1 + 1
                    while s1.get(mf, 0) >= cap1:
                        mf += 1
                    mf1 = mf
            if dk is None:
                arr = [None] * n_s
                arr[s_id] = [(lo, hi)]
                st_chd[k] = arr
            else:
                ivs = dk[s_id]
                if ivs is None:
                    dk[s_id] = [(lo, hi)]
                else:
                    ivs.append((lo, hi))
            if tracked is None or (ch, u0, addr) in tracked:
                mk = (ch, u0, addr)
                if t > mem_r.get(mk, -1):
                    mem_r[mk] = t
                if iface is not None and mk in iface:
                    self._ev(("rd", ch, u0, addr), t)
            rd_cycs[r] = t
            inst_cycs[r] = t1
            row_st[r] = s_id
            if t < min_rd:
                min_rd = t
            if t > max_rd:
                max_rd = t
            if t1 < min_in:
                min_in = t1
            if t1 > max_in:
                max_in = t1
        ps1[3] += n_r
        ps1[4] = mf1
        pst = self.plane.get(pk)
        if pst is None:
            self.plane[pk] = [-1, max_in, -1, _INF, min_in, _INF]
        else:
            if max_in > pst[1]:
                pst[1] = max_in
            if min_in < pst[4]:
                pst[4] = min_in
        end0 = max_rd + enter + 1
        end1 = max_in + 1
        end = end0 if end0 > end1 else end1
        if end > self.makespan:
            self.makespan = end
        op.cycle = min_rd
        op.dir = d_last
        op.extra = (rows_loc, f_norm, rd_cycs, inst_cycs, row_st)

    def _schedule_read_install(self, op0, op1):
        """极热路径:ReadOp -> InstallOp(占 8B / 70B 全部刚性组 95% 以上)。"""
        u0, u1 = op0.unit, op1.unit
        gkey = (u0, u1)
        geom = self._pair_geom.get(gkey)
        if geom is None:
            p0, p1 = self._unit_pos(u0), self._unit_pos(u1)
            if p0 == p1:
                raise ScheduleError(f"{op0.name} 与消费者 {op1.name} 在同一位置,stream 无法传递")
            enter = self._lat[0]
            if p1 > p0:
                geom = (1, p0 + 1, p1, enter + p1 - p0, p0, enter)
            else:
                geom = (-1, p1, p0 - 1, enter + p0 - p1, p0, enter)
            self._pair_geom[gkey] = geom
        d, lo, hi, rel1, p0, enter = geom
        ch = op0.chip
        pstate = self._pstate
        k0 = (ch, u0, "rd")
        ps0 = pstate.get(k0)
        if ps0 is None:
            ps0 = pstate[k0] = [{}, {}, self.cap["rd"], 0, 0]
        k1 = (ch, u1, "install")
        ps1 = pstate.get(k1)
        if ps1 is None:
            ps1 = pstate[k1] = [{}, {}, self.cap["install"], 0, 0]
        s0, f0, cap0, _, mf0 = ps0
        s1, f1, cap1, _, mf1 = ps1
        mem_w = self.mem_w
        if mem_w:
            mw = mem_w.get((ch, u0, op0.a1))
            lb0 = mw + 1 if mw is not None else 0
        else:
            lb0 = 0
        pk = (ch, op1.a0)
        if op1.a2 >= 0:
            j = op1.a2 - self._shadow_depth
            lb1 = (self.acts[pk][j] + 1 if j >= 0 else 0) - rel1
        else:
            ps = self.plane.get(pk)
            lb1 = (ps[0] + 1 if ps is not None else 0) - rel1
        t = lb0 if lb0 > lb1 else lb1
        if t < mf0:
            t = mf0
        m1 = mf1 - rel1
        if t < m1:
            t = m1
        limit = t + 200000
        skip = self._skip_full
        st_chd = self.streams.get((ch, d))
        if st_chd is None:
            st_chd = self.streams[(ch, d)] = {}
        n_s = self._n_streams
        single = self._s_single
        while True:
            c0 = f0.get(t, t)
            if c0 in f0:
                c0 = f0[t] = skip(f0, c0)
            t1 = t + rel1
            c1 = f1.get(t1, t1)
            if c1 in f1:
                c1 = f1[t1] = skip(f1, c1)
            b1 = c1 - rel1
            bump = c0 if c0 > b1 else b1
            if bump != t:
                t = bump
                if t > limit:
                    raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
                continue
            k = p0 - d * (t + enter)
            dk = st_chd.get(k)
            if dk is None:
                ss = single[0]
                break
            ss = None
            for s in range(n_s):
                ivs = dk[s]
                if ivs is None:
                    ss = single[s]
                    break
                for a, b in ivs:
                    if not (hi < a or lo > b):
                        break
                else:
                    ss = single[s]
                    break
            if ss is not None:
                break
            t += 1
            if t > limit:
                raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
        v0 = s0.get(t, 0) + 1
        s0[t] = v0
        ps0[3] += 1
        if v0 >= cap0:
            f0[t] = t + 1
            if t == ps0[4]:
                mf = t + 1
                while s0.get(mf, 0) >= cap0:
                    mf += 1
                ps0[4] = mf
        t1 = t + rel1
        v1 = s1.get(t1, 0) + 1
        s1[t1] = v1
        ps1[3] += 1
        if v1 >= cap1:
            f1[t1] = t1 + 1
            if t1 == ps1[4]:
                mf = t1 + 1
                while s1.get(mf, 0) >= cap1:
                    mf += 1
                ps1[4] = mf
        s_id = ss[0]
        if dk is None:
            arr = [None] * n_s
            arr[s_id] = [(lo, hi)]
            st_chd[k] = arr
        else:
            ivs = dk[s_id]
            if ivs is None:
                dk[s_id] = [(lo, hi)]
            else:
                ivs.append((lo, hi))
        op0.dir = d
        op0.streams = ss
        op0.cycle = t
        op1.cycle = t1
        if self._tracked is None or (ch, u0, op0.a1) in self._tracked:
            mk = (ch, u0, op0.a1)
            if t > self.mem_r.get(mk, -1):
                self.mem_r[mk] = t
            if self._iface is not None and mk in self._iface:
                self._ev(("rd", ch, u0, op0.a1), t)
        ps = self.plane.get(pk)
        if ps is None:
            self.plane[pk] = [-1, t1, -1, _INF, t1, _INF]
        else:
            if t1 > ps[1]:
                ps[1] = t1
            if t1 < ps[4]:
                ps[4] = t1
        end0 = t + enter + 1
        end1 = t1 + 1
        end = end0 if end0 > end1 else end1
        if end > self.makespan:
            self.makespan = end

    def _schedule_pair(self, op0, op1):
        """通用 2-op 刚性组快速路径(非 send/recv)。"""
        from .fast_ir import OP_PORTS, OP_VXM
        u0, u1 = op0.unit, op1.unit
        p0, p1 = self._unit_pos(u0), self._unit_pos(u1)
        if p0 == p1:
            raise ScheduleError(f"{op0.name} 与消费者 {op1.name} 在同一位置,stream 无法传递")
        enter = self._lat[op0.kind]
        if p1 > p0:
            d, lo, hi, rel1 = 1, p0 + 1, p1, enter + p1 - p0
        else:
            d, lo, hi, rel1 = -1, p1, p0 - 1, enter + p0 - p1
        w = op0.width
        ch0, ch1 = op0.chip, op1.chip
        pt0, pt1 = OP_PORTS[op0.kind], OP_PORTS[op1.kind]
        k0, k1 = (ch0, u0, pt0), (ch1, u1, pt1)
        ps0, ps1 = self._get_ps(k0), self._get_ps(k1)
        s0, f0, cap0, _, mf0 = ps0
        s1, f1, cap1, _, mf1 = ps1
        n0 = op0.extra.get("alus", 1) if op0.kind == OP_VXM else 1
        n1 = op1.extra.get("alus", 1) if op1.kind == OP_VXM else 1
        if n0 > cap0:
            raise ScheduleError(f"芯片 {ch0} 的 {u0} 在同一拍需要 {n0} 个 {pt0} 口,超过容量 {cap0}")
        if n1 > cap1:
            raise ScheduleError(f"芯片 {ch1} 的 {u1} 在同一拍需要 {n1} 个 {pt1} 口,超过容量 {cap1}")
        lb0 = self.lower_bound(op0)
        lb1 = self.lower_bound(op1) - rel1
        t = lb0 if lb0 > lb1 else lb1
        if t < mf0:
            t = mf0
        m1 = mf1 - rel1
        if t < m1:
            t = m1
        limit = t + 200000
        skip = self._skip_full
        st_chd = self.streams.get((ch0, d))
        if st_chd is None:
            st_chd = self.streams[(ch0, d)] = {}
        n_s = self._n_streams
        single = self._s_single
        while True:
            c0 = skip(f0, t) if t in f0 else t
            while s0.get(c0, 0) + n0 > cap0:
                c0 += 1
                if c0 in f0:
                    c0 = skip(f0, c0)
            t1 = t + rel1
            c1 = skip(f1, t1) if t1 in f1 else t1
            while s1.get(c1, 0) + n1 > cap1:
                c1 += 1
                if c1 in f1:
                    c1 = skip(f1, c1)
            b1 = c1 - rel1
            bump = c0 if c0 > b1 else b1
            if bump != t:
                t = bump
                if t > limit:
                    raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
                continue
            k = p0 - d * (t + enter)
            dk = st_chd.get(k)
            if dk is None:
                ss = single[0] if w == 1 else tuple(range(w))
                break
            if w == 1:
                ss = None
                for s in range(n_s):
                    ivs = dk[s]
                    if ivs is None:
                        ss = single[s]
                        break
                    for a, b in ivs:
                        if not (hi < a or lo > b):
                            break
                    else:
                        ss = single[s]
                        break
            else:
                ss = self._free_streams(ch0, d, k, lo, hi, w, None)
            if ss is not None:
                break
            t += 1
            if t > limit:
                raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {op0.name})")
        v0 = s0.get(t, 0) + n0
        s0[t] = v0
        ps0[3] += n0
        if v0 >= cap0:
            f0[t] = t + 1
            if t == ps0[4]:
                mf = t + 1
                while s0.get(mf, 0) >= cap0:
                    mf += 1
                ps0[4] = mf
        t1 = t + rel1
        v1 = s1.get(t1, 0) + n1
        s1[t1] = v1
        ps1[3] += n1
        if v1 >= cap1:
            f1[t1] = t1 + 1
            if t1 == ps1[4]:
                mf = t1 + 1
                while s1.get(mf, 0) >= cap1:
                    mf += 1
                ps1[4] = mf
        dk = st_chd.get(k)
        if dk is None:
            arr = [None] * n_s
            for s in ss:
                arr[s] = [(lo, hi)]
            st_chd[k] = arr
        else:
            for s in ss:
                ivs = dk[s]
                if ivs is None:
                    dk[s] = [(lo, hi)]
                else:
                    ivs.append((lo, hi))
        op0.dir = d
        op0.streams = ss
        op0.cycle = t
        op1.cycle = t1
        self.commit_state(op0, t)
        self.commit_state(op1, t1)
        end0 = t + enter + 1
        end1 = t1 + 1
        end = end0 if end0 > end1 else end1
        if end > self.makespan:
            self.makespan = end

    def _delta(self, prod, cons, pos):
        from .fast_ir import OP_RECV
        if cons.kind == OP_RECV:
            return self._c2c_hop
        pc, pp = pos[cons], pos[prod]
        if pc == pp:
            raise ScheduleError(f"{prod.name} 与消费者 {cons.name} 在同一位置,stream 无法传递")
        return self._lat[prod.kind] + (pc - pp if pc > pp else pp - pc)

    def _relative_times(self, group):
        pos = {op: self._unit_pos(op.unit) for op in group}
        rel = {group[0]: 0}
        changed = True
        while changed:
            changed = False
            for op in group:
                if op.user0 is None:
                    continue
                ro = rel.get(op)
                us = op.users if op.users is not None else (op.user0,)
                for c in us:
                    dlt = self._delta(op, c, pos)
                    rc = rel.get(c)
                    if ro is not None and rc is None:
                        rel[c] = ro + dlt
                        changed = True
                    elif rc is not None and ro is None:
                        ro = rel[op] = rc - dlt
                        changed = True
                    elif ro is not None and rc is not None and rc - ro != dlt:
                        raise ScheduleError(
                            f"{c.name} 的多个操作数无法同时到达(差 {rc - ro - dlt} 拍),"
                            "需要经 SRAM 中转 —— 尚未实现")
        base = min(rel.values())
        if base:
            return {op: r - base for op, r in rel.items()}, pos
        return rel, pos

    def _value_tracks(self, group, rel, pos):
        from .fast_ir import FLAG_RES
        tracks = []
        lat_map = self._lat
        for op in group:
            if not (op.flags & FLAG_RES):
                continue
            if op.user0 is None:
                raise ScheduleError(f"{op.name} 的结果没有消费者")
            w = op.width
            if w == 0:
                continue
            p = pos[op]
            ch = op.chip
            enter = rel[op] + lat_map[op.kind]
            if op.users is None:
                up = pos[op.user0]
                d = 1 if up > p else -1
                lo, hi = (p + 1, up) if d > 0 else (up, p - 1)
            else:
                us = op.users
                p0 = pos[us[0]]
                d = 1 if p0 > p else -1
                far = p0
                for u in us[1:]:
                    up = pos[u]
                    if (up > p) != (d > 0):
                        raise ScheduleError(f"{op.name} 的消费者分在两侧,需拆成两个值")
                    if d > 0:
                        if up > far:
                            far = up
                    else:
                        if up < far:
                            far = up
                lo, hi = (p + 1, far) if d > 0 else (far, p - 1)
            tracks.append((op, ch, d, p, enter, lo, hi, w))
        return tracks

    def _try_place(self, need_rel, tracks, t0):
        bump = t0
        for (key3, rc), n in need_rel.items():
            c = self._next_free(key3, t0 + rc, n)
            if c != t0 + rc:
                b = c - rc
                if b > bump:
                    bump = b
        if bump != t0:
            return "bump", bump
        assign = {}
        taken = set() if len(tracks) > 1 else None
        for (op, ch, d, p, enter, lo, hi, w) in tracks:
            k = p - d * (t0 + enter)
            ss = self._free_streams(ch, d, k, lo, hi, w, taken)
            if ss is None:
                return "bump", t0 + 1
            if taken is not None:
                for s in ss:
                    taken.add((ch, d, s, k))
            assign[op] = (ch, d, k, lo, hi, ss)
        return "ok", assign

    def schedule_group(self, group):
        from .fast_ir import OP_PORTS, OP_RECV, OP_SEND, OP_VXM
        rel, pos = self._relative_times(group)
        tracks = self._value_tracks(group, rel, pos)
        need_rel = defaultdict(int)
        ports = OP_PORTS
        for op in group:
            k = op.kind
            key3 = (op.chip, op.unit, ports[k])
            dur = self._c2c_ser if (k == OP_SEND or k == OP_RECV) else 1
            cnt = op.extra.get("alus", 1) if k == OP_VXM else 1
            ro = rel[op]
            for dc in range(dur):
                need_rel[(key3, ro + dc)] += cnt
        for (key3, rc), n_ in need_rel.items():
            if n_ > self.cap[key3[2]]:
                raise ScheduleError(f"芯片 {key3[0]} 的 {key3[1]} 在同一拍需要 {n_} 个 {key3[2]} 口,超过容量 {self.cap[key3[2]]}")
        t0 = 0
        for op in group:
            lb = self.lower_bound(op) - rel[op]
            if lb > t0:
                t0 = lb
        t, limit = t0, t0 + 200000
        while True:
            kind, val = self._try_place(need_rel, tracks, t)
            if kind == "ok":
                break
            t = val
            if t > limit:
                raise ScheduleError(f"20 万拍内找不到可行位置(组首指令 {group[0].name})")
        assign = val
        for (key3, rc), n in need_rel.items():
            c = t + rc
            ps = self._get_ps(key3)
            sd, fd, cap = ps[0], ps[1], ps[2]
            v = sd.get(c, 0) + n
            sd[c] = v
            ps[3] += n
            if v >= cap:
                fd[c] = c + 1
                if c == ps[4]:
                    mf = c + 1
                    while sd.get(mf, 0) >= cap:
                        mf += 1
                    ps[4] = mf
        streams = self.streams
        n_s = self._n_streams
        for op, (ch, d, k, lo, hi, ss) in assign.items():
            st_chd = streams.get((ch, d))
            if st_chd is None:
                st_chd = streams[(ch, d)] = {}
            dk = st_chd.get(k)
            if dk is None:
                arr = [None] * n_s
                for s in ss:
                    arr[s] = [(lo, hi)]
                st_chd[k] = arr
            else:
                for s in ss:
                    ivs = dk[s]
                    if ivs is None:
                        dk[s] = [(lo, hi)]
                    else:
                        ivs.append((lo, hi))
            op.dir = d
            op.streams = ss
        lat_map = self._lat
        for op in group:
            c = t + rel[op]
            op.cycle = c
            self.commit_state(op, c)
            end = c + lat_map[op.kind] + 1 if op.width > 0 else c + (self._c2c_ser if (op.kind == OP_SEND or op.kind == OP_RECV) else 1)
            if end > self.makespan:
                self.makespan = end

    def extract_profile(self):
        """直接从调度器内部预约表导出 Profile(免去对百万条指令的二次遍历)。"""
        from operator import itemgetter
        from .stack import Profile
        ports = [(k3, c, n) for k3, ps in self._pstate.items() for c, n in ps[0].items()]
        ports.sort(key=itemgetter(1))
        tracks = []
        t_append = tracks.append
        for (ch, d), by_k in self.streams.items():
            if d > 0:
                for k, dk in by_k.items():
                    for s_id, ivs in enumerate(dk):
                        if ivs is not None:
                            for lo, hi in ivs:
                                enter = lo - 1 - k
                                t_append((ch, 1, s_id, k, lo, hi, enter, enter + hi - lo + 1))
            else:
                for k, dk in by_k.items():
                    for s_id, ivs in enumerate(dk):
                        if ivs is not None:
                            for lo, hi in ivs:
                                enter = k - hi - 1
                                t_append((ch, -1, s_id, k, lo, hi, enter, enter + hi - lo + 1))
        tracks.sort(key=itemgetter(6))
        first = dict(self._first)
        last = dict(self._last)
        for (ch, pl), st in self.plane.items():
            if st[0] >= 0:
                first[("act", ch, pl)] = st[3]
                last[("act", ch, pl)] = st[0]
            if st[1] >= 0:
                first[("inst", ch, pl)] = st[4]
                last[("inst", ch, pl)] = st[1]
            if st[2] >= 0:
                first[("mv", ch, pl)] = st[5]
                last[("mv", ch, pl)] = st[2]
        for (ch, pl, sl), mc in self.macc.items():
            first[("macc", ch, pl, sl)] = mc[1]
            last[("macc", ch, pl, sl)] = mc[0]
        return Profile(ports, tracks, first, last, self.makespan)


def schedule_fast(fp, t: Target, return_profile: bool = False, iface=frozenset()):
    """流式划分刚性组并调度 FastProgram(无 Union-Find 字典、无 xDSL IR),逐拍结果与 schedule_program 完全一致。
    return_profile=True 时同时直接从调度器预约表导出 Profile,省去层模板的二次遍历。"""
    from .fast_ir import FLAG_RES, OP_INSTALL, OP_INSTALL_TILE, OP_READ, OP_RECV, OP_SEND

    ops = fp.ops
    n = len(ops)
    for i, op in enumerate(ops):
        op.vid = i
    visited = bytearray(n)
    s = _FastScheduler(t, fp.written_addrs, track_profile=return_profile, iface=iface)
    n_groups = 0
    n_instr = 0
    for idx, op in enumerate(ops):
        if visited[idx]:
            continue
        visited[idx] = 1
        if op.kind == OP_INSTALL_TILE:
            n_r = op.a1
            n_groups += n_r
            n_instr += 2 * n_r
            s._schedule_install_tile(op)
            continue
        n_groups += 1
        if not op.ins:
            if not (op.flags & FLAG_RES):
                n_instr += 1
                s._schedule_single(op)
                continue
            if op.users is None and op.user0 is not None:
                u = op.user0
                if (len(u.ins) == 1 and not (u.flags & FLAG_RES)
                        and op.kind != OP_SEND and u.kind != OP_SEND and u.kind != OP_RECV):
                    visited[u.vid] = 1
                    n_instr += 2
                    if op.kind == OP_READ and u.kind == OP_INSTALL:
                        s._schedule_read_install(op, u)
                    else:
                        s._schedule_pair(op, u)
                    continue
        comp = [op]
        qi = 0
        while qi < len(comp):
            cur = comp[qi]
            qi += 1
            for p in cur.ins:
                pi = p.vid
                if not visited[pi]:
                    visited[pi] = 1
                    comp.append(p)
            if cur.users is not None:
                for u in cur.users:
                    ui = u.vid
                    if not visited[ui]:
                        visited[ui] = 1
                        comp.append(u)
            elif cur.user0 is not None:
                ui = cur.user0.vid
                if not visited[ui]:
                    visited[ui] = 1
                    comp.append(cur.user0)
        if len(comp) > 1:
            comp.sort(key=_op_vid)
        n_instr += len(comp)
        s.schedule_group(comp)
    fp.makespan = s.makespan
    fp.n_instr = n_instr
    busy = {k3: ps[3] for k3, ps in s._pstate.items() if ps[3]}
    stats = ScheduleStats(s.makespan, n_instr, n_groups, busy)
    if return_profile:
        return stats, s.extract_profile()
    return stats
