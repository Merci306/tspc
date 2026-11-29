"""层模板复用:重复的 decoder 层只降级 + 调度一次,其余各层由编译期的“链接器”盖章生成
(借鉴 torch_tpu:重复的层只编译一次,按结构指纹复用)。

静态数据流芯片上每层的指令流都不一样(权重地址、标量立即数都写死在指令里),所以复用发生在编译期:
最终的二进制仍是完全展开的指令表,模拟器照常逐条检查所有时序承诺。

  1. 分层:参数名以 L<层号> 结尾的是该层的参数;只用到全局权重(末层 norm、lm_head)的算子及其下游属于 head
  2. 结构检查:各层与第 0 层逐节点比较 —— 算子种类、类型、层内数据流、非标量属性都必须相同;
     允许不同的只有标量(重量化 scale、残差系数、LUT 表、注意力 scale、eps),按节点号逐层替换立即数
  3. 第 0 层降级 + 调度一次得到模板;head 单独编译一次
  4. 地址:每层一个帧。层间传递的值(残差流,carry)的出口放在“入口地址 + 帧大小”,
     正好是下一层读入口的地方 —— 层与层之间不需要任何搬运
  5. 段级调度:每段(一层 / head)作为整体,找最早的起始周期,使它与已放置的段在端口、stream 对角线、
     MXM plane / 累加器、VXM slot、索引寄存器、转置器、接口地址上都不冲突 —— 相邻层可以重叠执行
"""
import re
import time
from collections import defaultdict
from dataclasses import dataclass

from xdsl.ir import BlockArgument

from .lowering import Segment, _Lowerer, collect_nodes, mm_w, mm_x, weight_operands
from .scheduler import _VACC_FNS, ScheduleStats, schedule_program
from .sim import Binary, Instr, _pyval, emit
from .target import Target

_PL = re.compile(r"^(.*)L(\d+)$")
HEAD = 1 << 30

# 允许逐层不同的标量属性:节点种类 -> {指令的 fn: {指令参数: 节点属性}}
PATCH = {
    "matmul": {"requant": {"scale": "scale"}, "requant_relu": {"scale": "scale"}},
    "add": {"add2": {"scale": "scale_a", "scale_b": "scale_b"}},
    "mul": {"mul2": {"scale": "scale"}},
    "lut": {"lut": {"table": "table"}},
    "norm": {"rms": {"scale": "scale_in", "scale_b": "eps"}, "rmsmul": {"scale": "scale_out"}},
    "attn": {"smax": {"scale": "scale_qk"}, "sexp": {"scale": "scale_qk"}, "anorm": {"scale": "scale_out"}},
    "sattn": {"smax": {"scale": "scale_qk"}, "sexp": {"scale": "scale_qk"}, "anorm": {"scale": "scale_out"}},
    "moe": {"route": {"scale": "scale_gate"}, "requant": {"scale": "scale1"}, "requant_relu": {"scale": "scale1"},
            "gout": {"scale": "scale2"}},
}
PATCHABLE = {k: {a for m in v.values() for a in m.values()} for k, v in PATCH.items()}

# 段 B 放在已放置的段 A 之后时,B 的某类资源首次使用必须晚于 A 的哪些资源的最后一次使用
_AFTER = {"inst": ("act",), "act": ("inst", "mv"), "macc": ("macc",), "vslot": ("vslot",), "reg": ("reg",),
          "tr": ("tr",), "rd": ("wr",), "wr": ("rd", "wr")}


class NotStackable(Exception):
    """程序不符合“若干个结构相同的层 + head”的形状,回退到整体编译。"""


def node_values(n):
    if n.kind == "matmul":
        return [mm_x(n.mm)] + mm_w(n.mm) + [v for v in (n.bias, n.scales) if v is not None]
    return list(n.op.operands)


def _instr_fn(ins):
    return "route" if ins.op == "tsp.route" else ins.args.get("fn")


# ============================ 1~2. 分层 + 结构检查 ============================
@dataclass
class Plan:
    f: object
    layers: list          # 每层的节点列表(程序顺序)
    head: list
    names: dict           # 参数 -> 名字
    name_map: list        # 每层:模板参数名 -> 该层参数名
    carry: dict           # 模板的出口值 -> 入口值(函数参数)
    out_map: list         # 每层:模板输出名 -> 该层输出名
    t_outputs: dict       # 模板值 -> 输出名
    h_outputs: dict       # head 值 -> 输出名
    h_inputs: dict        # head 用到的末层值 -> 对应的模板值


def plan(f) -> Plan:
    nodes, rets = collect_nodes(f)
    args = list(f.body.block.args)
    names = {a: (a.name_hint or f"arg{i}") for i, a in enumerate(args)}
    per_layer = {a: (m.group(1), int(m.group(2))) for a in args if (m := _PL.match(names[a]))}
    prod = {n.res: n for n in nodes}
    for n in nodes:
        for v in getattr(n, "extra", ()):
            prod[v] = n
    layer = {}
    for n in nodes:
        vals = node_values(n)
        ls = {per_layer[v][1] for v in vals if v in per_layer}
        srcs = [layer[prod[v]] for v in vals if v in prod]
        if len(ls) > 1:
            raise NotStackable("一个算子用到了不同层的参数")
        if HEAD in srcs:
            layer[n] = HEAD
        elif ls:
            layer[n] = ls.pop()
        elif any(isinstance(v, BlockArgument) for v in weight_operands(n)):
            layer[n] = HEAD                      # 用到全局权重:末层 norm、lm_head ……
        else:
            layer[n] = max(srcs, default=-1)
    ids = sorted({l for l in layer.values() if l != HEAD})
    if any(l < 0 for l in ids):
        raise NotStackable("第一层之前还有算子")
    L = len(ids)
    if L < 2 or ids != list(range(L)):
        raise NotStackable("少于两层,或层号不连续")
    by = [[n for n in nodes if layer[n] == l] for l in range(L)]
    head = [n for n in nodes if layer[n] == HEAD]
    idx = {n: i for l in range(L) for i, n in enumerate(by[l])}

    def cls(v, l):
        if v in per_layer:
            return ("pl", per_layer[v][0]) if per_layer[v][1] == l else ("bad",)
        if isinstance(v, BlockArgument):
            return ("arg", v)
        p = prod[v]
        if layer[p] == l:
            return ("loc", idx[p])
        if layer[p] == l - 1:
            return ("carry", idx[p])
        return ("bad",)

    name_map = [{} for _ in range(L)]
    carry_idx, shared_later = {}, set()
    for l in range(L):
        if len(by[l]) != len(by[0]):
            raise NotStackable(f"第 {l} 层的算子数与第 0 层不同")
        for i, (a, b) in enumerate(zip(by[0], by[l])):
            if a.kind != b.kind or a.op.name != b.op.name:
                raise NotStackable(f"第 {l} 层第 {i} 个算子种类不同")
            va, vb = node_values(a), node_values(b)
            if [v.type for v in va] != [v.type for v in vb] or a.res.type != b.res.type:
                raise NotStackable(f"第 {l} 层第 {i} 个算子的类型不同")
            pa = PATCHABLE.get(a.kind, set())
            if ({k: v for k, v in a.op.properties.items() if k not in pa}
                    != {k: v for k, v in b.op.properties.items() if k not in pa}):
                raise NotStackable(f"第 {l} 层第 {i} 个算子有非标量属性不同")
            for x, y in zip(va, vb):
                cx, cy = cls(x, 0), cls(y, l)
                if "bad" in (cx[0], cy[0]):
                    raise NotStackable(f"第 {l} 层第 {i} 个算子的操作数跨了不止一层")
                if cx == cy:
                    if cx[0] == "pl":
                        if name_map[l].setdefault(names[x], names[y]) != names[y]:
                            raise NotStackable("参数对应关系不一致")
                    elif cx[0] == "arg" and l > 0:
                        shared_later.add(x)
                    continue
                if cx[0] == "arg" and cy[0] == "carry":
                    if carry_idx.setdefault(x, cy[1]) != cy[1]:
                        raise NotStackable("层间传递的值对应关系不一致")
                    continue
                raise NotStackable(f"第 {l} 层第 {i} 个算子的数据流与第 0 层不同")
    if shared_later & set(carry_idx) or len(set(carry_idx.values())) != len(carry_idx):
        raise NotStackable("层入口参数的用法不一致")

    # 返回值:每层返回的节点号必须相同
    rname = {}
    for i, r in enumerate(rets):
        rname.setdefault(r, "out" if i == 0 else f"out{i}")
    ret_idx, h_outputs = [{} for _ in range(L)], {}
    for r, nm in rname.items():
        p = prod[r]
        if layer[p] == HEAD:
            h_outputs[r] = nm
        else:
            k = 0 if r is p.res else 1 + p.extra.index(r)       # 节点的第几个结果
            ret_idx[layer[p]][(idx[p], k)] = nm
    if any(set(ri) != set(ret_idx[0]) for ri in ret_idx):
        raise NotStackable("各层返回的值不对应")
    out_map = [{ret_idx[0][j]: nm for j, nm in ri.items()} for ri in ret_idx]
    t_outputs = {(by[0][j].res if k == 0 else by[0][j].extra[k - 1]): nm for (j, k), nm in ret_idx[0].items()}

    # head 只能读末层的值(和函数参数)
    h_inputs, hset = {}, set(head)
    for n in head:
        for v in n.ins:
            if v in prod and prod[v] not in hset:
                if layer[prod[v]] != L - 1:
                    raise NotStackable("head 读了非末层的值")
                h_inputs[v] = by[0][idx[prod[v]]].res
    carry = {by[0][j].res: x for x, j in carry_idx.items()}
    return Plan(f, by, head, names, name_map, carry, out_map, t_outputs, h_outputs, h_inputs)


# ============================ 段的资源画像 ============================
@dataclass
class Profile:
    ports: list           # [((chip, unit, port), 相对周期, 条数)],按周期排序
    tracks: list          # [(chip, dir, stream, k, lo, hi, t_lo, t_hi)],按 t_lo 排序
    first: dict           # 资源 -> 首次使用的相对周期
    last: dict            # 资源 -> 最后一次使用的相对周期
    makespan: int


def profile(binary: Binary, t: Target, iface=frozenset()) -> Profile:
    """从一段已调度的指令表统计资源占用。iface:需要跟踪读写顺序的接口地址 (chip, slice, addr)。"""
    lat = {"tsp.read": t.lat_mem_read, "tsp.read_ind": t.lat_mem_read, "tsp.matvec_out": t.lat_mxm,
           "tsp.vxm": t.lat_vxm, "tsp.recv": t.lat_recv, "tsp.temit": t.lat_sxm, "tsp.perm": t.lat_sxm}
    ports = defaultdict(int)
    first, last = {}, {}
    prods, far = {}, {}
    end = 0

    def ev(key, c):
        if key not in first or c < first[key]:
            first[key] = c
        if c > last.get(key, -1):
            last[key] = c

    for ins in binary.instrs:
        c, ch, a, op = ins.cycle, ins.chip, ins.args, ins.op
        dur = t.c2c_ser if ins.port in ("tx", "rx") else 1
        inc = a.get("alus", 1) if op == "tsp.vxm" else 1
        for dc in range(dur):
            ports[((ch, ins.unit, ins.port), c + dc)] += inc
        if op in ("tsp.install", "tsp.install4"):
            ev(("inst", ch, a["plane"]), c)
        elif op == "tsp.activate":
            ev(("act", ch, a["plane"]), c)
        elif op in ("tsp.matvec", "tsp.matvec_out"):
            ev(("mv", ch, a["plane"]), c)
            ev(("macc", ch, a["plane"], a["slot"]), c)
        elif op == "tsp.vxm":
            if a["fn"] in _VACC_FNS:
                ev(("vslot", ch, a["slot"]), c)
            if a["fn"] == "gacc":
                ev(("reg", ch, a["reg"]), c)
        elif op == "tsp.route":
            for j in range(a["k"]):
                ev(("reg", ch, (a["reg0"] + j) % t.n_idx_regs), c)
            if "slot" in a:
                ev(("vslot", ch, a["slot"]), c)
        elif op == "tsp.read_ind":
            ev(("reg", ch, a["reg"]), c)
        elif op in ("tsp.tload", "tsp.temit"):
            ev(("tr", ch, a["unit"]), c)
        elif op in ("tsp.read", "tsp.write") and (ch, a["slice"], a["addr"]) in iface:
            ev(("rd" if op == "tsp.read" else "wr", ch, a["slice"], a["addr"]), c)
        pos = t.unit_pos(ins.unit)
        for vid, d, _ in ins.ins:
            f = far.get(vid, pos)
            far[vid] = max(f, pos) if d > 0 else min(f, pos)
        done = c + dur
        if ins.out is not None:
            vid, d, ss = ins.out
            prods[vid] = (ch, d, ss, pos, c + lat[op])
            done = c + lat[op] + 1
        end = max(end, done)
    tracks = []
    for vid, (ch, d, ss, p, enter) in prods.items():
        f = far[vid]
        lo, hi = (p + 1, f) if d > 0 else (f, p - 1)
        for s in ss:
            tracks.append((ch, d, s, p - d * enter, lo, hi, enter, enter + hi - lo + 1))
    tracks.sort(key=lambda x: x[6])
    plist = sorted(((k3, c, n) for (k3, c), n in ports.items()), key=lambda x: x[1])
    return Profile(plist, tracks, first, last, end)


def _shift_mem(prof: Profile, off: dict) -> Profile:
    """把画像里的接口地址按帧平移(off: (chip, slice) -> 地址偏移)。"""
    def mv(d):
        return {(k[0], k[1], k[2], k[3] + off.get((k[1], k[2]), 0)) if k[0] in ("rd", "wr") else k: v
                for k, v in d.items()}
    return Profile(prof.ports, prof.tracks, mv(prof.first), mv(prof.last), prof.makespan)


# ============================ 5. 段级调度 ============================
class Image:
    """已放置的各段的资源占用(绝对周期)。"""

    def __init__(self, t: Target):
        self.cap = t.port_capacity()
        self.slots = {}
        self.port_end = -1
        self.streams = defaultdict(list)
        self.track_end = -1
        self.last = {}
        self.makespan = 0

    def lower_bound(self, prof):
        lb = 0
        for key, f in prof.first.items():
            for k2 in _AFTER.get(key[0], ()):
                la = self.last.get((k2,) + key[1:])
                if la is not None:
                    lb = max(lb, la - f + 1)
        return lb

    def _port_bump(self, prof, d):
        bump = d
        for key3, c, n in prof.ports:
            if d + c > self.port_end:
                break
            x, cap = d + c, self.cap[key3[2]]
            while self.slots.get((key3, x), 0) + n > cap:
                x += 1
            if x != d + c:
                bump = max(bump, x - c)
        return bump

    def _stream_conflict(self, prof, d):
        for ch, dd, s, k, lo, hi, t0, _ in prof.tracks:
            if d + t0 > self.track_end:
                break
            for a, b in self.streams.get((ch, dd, s, k - dd * d), ()):
                if not (hi < a or lo > b):
                    return True
        return False

    def place(self, prof) -> int:
        d = self.lower_bound(prof)
        while True:
            nd = self._port_bump(prof, d)
            if nd != d:
                d = nd
            elif self._stream_conflict(prof, d):
                d += 1
            else:
                return d

    def commit(self, prof, d):
        for key3, c, n in prof.ports:
            k = (key3, c + d)
            self.slots[k] = self.slots.get(k, 0) + n
        if prof.ports:
            self.port_end = max(self.port_end, d + prof.ports[-1][1])
        for ch, dd, s, k, lo, hi, _, t1 in prof.tracks:
            self.streams[(ch, dd, s, k - dd * d)].append((lo, hi))
            self.track_end = max(self.track_end, d + t1)
        for key, c in prof.last.items():
            if c + d > self.last.get(key, -1):
                self.last[key] = c + d
        self.makespan = max(self.makespan, d + prof.makespan)


# ============================ 主流程 ============================
def _nvids(binary):
    m = -1
    for ins in binary.instrs:
        for v, _, _ in ins.ins:
            m = max(m, v)
        if ins.out is not None:
            m = max(m, ins.out[0])
        for v in (ins.link_in, ins.link_out):
            if v is not None:
                m = max(m, v)
    return m + 1


def _patch_table(p: Plan, bin_t: Binary):
    """每层每条带来源号的指令要替换的立即数:{层: {(节点号, fn): {参数: 值}}};同时用模板校验对照表。"""
    used = {(ins.src, _instr_fn(ins)) for ins in bin_t.instrs if ins.src is not None}
    for ins in bin_t.instrs:
        if ins.src is None:
            continue
        n0 = p.layers[0][ins.src]
        for arg, attr in PATCH.get(n0.kind, {}).get(_instr_fn(ins), {}).items():
            if attr in n0.op.properties and ins.args.get(arg) != _pyval(n0.op.properties[attr]):
                raise AssertionError(f"层模板:{n0.kind} 的 {attr} 与指令参数 {arg} 对不上(PATCH 表需更新)")
    table = []
    for nodes in p.layers:
        tb = {}
        for i, fn in used:
            n = nodes[i]
            m = {arg: _pyval(n.op.properties[attr]) for arg, attr in PATCH.get(n.kind, {}).get(fn, {}).items()
                 if attr in n.op.properties}
            if m:
                tb[(i, fn)] = m
        table.append(tb)
    return table


def compile_stacked(text: str, target: Target = Target(), n_chips: int = 1, tp: int = 1):
    """层模板复用编译。不适用时抛 NotStackable(由调用方回退到整体编译)。"""
    from .driver import Compiled, parse
    if n_chips != tp:
        raise NotStackable("层模板复用目前只支持单个流水线 stage(n_chips == tp)")
    t0 = time.time()
    module = parse(text)
    f = next(iter(module.ops))
    p = plan(f)
    L = len(p.layers)
    V = target.vl

    # head 需要末层把它的输入放在哪些 (chip, side)
    head_needs = {}
    if p.head:
        hl = _Lowerer(target, n_chips, tp)
        hl.run(f, Segment(ops={n.op for n in p.head}, outputs=p.h_outputs, needs_only=True))
        head_needs = {p.h_inputs[v]: dict(hl.acts[v].needs) for v in p.h_inputs}

    # 3. 模板 = 第 0 层
    tl = _Lowerer(target, n_chips, tp)
    tl.tag_src = True
    prog_t = tl.run(f, Segment(ops={n.op for n in p.layers[0]}, outputs=p.t_outputs, carry=p.carry,
                               extra_needs=head_needs))
    U = {k: n for k, n in tl.alloc.next.items() if n}               # 帧大小
    sched_t = schedule_program(prog_t, target)
    bin_t = emit(prog_t)
    t_tmpl = time.time() - t0

    # head:输入钉在末层写出的位置(模板位置 + (L-1) 帧),分配从所有帧之后开始
    def shift(loc, c, k):
        s, a = loc
        return s, a + k * U.get((c, s), 0)
    pins, top = {}, {cs: L * n for cs, n in U.items()}
    for hv, tv in p.h_inputs.items():
        pins[hv] = {key: shift(loc, key[0], L - 1) for key, loc in tl.acts[tv].loc.items()}
        for key, (s, a) in pins[hv].items():
            top[(key[0], s)] = max(top.get((key[0], s), 0), a + 1)
    bin_h, sched_h = None, None
    if p.head:
        hl = _Lowerer(target, n_chips, tp)
        prog_h = hl.run(f, Segment(ops={n.op for n in p.head}, outputs=p.h_outputs, pins=pins, base=dict(top)))
        sched_h = schedule_program(prog_h, target)
        bin_h = emit(prog_h)
        for cs, n in hl.alloc.next.items():
            top[cs] = max(top.get(cs, 0), n)
    for (c, s), n in top.items():
        if n > target.mem_words:
            raise NotStackable(f"芯片 {c} 的 slice {s} 放不下 {L} 层(需要 {n} 个地址)")

    # 接口地址:层入口、层出口、head 读的末层值(模板内的帧内地址)
    iface = set()
    for tv in list(p.carry) + list(p.carry.values()) + list(p.h_inputs.values()):
        for key, (s, a) in tl.acts[tv].loc.items():
            iface.add((key[0], s, a))
    prof_t = profile(bin_t, target, frozenset(iface))

    # 5. 段级调度
    img, offs = Image(target), []
    for l in range(L):
        pr = _shift_mem(prof_t, {cs: l * n for cs, n in U.items()})
        d = img.place(pr)
        img.commit(pr, d)
        offs.append(d)
    dh = None
    if bin_h is not None:
        hif = frozenset((key[0], s, a) for locs in pins.values() for key, (s, a) in locs.items())
        prof_h = profile(bin_h, target, hif)
        dh = img.place(prof_h)
        img.commit(prof_h, dh)

    # 4. 盖章:平移地址、换名、换立即数、平移 vid
    patches = _patch_table(p, bin_t)
    carry_names = {p.names[x] for x in p.carry.values()}
    nv = _nvids(bin_t)
    instrs, preloads, outputs = [], [], []
    for l, d in enumerate(offs):
        vo, tb = l * nv, patches[l]
        for ins in bin_t.instrs:
            a = ins.args
            if l and ins.op in ("tsp.read", "tsp.write"):
                a = dict(a, addr=a["addr"] + l * U[(ins.chip, a["slice"])])
            elif l and ins.op == "tsp.read_ind":
                a = dict(a, base=a["base"] + l * U[(ins.chip, a["slice"])])
            if ins.src is not None:
                m = tb.get((ins.src, _instr_fn(ins)))
                if m:
                    a = dict(a, **m)
            instrs.append(Instr(ins.cycle + d, ins.chip, ins.unit, ins.port, ins.op, a,
                                [(v + vo, dd, ss) for v, dd, ss in ins.ins],
                                None if ins.out is None else (ins.out[0] + vo,) + tuple(ins.out[1:]),
                                None if ins.link_in is None else ins.link_in + vo,
                                None if ins.link_out is None else ins.link_out + vo))
        nm = p.name_map[l]
        for (c, s, a, name, index, byte, xform) in bin_t.preloads:
            if l and name in carry_names:
                continue                     # 入口由上一层写入
            preloads.append((c, s, a + l * U.get((c, s), 0), nm.get(name, name), index, byte, xform))
        for (c, s, a, name, index, shape, byte) in bin_t.outputs:
            outputs.append((c, s, a + l * U.get((c, s), 0), p.out_map[l][name], index, shape, byte))
    if bin_h is not None:
        vo = L * nv
        for ins in bin_h.instrs:
            instrs.append(Instr(ins.cycle + dh, ins.chip, ins.unit, ins.port, ins.op, ins.args,
                                [(v + vo, dd, ss) for v, dd, ss in ins.ins],
                                None if ins.out is None else (ins.out[0] + vo,) + tuple(ins.out[1:]),
                                None if ins.link_in is None else ins.link_in + vo,
                                None if ins.link_out is None else ins.link_out + vo))
        preloads += bin_h.preloads
        outputs += bin_h.outputs
    instrs.sort(key=lambda i: i.cycle)

    busy = defaultdict(int)
    for k, v in sched_t.busy.items():
        busy[k] += v * L
    if sched_h is not None:
        for k, v in sched_h.busy.items():
            busy[k] += v
    stats = ScheduleStats(img.makespan, len(instrs),
                          sched_t.n_groups * L + (sched_h.n_groups if sched_h else 0), dict(busy))
    info = {"layers": L, "offsets": offs, "head_offset": dh, "layer_cycles": prof_t.makespan,
            "template_instr": len(bin_t.instrs), "head_instr": len(bin_h.instrs) if bin_h else 0,
            "template_s": t_tmpl, "total_s": time.time() - t0}
    return Compiled(target, None, None, stats, Binary(instrs, preloads, outputs), n_chips,
                    sum(top.values()) * V, info=info)
