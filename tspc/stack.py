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

from .fast_ir import emit_fast
from .lowering import Segment, _Lowerer, collect_nodes, mm_w, mm_x, weight_operands
from .scheduler import _VACC_FNS, ScheduleStats, schedule_fast
from .sim import Binary, Instr, _pyval
from .target import Target

_PL = re.compile(r"^(.*)L(\d+)$")
HEAD = 1 << 30

# 允许逐层不同的标量属性:节点种类 -> {指令的 fn: {指令参数: 节点属性}}
PATCH = {
    "matmul": {"requant": {"scale": "scale"}, "requant_relu": {"scale": "scale"}, "requant_r": {"scale": "scale"},
               "requant_r_relu": {"scale": "scale"}, "prq": {"scale": "scale"}, "kstore": {"scale": "scale"},
               "prq_relu": {"scale": "scale"}},
    "add": {"add2": {"scale": "scale_a", "scale_b": "scale_b"}},
    "mul": {"mul2": {"scale": "scale"}},
    "lut": {"lut": {"table": "table"}},
    "rmsr": {"rms": {"scale": "scale_in", "scale_b": "eps"}},
    "norm": {"rms": {"scale": "scale_in", "scale_b": "eps"}, "rmsmul": {"scale": "scale_out"},
             "lnst": {"scale": "scale_in", "scale_b": "eps"}, "lnmul": {"scale": "scale_out", "scale_b": "scale_b"}},
    "attn": {"smax": {"scale": "scale_qk"}, "sexp": {"scale": "scale_qk"}, "anorm": {"scale": "scale_out"}},
    "sattn": {"smax": {"scale": "scale_qk"}, "sexp": {"scale": "scale_qk"}, "anorm": {"scale": "scale_out"}},
    "moe": {"route": {"scale": "scale_gate"}, "requant": {"scale": "scale1"}, "requant_relu": {"scale": "scale1"},
            "gout": {"scale": "scale2"}},
    "egate": {"gate": {"scale": "scale"}, "gmul": {"scale": "scale_out"}},
}
PATCHABLE = {k: {a for m in v.values() for a in m.values()} for k, v in PATCH.items()}


def _gdn_sc(op):
    s = [float(x) for x in op.scales.get_values()]           # s_q, s_k, s_v, s_a, s_b, s_z, s_w, s_o, s_out, eps
    return s, float(op.dk.value.data), float(op.dv.value.data)


# 标量分散在几条指令的 fs 数组里的节点:用函数从节点属性算出各条指令的参数(与降级时的写法一致)
PATCH_FN = {
    "gdn": {"gdn_acc": lambda op: {"fs": [_gdn_sc(op)[0][1], _gdn_sc(op)[0][0]]},
            "gdn_gate": lambda op: {"fs": _gdn_sc(op)[0][3:5]},
            "gdn_mix": lambda op: {"fs": [_gdn_sc(op)[0][2], _gdn_sc(op)[1]]},
            "gdn_sq": lambda op: {"fs": [_gdn_sc(op)[0][7]]},
            "gdn_norm": lambda op: {"fs": [_gdn_sc(op)[0][i] for i in (7, 9)] + [_gdn_sc(op)[2]]
                                    + [_gdn_sc(op)[0][i] for i in (5, 6, 8)]},
            "gdn_upd": lambda op: {"fs": [_gdn_sc(op)[0][1]]}},
    "conv": {fn: lambda op: {"fs": [op.scale_x.value.data, op.scale_w.value.data, op.scale_out.value.data,
                                    1.0 if op.silu is not None else 0.0]} for fn in ("conv", "cacc", "cfin")},
}
def _fused_add_args(op):
    """残差加融进前面矩阵乘的输出:这条指令的各个标量 —— 加法的两个系数、哪个操作数是矩阵乘、relu、是否乘 r,
    以及矩阵乘重量化的 scale(经加法的操作数找到那个重量化)。"""
    from .dialect import RequantOp, RequantPcOp, RequantROp
    rq_types = (RequantOp, RequantPcOp, RequantROp)
    first = isinstance(op.a.owner, rq_types)
    rq = (op.a if first else op.b).owner
    out = {"fs": [op.scale_a.value.data, op.scale_b.value.data, float(first), float(rq.relu is not None),
                  float(isinstance(rq, RequantROp))]}
    sc = getattr(rq, "scale", None)
    if sc is not None:
        out["scale"] = sc.value.data
    return out


PATCH_FN["add"] = {fn: _fused_add_args for fn in ("rqadd", "koadd", "pqadd")}
PATCHABLE.update({"gdn": {"scales"}, "conv": {"scale_x", "scale_w", "scale_out"}})


def _patch_values(node, fn) -> dict:
    """节点 node 产生的 fn 指令上,随层变化的立即数:{参数: 值}。"""
    f = PATCH_FN.get(node.kind, {}).get(fn)
    if f is not None:
        return f(node.op)
    return {arg: _pyval(node.op.properties[attr]) for arg, attr in PATCH.get(node.kind, {}).get(fn, {}).items()
            if attr in node.op.properties}

# 段 B 放在已放置的段 A 之后时,B 的某类资源首次使用必须晚于 A 的哪些资源的最后一次使用
_AFTER = {"inst": ("act",), "act": ("inst", "mv"), "macc": ("macc",), "vslot": ("vslot",), "reg": ("reg",),
          "tr": ("tr",), "rd": ("wr",), "wr": ("rd", "wr")}


class NotStackable(Exception):
    """程序不符合“若干个结构相同的层 + head”的形状,回退到整体编译。"""


def node_values(n):
    if n.kind == "matmul":
        return [mm_x(n.mm)] + mm_w(n.mm) + [v for v in (n.bias, n.scales, getattr(n, "rr", None)) if v is not None]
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
    period: int = 1       # 模板包含几个原始层(混合层型时 > 1)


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
    for n in nodes:                              # rms_r(norm 融进矩阵乘)属于用它的矩阵乘所在的层
        if n.kind == "rmsr":
            user = next((m for m in nodes if getattr(m, "rr", None) is n.res), None)
            if user is not None:
                layer[n] = layer[user]
    ids = sorted({l for l in layer.values() if l != HEAD})
    if any(l < 0 for l in ids):
        raise NotStackable("第一层之前还有算子")
    L0 = len(ids)
    if L0 < 2 or ids != list(range(L0)):
        raise NotStackable("少于两层,或层号不连续")
    # 各层结构不全相同时(如 3 层 GDN + 1 层注意力),找最小的周期 P:每 P 层合成一个“超级层”当模板
    err = None
    for P in [p for p in range(1, L0 // 2 + 1) if L0 % p == 0]:
        try:
            return _plan_period(f, nodes, rets, names, per_layer, prod, layer, L0, P)
        except NotStackable as e:
            err = err or e
    raise err or NotStackable("找不到重复的层结构")


def _plan_period(f, nodes, rets, names, raw_per_layer, prod, raw_layer, L0, P) -> "Plan":
    per_layer = {a: (base, l // P) for a, (base, l) in raw_per_layer.items()}
    layer = {n: (l if l == HEAD else l // P) for n, l in raw_layer.items()}
    L = L0 // P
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
    return Plan(f, by, head, names, name_map, carry, out_map, t_outputs, h_outputs, h_inputs, P)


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
            if a["fn"] in _VACC_FNS and "slot" in a:
                ev(("vslot", ch, a["slot"]), c)
            if "rslot" in a:
                ev(("vslot", ch, a["rslot"]), c)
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


def profile_fast(fp, t: Target, iface=frozenset()) -> Profile:
    """直接从已调度的 FastProgram 统计资源画像(无需构造 Binary / Instr,与 profile() 完全等价)。"""
    from .fast_ir import (
        OP_ACTIVATE, OP_INSTALL, OP_INSTALL4, OP_MATVEC, OP_MATVEC_OUT, OP_PORTS, OP_READ, OP_READ_IND,
        OP_RECV, OP_ROUTE, OP_SEND, OP_TEMIT, OP_TLOAD, OP_VXM, OP_WRITE,
    )
    lat = (
        t.lat_mem_read, t.lat_mem_read, 0, 0, 0, 0,
        0, t.lat_mxm, t.lat_vxm, 0, 0, t.lat_sxm, t.lat_sxm, 0, t.lat_recv,
    )
    ports = defaultdict(int)
    first, last = {}, {}
    tracks = []
    pos_cache = {}
    end = 0
    c2c_ser = t.c2c_ser
    n_idx_regs = t.n_idx_regs
    op_ports = OP_PORTS

    def ev(key, c):
        f_ = first.get(key)
        if f_ is None or c < f_:
            first[key] = c
        if c > last.get(key, -1):
            last[key] = c

    def pos_of(u):
        p = pos_cache.get(u)
        if p is None:
            p = pos_cache[u] = t.unit_pos(u)
        return p

    for op in fp.ops:
        c = op.cycle
        ch = op.chip
        k = op.kind
        u = op.unit
        pt = op_ports[k]
        dur = c2c_ser if (k == OP_SEND or k == OP_RECV) else 1
        inc = op.extra.get("alus", 1) if k == OP_VXM else 1
        if dur == 1:
            ports[((ch, u, pt), c)] += inc
        else:
            for dc in range(dur):
                ports[((ch, u, pt), c + dc)] += inc
        if k == OP_INSTALL or k == OP_INSTALL4:
            ev(("inst", ch, op.a0), c)
        elif k == OP_ACTIVATE:
            ev(("act", ch, op.a0), c)
        elif k == OP_MATVEC or k == OP_MATVEC_OUT:
            ev(("mv", ch, op.a0), c)
            ev(("macc", ch, op.a0, op.a1), c)
        elif k == OP_VXM:
            if op.a0 in _VACC_FNS and op.a1 >= 0:
                ev(("vslot", ch, op.a1), c)
            if op.a2 >= 0:
                ev(("vslot", ch, op.a2), c)
            if op.a0 == "gacc":
                ev(("reg", ch, op.extra["reg"]), c)
        elif k == OP_ROUTE:
            r0, kk = op.a0, op.a1
            for j in range(kk):
                ev(("reg", ch, (r0 + j) % n_idx_regs), c)
            if op.a2 >= 0:
                ev(("vslot", ch, op.a2), c)
        elif k == OP_READ_IND:
            ev(("reg", ch, op.a1), c)
        elif k == OP_TLOAD or k == OP_TEMIT:
            ev(("tr", ch, op.a0), c)
        elif (k == OP_READ or k == OP_WRITE) and iface and (ch, op.a0, op.a1) in iface:
            ev(("rd" if k == OP_READ else "wr", ch, op.a0, op.a1), c)
        if op.width > 0:
            p = pos_of(u)
            d = op.dir
            enter = c + lat[k]
            if op.users is None:
                far = pos_of(op.user0.unit)
            elif d > 0:
                far = max(pos_of(uu.unit) for uu in op.users)
            else:
                far = min(pos_of(uu.unit) for uu in op.users)
            lo, hi = (p + 1, far) if d > 0 else (far, p - 1)
            k_diag = p - d * enter
            t_hi = enter + hi - lo + 1
            for s in op.streams:
                tracks.append((ch, d, s, k_diag, lo, hi, enter, t_hi))
            done = enter + 1
        else:
            done = c + dur
        if done > end:
            end = done
    tracks.sort(key=lambda x: x[6])
    plist = sorted(((k3, c, n) for (k3, c), n in ports.items()), key=lambda x: x[1])
    return Profile(plist, tracks, first, last, end)


# ============================ 5. 段级调度 ============================
class Image:
    """已放置的各段的资源占用(绝对周期)。段可以带芯片偏移 dc 与地址偏移 off((模板芯片, slice) -> 偏移)放置,
    不必为每份拷贝重建画像。"""

    def __init__(self, t: Target):
        self.cap = t.port_capacity()
        self._n_streams = t.streams_per_dir
        self._max_span = t.width + 2
        self.slots = defaultdict(dict)         # (chip, unit, port) -> {cycle: count}
        self.full = defaultdict(dict)          # (chip, unit, port) -> {full_cycle: next_cycle}
        self.port_end = -1
        self.streams = {}                      # (chip, d) -> {k: list[list[(lo, hi)] | None]}
        self.track_end = -1
        self.last = {}
        self.makespan = 0

    @staticmethod
    def _key(key, dc, off):
        """资源键按芯片偏移(以及接口地址的帧偏移)平移;键的第 2 项都是芯片号。"""
        if key[0] in ("rd", "wr"):
            return (key[0], key[1] + dc, key[2], key[3] + (off or {}).get((key[1], key[2]), 0))
        return (key[0], key[1] + dc) + key[2:]

    def lower_bound(self, prof, dc=0, off=None):
        lb = 0
        for key, f in prof.first.items():
            k = self._key(key, dc, off)
            for k2 in _AFTER.get(key[0], ()):
                la = self.last.get((k2,) + k[1:])
                if la is not None:
                    lb = max(lb, la - f + 1)
        return lb

    @staticmethod
    def _skip_full(full_d, x):
        j = full_d.get(x)
        if j is None:
            return x
        path = [x]
        x = j
        while True:
            j = full_d.get(x)
            if j is None:
                break
            path.append(x)
            x = j
        for k in path:
            full_d[k] = x
        return x

    def _port_bump(self, prof, d, dc):
        bump = d
        slots = self.slots
        full = self.full
        cap_map = self.cap
        pend = self.port_end
        skip = self._skip_full
        for key3, c, n in prof.ports:
            x0 = d + c
            if x0 > pend:
                break
            k3 = (key3[0] + dc, key3[1], key3[2])
            sd = slots.get(k3)
            if sd is None:
                continue
            cap = cap_map[key3[2]]
            fd = full[k3]
            x = skip(fd, x0)
            while sd.get(x, 0) + n > cap:
                x = skip(fd, x + 1)
            if x != x0:
                b = x - c
                if b > bump:
                    bump = b
        return bump

    def _stream_conflict(self, prof, d, dc):
        streams = self.streams
        tend = self.track_end
        for ch, dd, s, k, lo, hi, t0, _ in prof.tracks:
            if d + t0 > tend:
                break
            by_k = streams.get((ch + dc, dd))
            if by_k is None:
                continue
            dk = by_k.get(k - dd * d)
            if dk is None:
                continue
            ivs = dk[s]
            if ivs is None:
                continue
            for a, b in ivs:
                if not (hi < a or lo > b):
                    return True
        return False

    def place(self, prof, dc=0, off=None) -> int:
        d = self.lower_bound(prof, dc, off)
        while True:
            nd = self._port_bump(prof, d, dc)
            if nd != d:
                d = nd
            elif self._stream_conflict(prof, d, dc):
                d += 1
            else:
                return d

    def commit(self, prof, d, dc=0, off=None, next_prof=None, next_off=None):
        """提交已放置的段。给出同一 stage 下一段的 next_prof 时,先更新依赖时间 self.last,算出下一段的最早
        可能起点 min_abs = lower_bound(next_prof),严格跳过绝对周期 < min_abs 的端口与 stream 轨迹(数学等价,
        每 stage 多层时可跳过 90%+ 绝不可能冲突的历史轨迹)。"""
        from bisect import bisect_left
        from operator import itemgetter

        for key, c in prof.last.items():
            k = self._key(key, dc, off)
            if c + d > self.last.get(k, -1):
                self.last[k] = c + d
        ms = d + prof.makespan
        if ms > self.makespan:
            self.makespan = ms
        min_abs = self.lower_bound(next_prof, dc, next_off) if next_prof is not None else 0

        slots = self.slots
        full = self.full
        cap_map = self.cap
        k_cache = {}
        ports = prof.ports
        p_start = bisect_left(ports, min_abs - d, key=itemgetter(1)) if min_abs > d else 0
        for i in range(p_start, len(ports)):
            key3, c, n = ports[i]
            ent = k_cache.get(key3)
            if ent is None:
                k3 = (key3[0] + dc, key3[1], key3[2])
                ent = k_cache[key3] = (slots[k3], full[k3], cap_map[key3[2]])
            sd, fd, cp = ent
            cc = c + d
            v = sd.get(cc, 0) + n
            sd[cc] = v
            if v >= cp:
                fd[cc] = cc + 1
        if ports:
            pe = d + ports[-1][1]
            if pe > self.port_end:
                self.port_end = pe

        streams = self.streams
        n_s = self._n_streams
        t_end = self.track_end
        cd_cache = {}
        tracks = prof.tracks
        t_start = bisect_left(tracks, min_abs - d - self._max_span, key=itemgetter(6)) if min_abs > d + self._max_span else 0
        for i in range(t_start, len(tracks)):
            ch, dd, s, k, lo, hi, _, t1 = tracks[i]
            dt1 = d + t1
            if dt1 <= min_abs:
                continue
            cd_key = (ch, dd)
            by_k = cd_cache.get(cd_key)
            if by_k is None:
                cd_abs = (ch + dc, dd)
                by_k = streams.get(cd_abs)
                if by_k is None:
                    by_k = streams[cd_abs] = {}
                cd_cache[cd_key] = by_k
            kk = k - dd * d
            dk = by_k.get(kk)
            if dk is None:
                arr = [None] * n_s
                arr[s] = [(lo, hi)]
                by_k[kk] = arr
            else:
                ivs = dk[s]
                if ivs is None:
                    dk[s] = [(lo, hi)]
                else:
                    ivs.append((lo, hi))
            if dt1 > t_end:
                t_end = dt1
        self.track_end = t_end

    def drop_chips(self, chips):
        """这些芯片以后不会再被用到(前面的流水线 stage 已经排完):丢掉它们的端口与 stream 占用,省内存。"""
        chips = set(chips)
        for k3 in [k for k in self.slots if k[0] in chips]:
            del self.slots[k3]
            self.full.pop(k3, None)
        for cd in [k for k in self.streams if k[0] in chips]:
            del self.streams[cd]
        self.port_end = max((max(sd) for sd in self.slots.values() if sd), default=-1)
        if not self.streams:
            self.track_end = -1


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
        for arg, val in _patch_values(n0, _instr_fn(ins)).items():
            if ins.args.get(arg) != val:
                raise AssertionError(f"层模板:{n0.kind} 的指令参数 {arg} 与节点属性对不上(PATCH 表需更新)")
    table = []
    for nodes in p.layers:
        tb = {}
        for i, fn in used:
            n = nodes[i]
            m = _patch_values(n, fn)
            if m:
                tb[(i, fn)] = m
        table.append(tb)
    return table


def _stamp(bin_, d, dc, off, vo, tb=None, so=0):
    """一份拷贝的指令:周期 +d、芯片 +dc、地址 +off[(模板芯片, slice)]、vid +vo、立即数按 tb 替换、来源节点号 +so。"""
    out = []
    for ins in bin_.instrs:
        a = ins.args
        o = off.get((ins.chip, a["slice"]), 0) if "slice" in a else 0
        if o and ins.op in ("tsp.read", "tsp.write"):
            a = dict(a, addr=a["addr"] + o)
        elif o and ins.op == "tsp.read_ind":
            a = dict(a, base=a["base"] + o)
        if tb is not None and ins.src is not None:
            m = tb.get((ins.src, _instr_fn(ins)))
            if m:
                a = dict(a, **m)
        out.append(Instr(ins.cycle + d, ins.chip + dc, ins.unit, ins.port, ins.op, a,
                         [(v + vo, dd, ss) for v, dd, ss in ins.ins],
                         None if ins.out is None else (ins.out[0] + vo,) + tuple(ins.out[1:]),
                         None if ins.link_in is None else ins.link_in + vo,
                         None if ins.link_out is None else ins.link_out + vo,
                         None if ins.src is None else ins.src + so))
    return out


def compile_stacked(text: str, target: Target = Target(), n_chips: int = 1, tp: int = 1, materialize: bool = True,
                    head_alone: bool = False):
    """层模板复用编译。不适用时抛 NotStackable(由调用方回退到整体编译)。
    多个流水线 stage(n_chips > tp)时:层按顺序均分到各 stage;stage 内的层用“内部模板”(残差流出口留在本组芯片
    的下一帧),每个 stage 的最后一层用“边界模板”(出口经链路送到下一组芯片第 0 帧的入口);模板按芯片平移到各 stage。
    materialize=False:只算出精确的调度(各段起始周期、总周期),不展开整张指令表 —— 用于 70B 级这种
    展开后有上亿条指令、模拟不动的模型(拼接的正确性由小模型的逐字节对拍保证)。
    head_alone:head(末层 norm + lm_head)单独占最后一个 stage(大模型的最后一个 stage 放不下 层 + lm_head 时用)。"""
    from .driver import Compiled, parse
    if n_chips % tp:
        raise NotStackable("芯片数必须是 tp 的整数倍")
    stages = n_chips // tp
    if stages > 1 and not (n_chips <= target.chips_per_node or tp % target.chips_per_node == 0):
        raise NotStackable("跨 stage 盖章要求按芯片平移后链路拓扑不变(全部在一个 node 内,或 tp 是 node 大小的整数倍)")
    t0 = time.time()
    module = parse(text)
    f = next(iter(module.ops))
    p = plan(f)
    L = len(p.layers)
    ls_ = stages - 1 if head_alone else stages     # 放层的 stage 数
    if head_alone and (stages < 2 or not p.head):
        raise NotStackable("head 单独一个 stage 需要至少 2 个 stage 且有 head")
    if ls_ > L:
        raise NotStackable("流水线 stage 比层多")
    V = target.vl
    st_of = [l * ls_ // L for l in range(L)]
    members = [[l for l in range(L) if st_of[l] == s] for s in range(stages)]
    ops0 = {n.op for n in p.layers[0]}

    # head 需要末层把它的输入放在哪些 (chip, side)(head 放在最后一个 stage,按模板芯片 0..tp-1 编译后平移)
    head_needs = {}
    if p.head:
        hl = _Lowerer(target, tp, tp)
        hl.run(f, Segment(ops={n.op for n in p.head}, outputs=p.h_outputs, needs_only=True))
        head_needs = {p.h_inputs[v]: dict(hl.acts[v].needs) for v in p.h_inputs}

    from .breakdown import breakdown_fast, idle_gaps_fast

    # 3. 内部模板 = 第 0 层(芯片 0..tp-1)
    tl = _Lowerer(target, tp, tp, record_preloads=materialize)
    tl.tag_src = True
    fp_t = tl.run(f, Segment(ops=ops0, outputs=p.t_outputs, carry=p.carry, extra_needs=head_needs))
    U = {k: n for k, n in tl.alloc.next.items() if n}               # 帧大小
    iface = set()
    for tv in list(p.carry) + list(p.carry.values()) + list(p.h_inputs.values()):
        for key, (s, a) in tl.acts[tv].loc.items():
            iface.add((key[0], s, a))
    sched_t, prof_t = schedule_fast(fp_t, target, return_profile=True, iface=frozenset(iface))
    n_t = fp_t.n_instr
    t_bd = breakdown_fast(fp_t, prof_t.makespan, target.c2c_ser)
    t_gaps = idle_gaps_fast(fp_t, prof_t.makespan, target.c2c_ser)
    bin_t = emit_fast(fp_t) if materialize else None
    del fp_t
    tl.ops, tl._writes = [], []
    t_tmpl = time.time() - t0
    xin = {x: dict(tl.acts[x].loc) for x in p.carry.values()}       # 入口在帧内的位置

    # 边界模板:同样一层,入口钉在内部模板的入口位置,出口送到芯片 +tp 的第 0 帧入口
    bin_b, sched_b, prof_b, prof_b_remote, Ub, n_b = None, None, None, None, {}, 0
    if stages > 1:
        pins_b, extra_b, base_b = {}, {}, {}
        for out_v, in_v in p.carry.items():
            pins_b[in_v] = xin[in_v]
            pins_b[out_v] = {(c + tp, sd, b, tt): loc for (c, sd, b, tt), loc in xin[in_v].items()}
            need = defaultdict(set)
            for (c, sd, b, tt) in xin[in_v]:
                need[(b, tt)].add((c + tp, sd))
            extra_b[out_v] = dict(need)
            for (c, sd, b, tt), (s, a) in xin[in_v].items():
                base_b[(c, s)] = max(base_b.get((c, s), 0), a + 1)
        bl = _Lowerer(target, 2 * tp, tp, record_preloads=materialize)
        bl.tag_src = True
        fp_b = bl.run(f, Segment(ops=ops0, outputs=p.t_outputs, pins=pins_b, extra_needs=extra_b, base=base_b,
                                 chips=list(range(tp))))
        Ub = {k: n for k, n in bl.alloc.next.items() if n and k[0] < tp}
        ib = {(key[0], s, a) for in_v in p.carry.values() for key, (s, a) in xin[in_v].items()}
        ib |= {(key[0] + tp, s, a) for in_v in p.carry.values() for key, (s, a) in xin[in_v].items()}
        sched_b, prof_b = schedule_fast(fp_b, target, return_profile=True, iface=frozenset(ib))
        n_b = fp_b.n_instr
        # 边界层之后即切换 stage,本 stage 的芯片马上就会被 drop_chips 丢掉;仅保留发往下一 stage(ch >= tp)的画像
        prof_b_remote = Profile(
            [e for e in prof_b.ports if e[0][0] >= tp],
            [e for e in prof_b.tracks if e[0] >= tp],
            {k: v for k, v in prof_b.first.items() if k[1] >= tp},
            {k: v for k, v in prof_b.last.items() if k[1] >= tp},
            prof_b.makespan,
        )
        bin_b = emit_fast(fp_b) if materialize else None
        del fp_b, bl

    # 各份拷贝:(层号, stage, 类型, 帧号)
    copies = []
    for s, ls in enumerate(members):
        for k, l in enumerate(ls):
            boundary = s < stages - 1 and k == len(ls) - 1
            copies.append((l, s, "b" if boundary else "t", k))

    def off_of(kind, k):
        return {cs: k * n for cs, n in U.items()}

    # head:输入钉在最后一个 stage 末层写出的位置,分配从这个 stage 的所有帧之后开始
    nl = len(members[-1])
    pins, top_h = {}, ({} if head_alone else {cs: nl * n for cs, n in U.items()})
    for hv, tv in p.h_inputs.items():
        if head_alone:                       # 上一个 stage 的边界层把残差流写到这个 stage 第 0 帧的入口
            if tv not in p.carry:
                raise NotStackable("head 单独一个 stage 时只能读层间传递的值")
            pins[hv] = dict(xin[p.carry[tv]])
        else:
            pins[hv] = {key: (s, a + (nl - 1) * U.get((key[0], s), 0)) for key, (s, a) in tl.acts[tv].loc.items()}
        for key, (s, a) in pins[hv].items():
            top_h[(key[0], s)] = max(top_h.get((key[0], s), 0), a + 1)
    bin_h, sched_h, prof_h, h_bd, n_h = None, None, None, None, 0
    if p.head:
        hl = _Lowerer(target, tp, tp, record_preloads=materialize)
        fp_h = hl.run(f, Segment(ops={n.op for n in p.head}, outputs=p.h_outputs, pins=pins, base=dict(top_h)))
        hif = frozenset((key[0], s, a) for locs in pins.values() for key, (s, a) in locs.items())
        sched_h, prof_h = schedule_fast(fp_h, target, return_profile=True, iface=hif)
        n_h = fp_h.n_instr
        h_bd = breakdown_fast(fp_h, prof_h.makespan, target.c2c_ser)
        bin_h = emit_fast(fp_h) if materialize else None
        for cs, n in hl.alloc.next.items():
            top_h[cs] = max(top_h.get(cs, 0), n)
        del fp_h, hl

    # SRAM:每个 stage 的帧 + 边界帧(+ 最后一个 stage 的 head)
    top = {}
    for s, ls in enumerate(members):
        n_int = len(ls) - (1 if s < stages - 1 else 0)
        for (c, sl), n in U.items():
            top[(c + s * tp, sl)] = max(top.get((c + s * tp, sl), 0), n_int * n)
        if s < stages - 1:
            for (c, sl), n in Ub.items():
                top[(c + s * tp, sl)] = max(top.get((c + s * tp, sl), 0), n_int * U.get((c, sl), 0) + n)
    for (c, sl), n in top_h.items():
        key = (c + (stages - 1) * tp, sl)
        top[key] = max(top.get(key, 0), n)
    for (c, s), n in top.items():
        if n > target.mem_words:
            raise NotStackable(f"芯片 {c} 的 slice {s} 放不下(需要 {n} 个地址)")

    # 5. 段级调度(各 stage 依次;一个 stage 排完就丢掉它的端口占用以省内存)
    img, offs = Image(target), []
    cur = 0
    n_copies = len(copies)
    for ci, (l, s, kind, k) in enumerate(copies):
        if s != cur:
            img.drop_chips(range(cur * tp, s * tp))
            cur = s
        pr = prof_b if kind == "b" else prof_t
        off = off_of(kind, k)
        d = img.place(pr, s * tp, off)
        next_stage = copies[ci + 1][1] if ci + 1 < n_copies else ((stages - 1) if prof_h is not None else -1)
        if next_stage != s:
            if kind == "b":
                img.commit(prof_b_remote, d, s * tp, off)
            else:
                img.makespan = max(img.makespan, d + pr.makespan)
        else:
            if p.carry:
                if ci + 1 < n_copies:
                    _, _, nk, nkf = copies[ci + 1]
                    npr, noff = (prof_b if nk == "b" else prof_t), off_of(nk, nkf)
                else:
                    npr, noff = prof_h, None
                img.commit(pr, d, s * tp, off, next_prof=npr, next_off=noff)
            else:
                img.commit(pr, d, s * tp, off)
        offs.append(d)
    dh = None
    if prof_h is not None:
        if cur != stages - 1:
            img.drop_chips(range(cur * tp, (stages - 1) * tp))
        dh = img.place(prof_h, (stages - 1) * tp)
        img.makespan = max(img.makespan, dh + prof_h.makespan)

    n_instr = sum(n_b if kind == "b" else n_t for (_, _, kind, _) in copies) + n_h
    busy = defaultdict(int)
    for (l, s, kind, k) in copies:
        for (c, u, pt), v in (sched_b if kind == "b" else sched_t).busy.items():
            busy[(c + s * tp, u, pt)] += v
    if sched_h is not None:
        for (c, u, pt), v in sched_h.busy.items():
            busy[(c + (stages - 1) * tp, u, pt)] += v
    n_groups = sum((sched_b if kind == "b" else sched_t).n_groups for (_, _, kind, _) in copies)
    stats = ScheduleStats(img.makespan, n_instr, n_groups + (sched_h.n_groups if sched_h else 0), dict(busy))
    info = {"layers": L, "period": p.period, "stages": stages, "offsets": offs, "head_offset": dh,
            "layer_cycles": prof_t.makespan, "template_instr": n_t, "boundary_instr": n_b,
            "head_instr": n_h, "template_s": t_tmpl, "total_s": time.time() - t0,
            "template_breakdown": t_bd, "template_gaps": t_gaps}
    if h_bd is not None:
        info["head_breakdown"] = h_bd
    if not materialize:
        info["total_s"] = time.time() - t0
        return Compiled(target, None, None, stats, None, n_chips, sum(top.values()) * V, info=info)

    # 4. 盖章:平移周期 / 芯片 / 地址 / vid,换参数名与立即数
    patches = _patch_table(p, bin_t)
    carry_names = {p.names[x] for x in p.carry.values()}
    nv = max(_nvids(bin_t), _nvids(bin_b) if bin_b else 0)
    instrs, preloads, outputs = [], [], []
    for i, ((l, s, kind, k), d) in enumerate(zip(copies, offs)):
        b_ = bin_b if kind == "b" else bin_t
        off = off_of(kind, k)
        dc = s * tp
        instrs += _stamp(b_, d, dc, off, i * nv, patches[l])
        nm = p.name_map[l]
        first_copy = (l == 0)
        for (c, sl, a, name, index, byte, xform) in b_.preloads:
            if name in carry_names and not first_copy:
                continue                     # 入口由上一层(或上一个 stage 的边界层)写入
            preloads.append((c + dc, sl, a + off.get((c, sl), 0), nm.get(name, name), index, byte, xform))
        if kind == "b" and first_copy:       # 第 0 层恰好是边界层:入口由 host 预置(位置同内部模板第 0 帧)
            preloads += [pr for pr in bin_t.preloads if pr[3] in carry_names]
        for (c, sl, a, name, index, shape, byte) in b_.outputs:
            outputs.append((c + dc, sl, a + off.get((c, sl), 0), p.out_map[l][name], index, shape, byte))
    if bin_h is not None:
        dc = (stages - 1) * tp
        instrs += _stamp(bin_h, dh, dc, {}, len(copies) * nv, so=len(bin_t.nodes))
        preloads += [(c + dc,) + tuple(pr[1:]) for pr in bin_h.preloads for c in [pr[0]]]
        outputs += [(c + dc,) + tuple(o[1:]) for o in bin_h.outputs for c in [o[0]]]
    instrs.sort(key=lambda i: i.cycle)
    stats.n_instr = len(instrs)
    info["total_s"] = time.time() - t0
    return Compiled(target, None, None, stats,
                    Binary(instrs, preloads, outputs, bin_t.nodes + (bin_h.nodes if bin_h is not None else [])),
                    n_chips, sum(top.values()) * V, info=info)
