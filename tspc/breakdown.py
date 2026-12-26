"""单 token 时间拆解:一段程序的每一拍在忙什么。

静态调度下每条指令的发射周期都是确定的,所以可以逐拍统计:
  * 按指令类别:装权重(install / activate)、矩阵向量乘、VXM、SRAM 读写、芯片间链路(发送 / 接收占满串行化时间)、SXM
  * 按来源算子:matmul、attn(注意力)、norm、add、lut ……(指令的 src 指向它来自哪个张量层节点)
一拍里同时有几类在发射就平分这一拍;一条指令都没有发射的拍算作“等待”(数据在流水线 / 横穿芯片 / 链路上的延迟)。
"""
from collections import defaultdict

UNIT_CAT = {"tsp.install": "装权重", "tsp.install4": "装权重", "tsp.activate": "装权重",   # 读按消费者归类,只剩写回算 SRAM
            "tsp.matvec": "矩阵向量乘", "tsp.matvec_out": "矩阵向量乘", "tsp.vxm": "VXM", "tsp.route": "VXM",
            "tsp.read": "SRAM 读写", "tsp.read_ind": "SRAM 读写", "tsp.write": "写回 SRAM",
            "tsp.send": "芯片间链路", "tsp.recv": "芯片间链路",
            "tsp.tload": "SXM", "tsp.temit": "SXM", "tsp.perm": "SXM"}
OP_NAME = {"matmul": "矩阵乘", "attn": "注意力", "sattn": "稀疏注意力", "topk": "indexer", "norm": "RMSNorm", "rmsr": "RMSNorm(r)",
           "add": "残差加", "lut": "查表激活", "mul": "逐元素乘", "rope": "RoPE", "shuffle": "列重排", "moe": "MoE",
           "gdn": "GatedDeltaNet", "conv": "短卷积", "egate": "Engram 门控"}
WAIT = "等待(流水 / 横穿芯片 / 链路延迟)"


def breakdown(binary, makespan=None, ser: int = 20) -> dict:
    """返回 {"unit": {类别: 拍数}, "op": {算子: 拍数}, "total": 总拍数}。ser:链路串行化拍数(收发口被占的时长)。"""
    end = makespan if makespan is not None else max((i.cycle + 1 for i in binary.instrs), default=0)
    unit_at, op_at = defaultdict(set), defaultdict(set)
    nodes = getattr(binary, "nodes", []) or []
    consumer = {}                                    # vid -> 第一个消费者的类别(SRAM 读按“读来做什么”归类)
    for ins in binary.instrs:
        for vid, _, _ in ins.ins:
            consumer.setdefault(vid, UNIT_CAT.get(ins.op, ins.op))
    for ins in binary.instrs:
        cat = UNIT_CAT.get(ins.op, ins.op)
        if ins.op in ("tsp.read", "tsp.read_ind") and ins.out is not None:
            cat = consumer.get(ins.out[0], cat)      # 读权重行 -> 装权重;读激活 -> 矩阵向量乘 / VXM / SXM ……
        kind = nodes[ins.src] if ins.src is not None and ins.src < len(nodes) else "other"
        name = OP_NAME.get(kind, kind)
        dur = ser if ins.port in ("tx", "rx") else 1
        for c in range(ins.cycle, min(end, ins.cycle + dur)):
            unit_at[c].add(cat)
            op_at[c].add(name)
    res = {}
    for key, at in (("unit", unit_at), ("op", op_at)):
        acc = defaultdict(float)
        for c in range(end):
            s = at.get(c)
            if not s:
                acc[WAIT] += 1
                continue
            for k in s:
                acc[k] += 1.0 / len(s)
        res[key] = dict(sorted(acc.items(), key=lambda kv: -kv[1]))
    res["total"] = end
    return res


def format_breakdown(bd: dict, t=None, title: str = "") -> str:
    lines = [title] if title else []
    total = bd["total"]
    for key, label in (("unit", "按指令类别"), ("op", "按来源算子")):
        parts = [f"{k} {v / total * 100:.0f}%" for k, v in bd[key].items() if v / total >= 0.005]
        lines.append(f"  {label}:" + ",".join(parts))
    return "\n".join(lines)


def idle_gaps(binary, makespan=None, ser: int = 20) -> dict:
    """“等待”拆开看:每段空闲(一条指令都没在发射)由哪类指令结束 —— recv 结束的是链路延迟,
    matvec / VXM 结束的是流水线延迟(数据横穿芯片、MXM 出结果)…… 返回 {结束它的指令类别 / 来源算子: 拍数}。"""
    end = makespan if makespan is not None else max((i.cycle + 1 for i in binary.instrs), default=0)
    busy = [False] * end
    starts = defaultdict(list)
    nodes = getattr(binary, "nodes", []) or []
    for ins in binary.instrs:
        dur = ser if ins.port in ("tx", "rx") else 1
        for c in range(ins.cycle, min(end, ins.cycle + dur)):
            busy[c] = True
        starts[ins.cycle].append(ins)
    acc = defaultdict(int)
    c = 0
    while c < end:
        if busy[c]:
            c += 1
            continue
        s = c
        while c < end and not busy[c]:
            c += 1
        nxt = starts.get(c, [])
        if not nxt:
            acc["程序结尾"] += c - s
            continue
        pick = next((i for i in nxt if i.op == "tsp.recv"), nxt[0])
        cat = "链路到达(recv)" if pick.op == "tsp.recv" else UNIT_CAT.get(pick.op, pick.op)
        kind = nodes[pick.src] if pick.src is not None and pick.src < len(nodes) else "other"
        acc[f"{cat} / {OP_NAME.get(kind, kind)}"] += c - s
    return dict(sorted(acc.items(), key=lambda kv: -kv[1]))



def breakdown_fast(fp, makespan=None, ser: int = 20) -> dict:
    """直接基于已调度的 FastProgram 做时间拆解(位掩码按拍累计,不构造 Binary / Instr,与 breakdown() 逐拍等价)。"""
    from .fast_ir import OP_INSTALL, OP_INSTALL_TILE, OP_NAMES, OP_READ, OP_READ_IND, OP_RECV, OP_SEND

    ops = fp.ops
    end = makespan if makespan is not None else (fp.makespan if fp.makespan >= 0 else max((op.cycle + 1 for op in ops), default=0))
    unit_mask = [0] * end
    op_mask = [0] * end
    nodes = fp.node_kinds or []
    n_nodes = len(nodes)

    u_idx, u_names = {}, []
    cat_bits = []
    for nm in OP_NAMES:
        cat = UNIT_CAT.get(nm, nm)
        bi = u_idx.get(cat)
        if bi is None:
            bi = len(u_names)
            u_idx[cat] = bi
            u_names.append(cat)
        cat_bits.append(1 << bi)
    cat_bits = tuple(cat_bits)

    o_idx, o_names = {}, []
    node_bits = []
    for k in nodes:
        nm = OP_NAME.get(k, k)
        bi = o_idx.get(nm)
        if bi is None:
            bi = len(o_names)
            o_idx[nm] = bi
            o_names.append(nm)
        node_bits.append(1 << bi)
    other_bit = 1 << len(o_names)
    o_names.append("other")

    cb_inst = cat_bits[OP_INSTALL]
    for op in ops:
        k = op.kind
        ob = node_bits[op.src] if 0 <= op.src < n_nodes else other_bit
        if k == OP_INSTALL_TILE:
            _, _, rd_cycs, inst_cycs, _ = op.extra
            for c0 in rd_cycs:
                if c0 < end:
                    unit_mask[c0] |= cb_inst
                    op_mask[c0] |= ob
            for c0 in inst_cycs:
                if c0 < end:
                    unit_mask[c0] |= cb_inst
                    op_mask[c0] |= ob
            continue
        cb = cat_bits[k]
        if (k == OP_READ or k == OP_READ_IND) and op.user0 is not None:
            if op.users is None:
                cb = cat_bits[op.user0.kind]
            else:
                cb = cat_bits[min(op.users, key=lambda u: u.cycle).kind]
        c0 = op.cycle
        if k == OP_SEND or k == OP_RECV:
            c1 = c0 + ser
            if c1 > end:
                c1 = end
            for c in range(c0, c1):
                unit_mask[c] |= cb
                op_mask[c] |= ob
        elif c0 < end:
            unit_mask[c0] |= cb
            op_mask[c0] |= ob

    res = {}
    for key, masks, names in (("unit", unit_mask, u_names), ("op", op_mask, o_names)):
        acc = defaultdict(float)
        # 按掩码值先聚合拍数,避免逐拍拆位
        counts = defaultdict(int)
        for m in masks:
            counts[m] += 1
        for m, cnt in counts.items():
            if m == 0:
                acc[WAIT] += cnt
                continue
            w = cnt / m.bit_count()
            mm = m
            while mm:
                lsb = mm & -mm
                acc[names[lsb.bit_length() - 1]] += w
                mm ^= lsb
        res[key] = dict(sorted(acc.items(), key=lambda kv: -kv[1]))
    res["total"] = end
    return res


def idle_gaps_fast(fp, makespan=None, ser: int = 20) -> dict:
    """直接基于已调度的 FastProgram 统计空闲段归类(与 idle_gaps() 等价,无需构造 Instr)。"""
    from .fast_ir import OP_INSTALL_TILE, OP_NAMES, OP_RECV, OP_SEND

    ops = fp.ops
    end = makespan if makespan is not None else (fp.makespan if fp.makespan >= 0 else max((op.cycle + 1 for op in ops), default=0))
    busy = bytearray(end)
    first_op = [None] * end
    recv_op = [None] * end
    nodes = fp.node_kinds or []
    n_nodes = len(nodes)
    cats = tuple(UNIT_CAT.get(nm, nm) for nm in OP_NAMES)
    op_names = [OP_NAME.get(k, k) for k in nodes]
    for op in ops:
        k = op.kind
        if k == OP_INSTALL_TILE:
            _, _, rd_cycs, inst_cycs, _ = op.extra
            for c0 in rd_cycs:
                if c0 < end:
                    busy[c0] = 1
                    if first_op[c0] is None:
                        first_op[c0] = op
            for c0 in inst_cycs:
                if c0 < end:
                    busy[c0] = 1
                    if first_op[c0] is None:
                        first_op[c0] = op
            continue
        c0 = op.cycle
        dur = ser if (k == OP_SEND or k == OP_RECV) else 1
        c1 = c0 + dur
        if c1 > end:
            c1 = end
        for c in range(c0, c1):
            busy[c] = 1
        if c0 < end:
            if first_op[c0] is None:
                first_op[c0] = op
            if k == OP_RECV and recv_op[c0] is None:
                recv_op[c0] = op
    acc = defaultdict(int)
    c = 0
    while c < end:
        if busy[c]:
            c += 1
            continue
        s = c
        while c < end and not busy[c]:
            c += 1
        if c >= end or first_op[c] is None:
            acc["程序结尾"] += c - s
            continue
        pick = recv_op[c] if recv_op[c] is not None else first_op[c]
        cat = "链路到达(recv)" if pick.kind == OP_RECV else cats[pick.kind]
        name = op_names[pick.src] if pick.src < n_nodes else "other"
        acc[f"{cat} / {name}"] += c - s
    return dict(sorted(acc.items(), key=lambda kv: -kv[1]))


def critical_path(binary) -> dict:
    """关键路径(按刚性组):经 stream 传递的值必须在到达那一拍被消费,所以以 stream 或链路连起来的指令是一个刚性组,
    整组一起平移。组的起点由组外约束决定:SRAM 写后读、MXM plane 的 install → activate → matvec 次序、
    VXM 累加器 slot、索引寄存器。从最后一条指令往回走,每一步走“把本组钉在这个时刻”的组外约束:
      在途 = 组内从约束进入点到出口的时间(读 → 运算 → 写、横穿芯片、链路);
      约束本身 = 依赖要求的最短间隔;等资源 = 组实际起点比约束允许的最早时刻晚的部分(端口、stream、读口冲突)。
    返回 {"total", "kind": {类型: 拍}, "op": {来源算子: 拍}}。"""
    from .scheduler import _VACC_FNS
    instrs = sorted(binary.instrs, key=lambda i: i.cycle)
    nodes = getattr(binary, "nodes", []) or []
    n = len(instrs)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prod, sends = {}, {}
    for i, ins in enumerate(instrs):
        if ins.out is not None:
            prod[ins.out[0]] = i
        if ins.op == "tsp.send":
            sends[ins.link_out] = i
    for i, ins in enumerate(instrs):
        srcs = [prod[v] for v, _, _ in ins.ins if v in prod]
        if ins.op == "tsp.recv" and ins.link_in in sends:
            srcs.append(sends[ins.link_in])
        for j in srcs:
            parent[find(i)] = find(j)
    start = {}
    for i, ins in enumerate(instrs):
        g = find(i)
        start[g] = min(start.get(g, ins.cycle), ins.cycle)
    # 组外约束:(前驱指令, 类型, 最短间隔)
    ext = defaultdict(list)
    last_w, plane_inst, plane_act, plane_mv, slot_last, reg_route = {}, {}, {}, {}, {}, {}
    last_r, macc, reg_use, tr_load, tr_emit, tr_first = {}, {}, {}, {}, {}, {}
    for i, ins in enumerate(instrs):
        a, ch = ins.args, ins.chip
        cands = []
        if ins.op == "tsp.read" and (ch, a["slice"], a["addr"]) in last_w:
            cands.append((last_w[(ch, a["slice"], a["addr"])], "sram", 1))
        if ins.op == "tsp.write":
            for d in (last_w, last_r):
                if (ch, a["slice"], a["addr"]) in d:
                    cands.append((d[(ch, a["slice"], a["addr"])], "war", 1))
        if ins.op in ("tsp.install", "tsp.install4") and (ch, a["plane"]) in plane_act:
            cands.append((plane_act[(ch, a["plane"])], "plane", 1))
        if ins.op == "tsp.activate":
            for d in (plane_inst, plane_mv):
                if (ch, a["plane"]) in d:
                    cands.append((d[(ch, a["plane"])], "plane", 1))
        if ins.op in ("tsp.matvec", "tsp.matvec_out"):
            if (ch, a["plane"]) in plane_act:
                cands.append((plane_act[(ch, a["plane"])], "plane", 1))
            if (ch, a["plane"], a["slot"]) in macc:
                cands.append((macc[(ch, a["plane"], a["slot"])], "macc", 1))
        if ins.op == "tsp.vxm" and a.get("fn") in _VACC_FNS and (ch, a.get("slot")) in slot_last:
            cands.append((slot_last[(ch, a["slot"])], "slot", 1))
        if ins.op == "tsp.vxm" and "rslot" in a and (ch, a["rslot"]) in slot_last:
            cands.append((slot_last[(ch, a["rslot"])], "slot", 1))
        if ins.op == "tsp.read_ind" and (ch, a["reg"]) in reg_route:
            cands.append((reg_route[(ch, a["reg"])], "reg", 1))
        if ins.op == "tsp.route":
            for j in range(a["k"]):
                for d in (reg_route, reg_use):
                    if (ch, a["reg0"] + j) in d:
                        cands.append((d[(ch, a["reg0"] + j)], "reg", 1))
        if ins.op == "tsp.tload":              # 块的第一行等上一块全部读出;其余行等本块第一行
            for d in ((tr_load, tr_emit) if "first" in a else (tr_first,)):
                if (ch, a["unit"]) in d:
                    cands.append((d[(ch, a["unit"])], "tr", 1))
        if ins.op == "tsp.temit" and (ch, a["unit"]) in tr_load:
            cands.append((tr_load[(ch, a["unit"])], "tr", 1))
        g = find(i)
        for p, k, gap in cands:
            if find(p) != g:
                ext[g].append((p, i, k, gap))
        if ins.op == "tsp.write":
            last_w[(ch, a["slice"], a["addr"])] = i
        elif ins.op in ("tsp.install", "tsp.install4"):
            plane_inst[(ch, a["plane"])] = i
        elif ins.op == "tsp.activate":
            plane_act[(ch, a["plane"])] = i
        elif ins.op in ("tsp.matvec", "tsp.matvec_out"):
            plane_mv[(ch, a["plane"])] = i
            macc[(ch, a["plane"], a["slot"])] = i
        elif ins.op == "tsp.vxm" and a.get("fn") in _VACC_FNS and "slot" in a:
            slot_last[(ch, a["slot"])] = i
        elif ins.op == "tsp.route":
            for j in range(a["k"]):
                reg_route[(ch, a["reg0"] + j)] = i
        elif ins.op == "tsp.read":
            last_r[(ch, a["slice"], a["addr"])] = i
        elif ins.op == "tsp.read_ind":
            reg_use[(ch, a["reg"])] = i
        elif ins.op == "tsp.tload":
            tr_load[(ch, a["unit"])] = i
            if "first" in a:
                tr_first[(ch, a["unit"])] = i
        elif ins.op == "tsp.temit":
            tr_emit[(ch, a["unit"])] = i
    label = {"sram": "SRAM 写后读", "war": "SRAM 读后写", "plane": "MXM plane 次序", "macc": "MXM 累加器次序",
             "slot": "VXM 累加器次序", "reg": "索引寄存器", "tr": "SXM 转置器次序"}

    def opname(ins):
        return OP_NAME.get(nodes[ins.src], nodes[ins.src]) if ins.src is not None and ins.src < len(nodes) else "other"
    kind, op_acc = defaultdict(float), defaultdict(float)
    cur = n - 1
    total = instrs[cur].cycle if n else 0
    while n:
        g = find(cur)
        cs = ext.get(g)
        if not cs:
            kind["等资源(端口 / stream / 读口冲突)"] += start[g]      # 没有组外约束的组本可以从 0 开始
            kind["在途(组内:读 → 运算 → 写、横穿芯片、链路)"] += instrs[cur].cycle - start[g]
            op_acc[opname(instrs[cur])] += instrs[cur].cycle
            break
        # 把组钉住的约束:要求的组起点 = 前驱 + 间隔 - 进入点在组内的偏移
        p, m, k, gap = max(cs, key=lambda x: instrs[x[0]].cycle + x[3] - (instrs[x[1]].cycle - start[g]))
        need = instrs[p].cycle + gap - (instrs[m].cycle - start[g])
        kind["在途(组内:读 → 运算 → 写、横穿芯片、链路)"] += instrs[cur].cycle - instrs[m].cycle
        kind[label[k]] += gap
        kind["等资源(端口 / stream / 读口冲突)"] += start[g] - need
        op_acc[opname(instrs[m])] += instrs[cur].cycle - instrs[p].cycle
        cur = p
    return {"total": total, "kind": dict(sorted(kind.items(), key=lambda kv: -kv[1])),
            "op": dict(sorted(op_acc.items(), key=lambda kv: -kv[1]))}
