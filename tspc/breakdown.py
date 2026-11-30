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
OP_NAME = {"matmul": "矩阵乘", "attn": "注意力", "sattn": "稀疏注意力", "topk": "indexer", "norm": "RMSNorm",
           "add": "残差加", "lut": "查表激活", "mul": "逐元素乘", "rope": "RoPE", "shuffle": "列重排", "moe": "MoE",
           "gdn": "GatedDeltaNet", "conv": "短卷积"}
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
