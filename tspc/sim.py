"""发射(emit)+ 功能/周期级模拟器。

模拟器不依赖编译器的 IR:它只看见一张按周期排好的扁平指令表,就像真芯片只看见各单元的指令队列。
它独立地检查编译器做出的每一个时序承诺:
  * 每个消费者在约定的那一拍、约定的位置,从约定的 stream 上拿到的必须是约定的那个值(vid)
  * 每个端口每拍的发射数不超过硬件容量;同一 stream 对角线上同一位置不能写两次
任何一条不满足 => Hazard 异常,指出哪条指令、第几拍、哪个位置。

stream 用“对角线”存储(见 scheduler.py 文档):值写在 (位置 p, 周期 t, 方向 d) 上,
它所在的对角线 k = p - d·t。读 (q, c) 时取 k = q - d·c 这条对角线上、q 上游最近的那次写入。
这样是事件驱动的:只在有指令的周期做计算,不必每拍搬动所有 stream。
"""
import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .dialect import OutputOp, PreloadOp
from .scheduler import port_of, unit_of
from .target import Target


class Hazard(Exception):
    pass


def requant(x, scale: float, relu: bool) -> np.ndarray:
    """int32 -> int8 重量化的唯一数值定义(模拟器和参考实现共用)。rint = 四舍六入五取偶。"""
    y = np.rint(np.asarray(x, dtype=np.float64) * scale)
    if relu:
        y = np.maximum(y, 0)
    return np.clip(y, -128, 127).astype(np.int8)


@dataclass
class Instr:
    cycle: int
    unit: str
    port: str
    op: str
    args: dict
    ins: list            # [(vid, dir, streams)]
    out: tuple | None    # (vid, dir, streams);延迟是硬件属性,由模拟器按自己的 Target 决定


@dataclass
class Binary:
    instrs: list
    preloads: list       # [(slice, addr, tensor, (i, j))]
    outputs: list


def _iattr(op, name):
    return op.attributes[name].value.data


def emit(prog) -> Binary:
    """把调度后的 tsp.program 变成扁平指令表(“二进制”)。"""
    vid = {}
    instrs, preloads, outputs = [], [], []
    for op in prog.body.block.ops:
        if isinstance(op, PreloadOp):
            preloads.append((op.slice.data, op.addr.value.data, op.tensor.data,
                             tuple(a.value.data for a in op.index.data)))
            continue
        if isinstance(op, OutputOp):
            outputs.append((op.slice.data, op.addr.value.data, op.tensor.data,
                            tuple(a.value.data for a in op.index.data)))
            continue
        if "cycle" not in op.attributes:
            raise ValueError(f"{op.name} 没有 cycle 属性:先运行 tsp-schedule")
        ins = []
        for v in op.operands:
            p = v.owner
            ins.append((vid[v], _iattr(p, "dir"), [s.value.data for s in p.attributes["streams"].data]))
        out = None
        if op.results:
            r = op.results[0]
            vid[r] = len(vid)
            out = (vid[r], _iattr(op, "dir"), [s.value.data for s in op.attributes["streams"].data])
        args = {k: (v.value.data if hasattr(v, "value") else getattr(v, "data", True))
                for k, v in op.properties.items()}
        instrs.append(Instr(_iattr(op, "cycle"), unit_of(op), port_of(op), op.name, args, ins, out))
    instrs.sort(key=lambda i: i.cycle)
    return Binary(instrs, preloads, outputs)


@dataclass
class SimStats:
    cycles: int
    n_instr: int
    busy: dict = field(default_factory=dict)

    def summary(self, t: Target) -> str:
        mv = sum(v for (u, p), v in self.busy.items() if p == "mv")
        n_mxm = t.n_planes
        util = mv / (self.cycles * n_mxm) if self.cycles else 0
        return (f"模拟 {self.cycles} 拍 = {t.cycles_to_us(self.cycles):.3f} us | "
                f"{self.n_instr} 条指令 | MXM 计算占用率 {util * 100:.2f}%")


class Simulator:
    def __init__(self, t: Target):
        self.t = t
        self.sram = {}
        self.lanes = defaultdict(list)          # (d, s, k) -> [(pos, vid, data)]
        V = t.vl
        self.planes = {p: {"active": np.zeros((V, V), np.int64), "shadow": np.zeros((V, V), np.int64),
                           "acc": {}} for p in range(t.n_planes)}

    def preload(self, slice_, addr, data):
        self.sram[(slice_, addr)] = np.asarray(data, dtype=np.int8).copy()

    def peek(self, slice_, addr):
        return self.sram[(slice_, addr)]

    # ---------- stream ----------
    def _fetch(self, ins, pos, cycle, who):
        vid, d, streams = ins
        data = None
        for s in streams:
            k = pos - d * cycle
            cand = [e for e in self.lanes.get((d, s, k), ()) if (e[0] < pos if d > 0 else e[0] > pos)]
            if not cand:
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s}(dir {d:+d})上没有数据,期望值 v{vid}")
            e = max(cand, key=lambda e: e[0]) if d > 0 else min(cand, key=lambda e: e[0])
            if e[1] != vid:
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s} 上是 v{e[1]},期望 v{vid}(时序错位)")
            data = e[2] if data is None else data
        return data

    def _put(self, out, pos, cycle, data, who, lat):
        vid, d, streams = out
        enter = cycle + lat
        for s in streams:
            key = (d, s, pos - d * enter)
            if any(e[0] == pos for e in self.lanes[key]):
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s} 同一时空点被写两次")
            self.lanes[key].append((pos, vid, data))
        return enter

    # ---------- 执行 ----------
    def run(self, binary: Binary) -> SimStats:
        t = self.t
        cap = t.port_capacity()
        lat = {"tsp.read": t.lat_mem_read, "tsp.matvec_out": t.lat_mxm, "tsp.vxm": t.lat_vxm}
        used = defaultdict(int)
        busy = defaultdict(int)
        end = 0
        for ins in binary.instrs:
            who = f"{ins.op}({ins.unit})"
            key = (ins.unit, ins.port, ins.cycle)
            used[key] += 1
            if used[key] > cap[ins.port]:
                raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 端口 {ins.port} 超出容量 {cap[ins.port]}")
            busy[(ins.unit, ins.port)] += 1
            pos = t.unit_pos(ins.unit)
            a = ins.args
            operands = [self._fetch(x, pos, ins.cycle, who) for x in ins.ins]
            result = None
            if ins.op == "tsp.read":
                k = (a["slice"], a["addr"])
                if k not in self.sram:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 读未初始化地址 {k}")
                result = self.sram[k]
            elif ins.op == "tsp.write":
                self.sram[(a["slice"], a["addr"])] = np.asarray(operands[0], np.int8)
            elif ins.op == "tsp.install":
                self.planes[a["plane"]]["shadow"][a["row"]] = operands[0]
            elif ins.op == "tsp.activate":
                pl = self.planes[a["plane"]]
                pl["active"], pl["shadow"] = pl["shadow"], pl["active"].copy()
            elif ins.op in ("tsp.matvec", "tsp.matvec_out"):
                pl = self.planes[a["plane"]]
                y = operands[0].astype(np.int64) @ pl["active"]
                if "first" in a:
                    pl["acc"][a["slot"]] = y
                elif a["slot"] not in pl["acc"]:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 累加器 slot {a['slot']} 未初始化")
                else:
                    pl["acc"][a["slot"]] = pl["acc"][a["slot"]] + y
                if ins.op == "tsp.matvec_out":
                    result = pl["acc"][a["slot"]].astype(np.int32)
            elif ins.op == "tsp.vxm":
                fn = a["fn"]
                if fn in ("requant", "requant_relu"):
                    result = requant(operands[0], a["scale"], fn == "requant_relu")
                elif fn == "add":
                    result = operands[0].astype(np.int32) + operands[1].astype(np.int32)
                else:
                    raise Hazard(f"未知 VXM 函数 {fn}")
            else:
                raise Hazard(f"未知指令 {ins.op}")
            done = ins.cycle + 1
            if ins.out is not None:
                done = self._put(ins.out, pos, ins.cycle, result, who, lat[ins.op]) + 1
            end = max(end, done)
        return SimStats(end, len(binary.instrs), dict(busy))


def write_chrome_trace(binary: Binary, path: str):
    """导出 Chrome/Perfetto 时间线:1 拍 = 1 us 显示单位,每个功能单元一行。"""
    ev = [{"name": i.op.replace("tsp.", ""), "ph": "X", "ts": i.cycle, "dur": 1,
           "pid": 0, "tid": i.unit, "args": {k: str(v) for k, v in i.args.items()}}
          for i in binary.instrs]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": ev, "displayTimeUnit": "ns"}, f)
