"""发射(emit)+ 功能/周期级模拟器(支持多芯片)。

模拟器不依赖编译器的 IR:它只看见一张按周期排好的扁平指令表,就像真芯片只看见各单元的指令队列。
它独立地检查编译器做出的每一个时序承诺:
  * 每个消费者在约定的那一拍、约定的位置,从约定的 stream 上拿到的必须是约定的值(vid)
  * recv 必须恰好在数据经链路到达的那一拍执行
  * 每个端口每拍的发射数不超过硬件容量;链路在串行化期间被独占;同一时空点不能写两次
任何一条不满足 => Hazard 异常,指出哪颗芯片、哪条指令、第几拍、哪个位置。

stream 用“对角线”存储(见 scheduler.py):值写在 (位置 p, 周期 t, 方向 d) 上,所在对角线 k = p - d·t。
读 (q, c) 时取 k = q - d·c 这条对角线上、q 上游最近的那次写入。事件驱动,只在有指令的周期计算。
各单元的延迟取自模拟器自己的 Target,所以“为 A 编译、在 B 上跑”会被发现。
"""
import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from xdsl.dialects.builtin import DenseArrayBase, FloatAttr, IntegerAttr, StringAttr, UnitAttr

from . import numerics as nm
from .dialect import LinkType, OutputOp, PreloadOp
from .scheduler import chip_of, port_of, unit_of
from .target import Target


class Hazard(Exception):
    pass


@dataclass(slots=True)
class Instr:
    cycle: int
    chip: int
    unit: str
    port: str
    op: str
    args: dict
    ins: list                 # [(vid, dir, streams)]  经 stream 的操作数
    out: tuple | None         # (vid, dir, streams)
    link_in: int | None = None    # recv 等待的链路值 vid
    link_out: int | None = None   # send 发出的链路值 vid
    src: int | None = None        # 来源张量层节点号(仅层模板用于替换各层的立即数;模拟器不看)


@dataclass
class Binary:
    instrs: list
    preloads: list       # [(chip, slice, addr, tensor, index, byte, xform)]
    outputs: list        # [(chip, slice, addr, tensor, index, shape, byte)]
    nodes: list = field(default_factory=list)    # 第 i 个张量层节点的种类(指令的 src 指向这里;时间拆解用)


def _iattr(op, name):
    return op.attributes[name].value.data


def _pyval(v):
    tv = type(v)
    if tv is IntegerAttr or tv is FloatAttr:
        return v.value.data
    if tv is StringAttr:
        return v.data
    if tv is UnitAttr:
        return True
    if tv is DenseArrayBase:
        return list(v.get_values())
    if hasattr(v, "value"):
        return v.value.data
    return getattr(v, "data", True)


def _host(op):
    p = op.properties
    ch = p.get("chip")
    return (ch.value.data if ch is not None else 0, p["slice"].data, p["addr"].value.data, p["tensor"].data,
            tuple(a.value.data for a in p["index"].data))


def emit(prog) -> Binary:
    """把调度后的 tsp.program 变成扁平指令表(“二进制”)。"""
    vid = {}
    instrs, preloads, outputs = [], [], []
    op_out_meta = {}          # op -> (dir, streams_tuple)
    for op in prog.body.block.ops:
        tp = type(op)
        if tp is PreloadOp:
            p = op.properties
            b = p.get("byte")
            xf = p.get("xform")
            preloads.append(_host(op) + (b.value.data if b is not None else None, xf.data if xf is not None else None))
            continue
        if tp is OutputOp:
            p = op.properties
            b = p.get("byte")
            outputs.append(_host(op) + (tuple(a.value.data for a in p["shape"].data), b.value.data if b is not None else None))
            continue
        attrs = op.attributes
        cyc_a = attrs.get("cycle")
        if cyc_a is None:
            raise ValueError(f"{op.name} 没有 cycle 属性:先运行 tsp-schedule")
        ins, link_in = [], None
        for v in op.operands:
            if type(v.type) is LinkType:
                link_in = vid[v]
                continue
            p = v.owner
            meta = op_out_meta.get(p)
            if meta is None:
                pa = p.attributes
                meta = op_out_meta[p] = (pa["dir"].value.data, [s.value.data for s in pa["streams"].data])
            ins.append((vid[v], meta[0], meta[1]))
        out, link_out = None, None
        if op.results:
            r = op.results[0]
            rv = len(vid)
            vid[r] = rv
            if type(r.type) is LinkType:
                link_out = rv
            else:
                meta = op_out_meta.get(op)
                if meta is None:
                    meta = op_out_meta[op] = (attrs["dir"].value.data, [s.value.data for s in attrs["streams"].data])
                out = (rv, meta[0], meta[1])
        args = {k: _pyval(v) for k, v in op.properties.items() if k != "chip"}
        src = attrs.get("src")
        ch_a = op.properties.get("chip")
        instrs.append(Instr(cyc_a.value.data, ch_a.value.data if ch_a is not None else 0, unit_of(op), port_of(op), op.name,
                            args, ins, out, link_in, link_out, src.value.data if src is not None else None))
    instrs.sort(key=lambda i: i.cycle)
    nk = prog.attributes.get("node_kinds")
    return Binary(instrs, preloads, outputs, [a.data for a in nk.data] if nk is not None else [])


@dataclass
class SimStats:
    cycles: int
    n_instr: int
    n_chips: int
    busy: dict = field(default_factory=dict)

    def mxm_util(self, t: Target) -> float:
        mv = sum(v for (c, u, p), v in self.busy.items() if p == "mv")
        return mv / (self.cycles * t.n_planes * self.n_chips) if self.cycles else 0.0

    def summary(self, t: Target) -> str:
        return (f"模拟 {self.cycles} 拍 = {t.cycles_to_us(self.cycles):.3f} us | {self.n_chips} 颗芯片 | "
                f"{self.n_instr} 条指令 | MXM 计算占用率 {self.mxm_util(t) * 100:.2f}%")


class Simulator:
    def __init__(self, t: Target, dry: bool = False):
        self.t = t
        self.dry = dry                                  # 只核对时序与资源(不做数值运算):静态校验大程序用
        self.dry_pend, self.dry_acc = defaultdict(set), defaultdict(set)
        V = t.vl
        self.sram = {}                                  # (chip, slice, addr) -> int8[V]
        self.lanes = {}                                 # (chip, d, s, k) -> [(pos, vid, data)]
        self._expire = defaultdict(list)                # 最大可读周期 -> [(chip, d, s, k)],滑窗回收已移出芯片的对角线
        self._width = t.width
        self.links = {}                                 # (chip, link, 到达周期) -> (vid, data)
        self.planes = defaultdict(lambda: {"active": np.zeros((V, V), np.int64),
                                           "shadow": np.zeros((V, V), np.int64), "acc": {}})
        self.idx = {}                                   # (chip, reg) -> 专家号
        self.g = {}                                     # (chip, reg) -> gate 权重 float32
        self.ikey = {}                                  # (chip, reg) -> indexer 的保序整数键(流式 top-k 合并用)
        self.vacc = {}                                  # (chip, slot) -> float32[V]
        self.attn = {}                                  # (chip, slot) -> {"m": ..., "l": ...} softmax 状态
        self.tbuf = defaultdict(lambda: np.zeros((V, V), np.int8))   # (chip, SXM) 转置缓冲

    def preload(self, chip, slice_, addr, data):
        self.sram[(chip, slice_, addr)] = np.asarray(data, dtype=np.int8).copy()

    def peek(self, chip, slice_, addr):
        return self.sram[(chip, slice_, addr)]

    # ---------- stream ----------
    def _fetch(self, ch, x, pos, cycle, who):
        vid, d, streams = x
        data = None
        lanes = self.lanes
        k = pos - d * cycle
        for s in streams:
            entries = lanes.get((ch, d, s, k))
            if not entries:
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s}(dir {d:+d})上没有数据,期望 v{vid}")
            best = None
            if d > 0:
                for e in entries:
                    if e[0] < pos and (best is None or e[0] > best[0]):
                        best = e
            else:
                for e in entries:
                    if e[0] > pos and (best is None or e[0] < best[0]):
                        best = e
            if best is None:
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s}(dir {d:+d})上没有数据,期望 v{vid}")
            if best[1] != vid:
                raise Hazard(f"{who} @ 第 {cycle} 拍 位置 {pos}: stream {s} 上是 v{best[1]},期望 v{vid}(时序错位)")
            if data is None:
                data = best[2]
        return data

    def _put(self, ch, out, pos, enter, data, who):
        vid, d, streams = out
        lanes = self.lanes
        k = pos - d * enter
        exp_c = (self._width - 1 - k) if d > 0 else k
        exp_list = self._expire[exp_c]
        for s in streams:
            key = (ch, d, s, k)
            entries = lanes.get(key)
            if entries is None:
                lanes[key] = [(pos, vid, data)]
                exp_list.append(key)
            else:
                for e in entries:
                    if e[0] == pos:
                        raise Hazard(f"{who} @ 第 {enter} 拍 位置 {pos}: stream {s} 同一时空点被写两次")
                entries.append((pos, vid, data))

    def _dry(self, ch, ins, a, op, who):
        """只核对时序的执行:SRAM 读前已初始化、影子缓冲容量与激活的 tile、MXM 累加器先清零再累加、
        链路收发;值编号、stream 时空点、端口容量照常在 run 里核对。数值一律不算。"""
        t = self.t
        if op == "tsp.read":
            if (ch, a["slice"], a["addr"]) not in self.sram:
                raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 读未初始化地址 {(ch, a['slice'], a['addr'])}")
        elif op == "tsp.write":
            self.sram[(ch, a["slice"], a["addr"])] = None
        elif op in ("tsp.install", "tsp.install4") and "tile" in a:
            pend = self.dry_pend[(ch, a["plane"])]
            if a["tile"] not in pend:
                if len(pend) >= t.shadow_depth:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 影子缓冲已满({t.shadow_depth} 个 tile 待激活)")
                pend.add(a["tile"])
        elif op == "tsp.activate" and "tile" in a:
            pend = self.dry_pend[(ch, a["plane"])]
            if a["tile"] not in pend:
                raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 激活的 tile {a['tile']} 没有装过")
            pend.discard(a["tile"])
        elif op in ("tsp.matvec", "tsp.matvec_out"):
            accs = self.dry_acc[(ch, a["plane"])]
            if "first" in a:
                accs.add(a["slot"])
            elif a["slot"] not in accs:
                raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 累加器 slot {a['slot']} 未初始化")
        elif op == "tsp.send":
            peer = t.link_peer(ch, a["link"])
            if peer is None:
                raise Hazard(f"{who}: 链路 {a['link']} 没有连接")
            self.links[(peer[0], peer[1], ins.cycle + t.c2c_ser + t.c2c_latency)] = (ins.link_out, None)
        elif op == "tsp.recv":
            got = self.links.pop((ch, a["link"], ins.cycle), None)
            if got is None or got[0] != ins.link_in:
                raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 链路 {a['link']} 上没有期望的数据 v{ins.link_in}")
        return None

    # ---------- 执行 ----------
    def run(self, binary: Binary) -> SimStats:
        t = self.t
        cap = t.port_capacity()
        lat = {"tsp.read": t.lat_mem_read, "tsp.read_ind": t.lat_mem_read, "tsp.matvec_out": t.lat_mxm,
               "tsp.vxm": t.lat_vxm, "tsp.recv": t.lat_recv, "tsp.temit": t.lat_sxm, "tsp.perm": t.lat_sxm}
        used = {}                                       # cycle -> {(ch, unit, port): count}(滑窗回收,避免大程序爆内存)
        busy = defaultdict(int)
        pos_cache = {}
        end = 0
        chips = set()
        cur_cycle = 0
        lanes = self.lanes
        expire = self._expire
        c2c_ser = t.c2c_ser
        dry = self.dry
        for ins in binary.instrs:
            cyc = ins.cycle
            if cyc > cur_cycle:                         # 回收已过去的周期端口表与已移出芯片的 stream 对角线
                if used or expire:
                    for ec in range(cur_cycle, cyc):
                        used.pop(ec, None)
                        ks = expire.pop(ec, None)
                        if ks is not None:
                            for ky in ks:
                                lanes.pop(ky, None)
                cur_cycle = cyc
            ch = ins.chip
            chips.add(ch)
            pt = ins.port
            op = ins.op
            a = ins.args
            dur = c2c_ser if (pt == "tx" or pt == "rx") else 1
            inc = a.get("alus", 1) if op == "tsp.vxm" else 1
            cp = cap[pt]
            u_key = (ch, ins.unit, pt)
            if dur == 1:
                uc = used.get(cyc)
                if uc is None:
                    used[cyc] = {u_key: inc}
                    nv = inc
                else:
                    nv = uc.get(u_key, 0) + inc
                    uc[u_key] = nv
                if nv > cp:
                    raise Hazard(f"芯片{ch}:{op}({ins.unit}) @ 第 {cyc} 拍: 端口 {pt} 超出容量 {cp}")
            else:
                for dc in range(dur):
                    cc = cyc + dc
                    uc = used.get(cc)
                    if uc is None:
                        used[cc] = {u_key: inc}
                        nv = inc
                    else:
                        nv = uc.get(u_key, 0) + inc
                        uc[u_key] = nv
                    if nv > cp:
                        raise Hazard(f"芯片{ch}:{op}({ins.unit}) @ 第 {cc} 拍: 端口 {pt} 超出容量 {cp}")
            busy[u_key] += dur
            pos = pos_cache.get(ins.unit)
            if pos is None:
                pos = pos_cache[ins.unit] = t.unit_pos(ins.unit)
            who = f"芯片{ch}:{op}({ins.unit})"
            opnd = [self._fetch(ch, x, pos, cyc, who) for x in ins.ins]
            result = None
            if dry:
                result = self._dry(ch, ins, a, op, who)
            elif op == "tsp.read" or op == "tsp.read_ind":
                addr = a["addr"] if op == "tsp.read" else a["base"] + self.idx[(ch, a["reg"])] * a["stride"]
                k = (ch, a["slice"], addr)
                if k not in self.sram:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 读未初始化地址 {k}")
                result = self.sram[k]
            elif op == "tsp.write":
                v = opnd[0]
                if "byte" in a:                        # 32 位值(4 条 stream)的一个字节平面
                    v = nm.int32_byte_plane(np.asarray(v, np.float32).view(np.int32), a["byte"])
                self.sram[(ch, a["slice"], a["addr"])] = np.asarray(v, np.int8)
            elif op in ("tsp.install", "tsp.install4"):
                pl = self.planes[(ch, a["plane"])]
                if "tile" in a:                        # 多个影子缓冲:每个待激活的 tile 一个,最多 shadow_depth 个
                    pend = pl.setdefault("pend", {})
                    if a["tile"] not in pend:
                        if len(pend) >= t.shadow_depth:
                            raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 影子缓冲已满({t.shadow_depth} 个 tile 待激活)")
                        pend[a["tile"]] = pl["active"].copy()
                    sh = pend[a["tile"]]
                else:
                    sh = pl["shadow"]
                if op == "tsp.install":
                    sh[a["row"]] = nm.units(opnd[0], a.get("fmt", "i8"))
                else:                                  # NVFP4:一个向量装两行
                    sh[a["row"]], sh[a["row"] + 1] = nm.nvfp4_row_units(opnd[0], opnd[1])
            elif op == "tsp.activate":
                pl = self.planes[(ch, a["plane"])]
                if "tile" in a:
                    if a["tile"] not in pl.get("pend", {}):
                        raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 激活的 tile {a['tile']} 没有装过")
                    pl["active"] = pl["pend"].pop(a["tile"])
                else:
                    pl["active"], pl["shadow"] = pl["shadow"], pl["active"].copy()
            elif op in ("tsp.matvec", "tsp.matvec_out"):
                pl = self.planes[(ch, a["plane"])]
                y = nm.units(opnd[0], a.get("fmt", "i8")) @ pl["active"]       # 整数单位精确累加
                if "first" in a:
                    pl["acc"][a["slot"]] = y
                elif a["slot"] not in pl["acc"]:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 累加器 slot {a['slot']} 未初始化")
                else:
                    pl["acc"][a["slot"]] = pl["acc"][a["slot"]] + y
                if op == "tsp.matvec_out":
                    result = pl["acc"][a["slot"]].copy()     # 精确的整数单位累加值(FP8 时可超过 32 位)
            elif op == "tsp.vxm":
                result = self._vxm(ch, a, opnd, who, ins.cycle)
            elif op == "tsp.route":
                logits = opnd[0]
                regs = [(a["reg0"] + j) % t.n_idx_regs for j in range(a["k"])]
                if "slot" in a:                        # 分数在 VXM 累加器里(indexer),操作数是有效位掩码;按位置 tile 流式取 top-k
                    key = nm.index_key(self.vacc[(ch, a["slot"])], opnd[0])[:a["n_experts"]]
                    prev = (None, None)
                    if "merge" in a:
                        prev = ([self.idx[(ch, r)] for r in regs], [self.ikey[(ch, r)] for r in regs])
                    pos, kk = nm.topk_merge(*prev, key, a["k"], a.get("off", 0))
                    for j, r in enumerate(regs):
                        self.idx[(ch, r)], self.ikey[(ch, r)], self.g[(ch, r)] = int(pos[j]), int(kk[j]), np.float32(0)
                else:
                    idx, g = nm.route(logits, a["k"], a["n_experts"], a["scale"])
                    for j, r in enumerate(regs):
                        self.idx[(ch, r)], self.g[(ch, r)] = int(idx[j]), g[j]
            elif op == "tsp.send":
                peer = t.link_peer(ch, a["link"])
                if peer is None:
                    raise Hazard(f"{who}: 链路 {a['link']} 没有连接")
                arrive = ins.cycle + t.c2c_ser + t.c2c_latency
                self.links[(peer[0], peer[1], arrive)] = (ins.link_out, opnd[0])
            elif op == "tsp.recv":
                got = self.links.pop((ch, a["link"], ins.cycle), None)
                if got is None or got[0] != ins.link_in:
                    raise Hazard(f"{who} @ 第 {ins.cycle} 拍: 链路 {a['link']} 上没有期望的数据 v{ins.link_in}")
                result = got[1]
            elif op == "tsp.tload":
                buf = self.tbuf[(ch, a["unit"])]
                if "first" in a:
                    buf[:] = 0
                buf[a["row"]] = nm.perm_apply(opnd, a["perm"]) if "perm" in a else opnd[0]
            elif op == "tsp.temit":
                result = self.tbuf[(ch, a["unit"])][:, a["col"]].copy()
            elif op == "tsp.perm":
                result = nm.perm_apply(opnd, a["perm"])
            else:
                raise Hazard(f"未知指令 {op}")
            done = ins.cycle + dur
            if ins.out is not None:
                enter = ins.cycle + lat[op]
                self._put(ch, ins.out, pos, enter, result, who)
                done = enter + 1
            end = max(end, done)
        if self.links:
            raise Hazard(f"有 {len(self.links)} 个链路上的向量没有被接收")
        return SimStats(end, len(binary.instrs), len(chips), dict(busy))

    # 这些 VXM 运算的前几个操作数是码字(依次按 fa、fb 的格式);16 位格式占两个操作数(hi、lo)
    _CODE_OPS = {"add2": 2, "mul2": 2, "rmsmul": 1, "lnmul": 1, "sqf": 1, "gprod": 2, "gmul": 1}

    def _vxm(self, ch, a, opnd, who, cycle):
        fn = a["fn"]
        if fn in self._CODE_OPS:
            ops, merged, i = list(opnd), [], 0
            for f in (a.get("fa", "i8"), a.get("fb", "i8"))[:self._CODE_OPS[fn]]:
                if f == "e4m3x2":
                    merged.append(nm.pair16(ops[i], ops[i + 1]))
                    i += 2
                else:
                    merged.append(ops[i])
                    i += 1
            opnd = merged + ops[i:]
        r = self._vxm_core(ch, a, opnd, who, cycle)
        if a.get("fo") == "e4m3x2" and r is not None:          # 16 位输出:按 part 取 hi 或 lo 字节平面
            return nm.plane16(r, a["part"])
        return r

    def _requant(self, ch, a, opnd, relu, use_r, fo, sh, who, cycle):
        """矩阵乘输出的重量化:opnd = [累加值, (bias 的 4 个字节平面), (逐通道 scale 的 4 个字节平面)]。"""
        acc, rest = opnd[0].astype(np.int64), list(opnd[1:])
        scales = None
        if "pc" in a:                                # 逐通道 scale:最后 4 个字节平面拼回 float32
            scales, rest = nm.float32_from_planes(rest[-4:]), rest[:-4]
        acc = acc.astype(np.float64) * sh
        if len(rest) == 4:                           # 带 bias:4 个字节平面拼回 int32,加在实数累加值上(FP8 时 MXM 单位是 2^-9)
            acc = acc + nm.int32_from_planes(rest).astype(np.int64)
        if use_r:                                    # norm 融进矩阵乘:乘上本芯片 slot 里每个 token 的 r
            st = self.attn.get((ch, a["slot"]))
            if st is None or "r" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: rms_r 的 r(slot {a['slot']})未就绪")
            acc = acc * np.asarray(st["r"], np.float32).astype(np.float64)
        if scales is not None:
            return nm.requant_pc(acc, scales, relu, fo)
        return nm.requant(acc, a["scale"], relu, fo)

    def _vxm_core(self, ch, a, opnd, who, cycle):
        fn = a["fn"]
        fa, fb, fo = a.get("fa", "i8"), a.get("fb", "i8"), a.get("fo", "i8")
        sh = 2.0 ** -a.get("ush", 0)                 # MXM 整数单位 -> 实数
        if fn in ("rqadd", "koadd", "pqadd"):         # 残差加融进矩阵乘输出:先按原样重量化(中间舍入不变),再加残差
            sa, sb, first, relu, use_r = a["fs"][0], a["fs"][1], a["fs"][2] > 0, a["fs"][3] > 0, a["fs"][4] > 0
            nr = 2 if fb == "e4m3x2" else 1
            core, res = list(opnd[:-nr]), opnd[-nr:]
            r = nm.pair16(*res) if nr == 2 else res[0]
            if fn == "rqadd":
                h = self._requant(ch, a, core, relu, use_r, fa, sh, who, cycle)
            else:
                acc = self.vacc[(ch, a["slot"])].astype(np.float64)
                if fn == "koadd":
                    if len(core) == 4:
                        acc = acc + nm.int32_from_planes(core).astype(np.int64) * a["scale"]
                    h = nm.requant(acc, 1.0, relu, fa)
                else:
                    scales, rest = (nm.float32_from_planes(core[-4:]), core[:-4]) if "pc" in a else (None, core)
                    if len(rest) == 4:
                        acc = acc + nm.int32_from_planes(rest).astype(np.int64)
                    if "rslot" in a:
                        st = self.attn.get((ch, a["rslot"]))
                        if st is None or "r" not in st:
                            raise Hazard(f"{who} @ 第 {cycle} 拍: rms_r 的 r(slot {a['rslot']})未就绪")
                        acc = acc * np.asarray(st["r"], np.float32).astype(np.float64)
                    if scales is not None:
                        h = nm.requant_pc(acc, scales, relu, fa)
                    else:
                        h = nm.requant(acc, a["scale"], relu, fa)
            return nm.add2(h, r, sa, sb, fa, fb, fo) if first else nm.add2(r, h, sa, sb, fb, fa, fo)
        if fn in ("requant", "requant_relu", "requant_r", "requant_r_relu"):
            return self._requant(ch, a, opnd, fn.endswith("_relu"), fn in ("requant_r", "requant_r_relu"), fo, sh, who, cycle)
        if fn == "rope":
            return nm.rope_apply(*opnd, fa=fa, fo=fo)
        if fn == "sqf":
            return nm.sq_fp(opnd[0], fa)
        if fn == "add2":
            return nm.add2(opnd[0], opnd[1], a["scale"], a["scale_b"], fa, fb, fo)
        if fn == "lut":
            return nm.lut(opnd[0], a["table"])
        if fn == "copy":
            return opnd[0]
        if fn == "gacc":
            key = (ch, a["slot"])
            if "first" not in a and key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: VXM 累加器 {a['slot']} 未初始化")
            self.vacc[key] = nm.gacc(None if "first" in a else self.vacc[key], self.g[(ch, a["reg"])], opnd[0])
            return None
        if fn == "gout":
            return nm.requant(self.vacc[(ch, a["slot"])], a["scale"])
        if fn == "mul2":
            return nm.mul2(opnd[0], opnd[1], a["scale"], fa, fb, fo)
        if fn in ("sqhi", "sqlo"):
            return nm.sq_split(opnd[0])[0 if fn == "sqhi" else 1]
        if fn == "rms":
            if "fa" in a:                            # FP8 输入:Σ(x²/SQ_SCALE 的 E4M3 码字)× SQ_SCALE
                ms = opnd[0].astype(np.float64) * sh * nm.SQ_SCALE
            else:
                ms = nm.ms_from_parts(opnd[0], opnd[1], a["lanes"])
            self.attn[(ch, a["slot"])] = {"r": nm.rms_r(ms, a["dim"], a["scale"], a["scale_b"])}
            return None
        if fn == "lnsx":                             # LayerNorm(int8):先存 Σx
            self.attn[(ch, a["slot"])] = {"sx": opnd[0].astype(np.int64)}
            return None
        if fn == "lnst":                             # LayerNorm 统计量:Σx²(两种做法同 RMSNorm)与 Σx
            if a.get("fa") == "e4m3x2":              # 16 位(双 E4M3):lnsx 先存 Σlo,lnst 收 Σx² 与 Σhi,合并精确 Σx
                st = self.attn.get((ch, a["slot"]))
                if st is None or "sx" not in st:
                    raise Hazard(f"{who} @ 第 {cycle} 拍: LayerNorm 的 Σx_lo {a['slot']} 未就绪")
                sq = opnd[0].astype(np.float64) * sh * nm.SQ_SCALE
                sx = (opnd[1].astype(np.int64) * 16 + st["sx"]).astype(np.float64) * 2.0 ** -(nm.UNIT_SHIFT["e4m3"] + 4)
                mu, r = nm.ln_stats(sx, sq, a["dim"], a["scale"], a["scale_b"], exact=False)
            elif "fa" in a:
                sq = opnd[0].astype(np.float64) * sh * nm.SQ_SCALE
                sx = opnd[1].astype(np.float64) * 2.0 ** -nm.UNIT_SHIFT[a["fa"]]
                mu, r = nm.ln_stats(sx, sq, a["dim"], a["scale"], a["scale_b"], exact=False)
            else:
                st = self.attn.get((ch, a["slot"]))
                if st is None or "sx" not in st:
                    raise Hazard(f"{who} @ 第 {cycle} 拍: LayerNorm 的 Σx {a['slot']} 未就绪")
                mu, r = nm.ln_stats(st["sx"], nm.ms_from_parts(opnd[0], opnd[1], a["lanes"]), a["dim"], a["scale"],
                                    a["scale_b"], exact=True)
            self.attn[(ch, a["slot"])] = {"mu": mu, "r": r}
            return None
        if fn == "lnmul":
            st = self.attn.get((ch, a["slot"]))
            if st is None or "mu" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: LayerNorm 状态 {a['slot']} 未初始化")
            return nm.ln_apply(opnd[0], opnd[1], opnd[2], st["mu"], st["r"], a["scale"], a["scale_b"], fa, fo)
        if fn == "rmsmul":
            st = self.attn.get((ch, a["slot"]))
            if st is None or "r" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: RMSNorm 状态 {a['slot']} 未初始化")
            return nm.rms_apply(opnd[0], opnd[1], st["r"], a["scale"], fa, fo)
        if fn == "gprod":                            # Engram 门控:逐元素乘积 -> E4M3
            return nm.gate_prod(opnd[0], opnd[1], fa, fb)
        if fn == "gate":                             # Σ 乘积(经全 1 矩阵求和并广播)-> 门 g 存进 slot
            self.attn[(ch, a["slot"])] = {"g": nm.gate_val(opnd[0], a["ush"], a["scale"])}
            return None
        if fn == "gmul":
            st = self.attn.get((ch, a["slot"]))
            if st is None or "g" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: Engram 门 {a['slot']} 未就绪")
            return nm.gate_apply(opnd[0], st["g"], a["scale"], fa, fo)
        if fn == "conv":
            K = len(opnd) // 2
            fs = a["fs"]
            return nm.conv_apply(opnd[:K], opnd[K:], fs[0], fs[1], fs[2], fs[3] > 0, fa, fo)
        if fn in ("cacc", "cfin"):                   # 分组卷积:各组经累加器 slot 接力,最后一组输出
            K, fs, key = len(opnd) // 2, a["fs"], (ch, a["slot"])
            if "first" not in a and key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 卷积累加器 {a['slot']} 未初始化")
            acc = nm.conv_acc(None if "first" in a else self.vacc[key], opnd[:K], opnd[K:], fs[0], fs[1], fa)
            if fn == "cacc":
                self.vacc[key] = acc
                return None
            return nm.conv_out(acc, fs[2], fs[3] > 0, fo)
        if fn.startswith("gdn_"):
            return self._gdn(ch, fn, a, opnd, who, cycle)
        if fn == "iacc":                             # indexer:acc += w_h·ReLU(分数)
            key = (ch, a["slot"])
            if "first" not in a and key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: indexer 累加器 {a['slot']} 未初始化")
            self.vacc[key] = nm.index_acc(None if "first" in a else self.vacc[key], opnd[0], a.get("ush", 0),
                                          a["fs"][0], a["fs"][1])
            return None
        if fn == "ikey":                             # float32 分数 -> 保序整数键(无效位置最小)
            return nm.index_key(self.vacc[(ch, a["slot"])], opnd[0])
        if fn == "sum":
            return np.clip(np.sum([np.asarray(v, np.int16) for v in opnd], axis=0), -128, 127).astype(np.int8)
        if fn == "kstore":                           # 行切分(低精度部分和):精确部分和 × scale(可选 × r),编码成 fb 格式,解码值存进 slot
            sc = nm.float32_from_planes(opnd[1:5]).astype(np.float64) if "pc" in a else a["scale"]
            v = np.asarray(opnd[0]).astype(np.int64).astype(np.float64) * sh * sc
            if "rslot" in a:
                st = self.attn.get((ch, a["rslot"]))
                if st is None or "r" not in st:
                    raise Hazard(f"{who} @ 第 {cycle} 拍: rms_r 的 r(slot {a['rslot']})未就绪")
                v = v * np.asarray(st["r"], np.float32).astype(np.float64)
            self.vacc[(ch, a["slot"])] = nm.decode(nm.encode(v / a["fs"][0], fb), fb).astype(np.float32)   # 先除以余量 H
            return None
        if fn == "kplane":                           # 低精度部分和的第 dim 个字节平面(e4m3x2:0 = hi,1 = lo)
            code = nm.encode(self.vacc[(ch, a["slot"])].astype(np.float64), fb)
            return nm.plane16(code, a["dim"]) if fb == "e4m3x2" else code
        if fn == "kadd":                             # 归约:slot += 一段解码后的部分和(float32,按段的顺序)
            key = (ch, a["slot"])
            code = nm.pair16(opnd[0], opnd[1]) if fb == "e4m3x2" else opnd[0]
            val = (nm.decode(code, fb) * a["fs"][0]).astype(np.float32)          # 乘回余量 H(2 的幂,精确)
            if "first" in a:
                self.vacc[key] = val
            elif key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 行切分累加器 {a['slot']} 未初始化")
            else:
                self.vacc[key] = (self.vacc[key] + val).astype(np.float32)
            return None
        if fn in ("kout", "kout_relu"):
            acc = self.vacc[(ch, a["slot"])].astype(np.float64)
            if len(opnd) == 4:
                acc = acc + nm.int32_from_planes(opnd).astype(np.int64) * a["scale"]
            return nm.requant(acc, 1.0, fn == "kout_relu", fo)
        if fn == "fstore":                           # 行切分:本段部分和(MXM 整数单位)舍入成 float32 存进累加器 slot
            self.vacc[(ch, a["slot"])] = (np.asarray(opnd[0]).astype(np.int64).astype(np.float64) * sh).astype(np.float32)
            return None
        if fn == "padd":                             # 行切分:累加器 += 一段的 float32 部分和(4 个字节平面),按段的顺序
            key, val = (ch, a["slot"]), nm.float32_from_planes(opnd)
            if "first" in a:
                self.vacc[key] = val
            elif key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 行切分累加器 {a['slot']} 未初始化")
            else:
                self.vacc[key] = (self.vacc[key] + val).astype(np.float32)
            return None
        if fn in ("prq", "prq_relu"):                # 行切分:各段加完之后重量化(可带 bias / 逐通道 scale 的 4 个字节平面与 fold_norm 的 rslot)
            acc = self.vacc[(ch, a["slot"])].astype(np.float64)
            scales, rest = (nm.float32_from_planes(opnd[-4:]), opnd[:-4]) if "pc" in a else (None, opnd)
            if len(rest) == 4:
                acc = acc + nm.int32_from_planes(rest).astype(np.int64)
            if "rslot" in a:
                st = self.attn.get((ch, a["rslot"]))
                if st is None or "r" not in st:
                    raise Hazard(f"{who} @ 第 {cycle} 拍: rms_r 的 r(slot {a['rslot']})未就绪")
                acc = acc * np.asarray(st["r"], np.float32).astype(np.float64)
            if scales is not None:
                return nm.requant_pc(acc, scales, fn == "prq_relu", fo)
            return nm.requant(acc, a["scale"], fn == "prq_relu", fo)
        if fn == "accp":                             # 累加器 slot(float32)的第 dim 个字节平面(专家张量并行的部分和)
            key = (ch, a["slot"])
            if key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 累加器 {a['slot']} 未初始化")
            return nm.f32_plane(self.vacc[key], a["dim"])
        if fn == "accadd":                           # 累加器 += 另一颗芯片送来的 float32 部分和(4 个字节平面)
            key = (ch, a["slot"])
            if key not in self.vacc:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 累加器 {a['slot']} 未初始化")
            self.vacc[key] = (self.vacc[key] + nm.float32_from_planes(opnd)).astype(np.float32)
            return None
        if fn == "lsep":                             # 本段 lse 的第 dim 个字节平面
            st = self.attn.get((ch, a["slot"]))
            if st is None or "le" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: softmax 状态 {a['slot']} 未初始化")
            return nm.f32_plane(nm.lse_of(st["m"], st["le"]), a["dim"])
        if fn == "spm":                              # 合并:每个 query 的 max 与 Σexp
            S = len(opnd) // 4
            M, s = nm.sp_stats([nm.float32_from_planes(opnd[4 * i:4 * i + 4]) for i in range(S)])
            self.attn[(ch, a["slot"])] = {"spM": M, "spS": s}
            return None
        if fn == "spw":                              # 第 i 段的 int8 合并权重
            st = self.attn.get((ch, a["slot"]))
            if st is None or "spM" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 合并状态 {a['slot']} 未初始化")
            return nm.sp_weight(nm.float32_from_planes(opnd[:4]), st["spM"], st["spS"])
        if fn == "spcomb":                           # 各段输出按广播后的权重合并
            S = len(opnd) // 2
            return nm.sp_combine(opnd[:S], opnd[S:], fa, fo)
        if fn == "lsum":                             # l = Σe(全 1 矩阵求和后每个 lane 相同)
            self.attn[(ch, a["slot"])] = {"l": np.asarray(opnd[0], np.int64)}
            return None
        if fn == "anorm":                            # AV 之后归一化
            st = self.attn.get((ch, a["slot"]))
            if st is None or "l" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: 注意力归一化因子 slot {a['slot']} 未初始化")
            return nm.anorm(opnd[0], a.get("ush", 0), st["l"], a["scale"], fo)
        if fn in ("smax", "ssum", "sprob", "sexp"):
            k = a["nparts"]
            z = nm.score_z([p.astype(np.float64) * sh for p in opnd[:k]], a["scale"])
            mask = opnd[k] if "masked" in a else np.ones_like(z, np.int8)
            key = (ch, a["slot"])
            st = self.attn.setdefault(key, {})
            if fn != "smax" and "m" not in st:
                raise Hazard(f"{who} @ 第 {cycle} 拍: softmax 状态 {a['slot']} 未初始化")
            if fn == "smax":
                st["m"] = nm.smax(None if "first" in a else st["m"], z, mask)
                return None
            if fn == "sexp":                     # 同时累加本段的 Σe(序列并行合并时算 lse 用)
                e = nm.sexp(z, st["m"], mask)
                st["le"] = e.astype(np.float32) if "first" in a else (st["le"] + e.astype(np.float32)).astype(np.float32)
                return e
            if fn == "ssum":
                st["l"] = nm.ssum(None if "first" in a else st["l"], z, st["m"], mask)
                return None
            return nm.sprob(z, st["m"], st["l"], mask)
        raise Hazard(f"未知 VXM 函数 {fn}")


def _gdn_slots(sim, ch, base, idx, who, cycle):
    try:
        return [sim.vacc[(ch, base + j)] for j in idx]
    except KeyError:
        raise Hazard(f"{who} @ 第 {cycle} 拍: Gated DeltaNet 累加器 slot {base} 未初始化") from None


def _gdn(self, ch, fn, a, opnd, who, cycle):
    """Gated DeltaNet 的 VXM 运算。slot 基址起依次是:u, w, |k|², |q|², q·k, α, β, rk·δ, o。"""
    s, fs, fa, fb = a["slot"], a["fs"], a.get("fa", "i8"), a.get("fb", "i8")
    put = lambda j, v: self.vacc.__setitem__((ch, s + j), v)            # noqa: E731
    if fn == "gdn_acc":
        prev = None if "first" in a else _gdn_slots(self, ch, s, range(5), who, cycle)
        new = nm.gdn_acc(prev, nm.gdn_val(opnd[0], fa, fs[0]), nm.gdn_val(opnd[1], fb, fs[1]),
                         nm.float32_from_planes(opnd[2:6]))
        for j, v in enumerate(new):
            put(j, v)
        return None
    if fn == "gdn_gate":
        al, be = nm.gdn_gate(nm.gdn_val(opnd[0], fa, fs[0]), nm.gdn_val(opnd[1], fb, fs[1]),
                             nm.float32_from_planes(opnd[2:6]), nm.float32_from_planes(opnd[6:10]))
        put(5, al)
        put(6, be)
        return None
    if fn == "gdn_mix":
        acc = _gdn_slots(self, ch, s, range(5), who, cycle)
        al, be = _gdn_slots(self, ch, s, (5, 6), who, cycle)
        dsc, o = nm.gdn_mix(acc, al, be, nm.gdn_val(opnd[0], fa, fs[0]), int(fs[1]))
        put(7, dsc)
        put(8, o)
        return None
    if fn == "gdn_sq":
        return nm.gdn_sq(_gdn_slots(self, ch, s, (8,), who, cycle)[0], fs[0])
    if fn == "gdn_norm":
        (o,) = _gdn_slots(self, ch, s, (8,), who, cycle)
        return nm.gdn_norm(o, opnd[0], a.get("ush", 0), opnd[1], fa, fs[3], opnd[2], fs[4], fs[0], fs[1], int(fs[2]),
                           fs[5], a.get("fo", "i8"))
    if fn == "gdn_upd":
        al, dsc = _gdn_slots(self, ch, s, (5, 7), who, cycle)
        return nm.gdn_upd(nm.float32_from_planes(opnd[1:5]), nm.gdn_val(opnd[0], fa, fs[0]), al, dsc)
    raise Hazard(f"未知 VXM 函数 {fn}")


Simulator._gdn = _gdn


def write_chrome_trace(binary: Binary, path: str):
    """导出 Chrome/Perfetto 时间线:1 拍 = 1 us 显示单位;每颗芯片一个进程,每个功能单元一行。"""
    ev = [{"name": i.op.replace("tsp.", ""), "ph": "X", "ts": i.cycle, "dur": 1,
           "pid": f"chip{i.chip}", "tid": i.unit, "args": {k: str(v) for k, v in i.args.items()}}
          for i in binary.instrs]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"traceEvents": ev, "displayTimeUnit": "ns"}, f)
