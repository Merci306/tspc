"""轻量 ISA IR(FastOp / FastProgram):降级与调度默认直出轻量 Python 对象,不再为百万条指令构造 xDSL Operation / Block / Attribute。

只在需要打印或导出 xDSL IR(--print-isa / emit_ir=True / LowerToISA pass)时,才由 materialize_program()
把 FastProgram 物化成 tsp.program(xDSL IR)。数值与时序与 xDSL IR 路径逐拍逐字节完全一致。
"""
from dataclasses import dataclass

from xdsl.dialects.builtin import ArrayAttr, DenseArrayBase, IntegerAttr, f32, f64, i8, i32, i64

from .dialect import (
    ActivateOp, Install4Op, InstallOp, MatvecOp, MatvecOutOp, OutputOp, PermOp, PreloadOp, ProgramOp,
    ReadIndOp, ReadOp, RecvOp, RouteOp, SendOp, TEmitOp, TLoadOp, VxmOp, WriteOp, _i, _ints, _s, vec,
)

# 15 种 ISA 指令的整数标签(比 type() / isinstance() 比较快得多,避免每条指令建属性字典)
OP_READ = 0
OP_READ_IND = 1
OP_WRITE = 2
OP_INSTALL = 3
OP_INSTALL4 = 4
OP_ACTIVATE = 5
OP_MATVEC = 6
OP_MATVEC_OUT = 7
OP_VXM = 8
OP_ROUTE = 9
OP_TLOAD = 10
OP_TEMIT = 11
OP_PERM = 12
OP_SEND = 13
OP_RECV = 14
OP_INSTALL_TILE = 15

OP_NAMES = (
    "tsp.read", "tsp.read_ind", "tsp.write", "tsp.install", "tsp.install4", "tsp.activate",
    "tsp.matvec", "tsp.matvec_out", "tsp.vxm", "tsp.route", "tsp.tload", "tsp.temit", "tsp.perm",
    "tsp.send", "tsp.recv", "tsp.install",
)

OP_PORTS = (
    "rd", "rd", "wr", "install", "install", "activate",
    "mv", "mv", "alu", "alu", "tload", "temit", "perm",
    "tx", "rx", "install",
)

MXM_NAMES = tuple(f"MXM{i}" for i in range(64))
LINK_NAMES = tuple(f"L{i}" for i in range(64))

FLAG_RES = 1
FLAG_LINK = 2
FLAG_F32 = 4

_EMPTY = ()


def mxm_name(plane: int) -> str:
    return MXM_NAMES[plane] if plane < 64 else f"MXM{plane}"


def link_name(link: int) -> str:
    return LINK_NAMES[link] if link < 64 else f"L{link}"


class FastOp:
    """单条轻量 ISA 指令:无 __dict__,99% 的指令(read / install / activate / matvec / write)不分配 args 字典。
    每条 TSP ISA 指令至多有一个结果,所以 FastOp 实例本身即作为操作数引用传递。"""
    __slots__ = (
        "kind",     # int: OP_*
        "chip",     # int
        "unit",     # str: "W0", "MXM0", "VXM", "L0", "SXM_W", ...
        "a0",       # 主参数 0: slice / plane / fn / reg0 / sxm_unit / link
        "a1",       # 主参数 1: addr / reg / row / slot / k / col
        "a2",       # 主参数 2: byte / tile / first / base / rslot / route_slot
        "extra",    # None(热路径) | fmt str | stride int | perm list | route tuple | vxm args dict
        "ins",      # tuple[FastOp, ...]
        "width",    # int: stream 条数(0 / 1 / 4)
        "flags",    # int: FLAG_RES | FLAG_LINK | FLAG_F32
        "src",      # int: 来源张量层节点号
        "user0",    # FastOp | None: 第一个消费者(单消费者时不建列表)
        "users",    # list[FastOp] | None: 多消费者时才建列表
        "cycle",    # int: 发射周期(-1 = 未调度)
        "dir",      # int: +1 / -1
        "streams",  # tuple[int, ...] | None
        "vid",      # int: emit 时的值编号
    )

    def __init__(self, kind: int, chip: int, unit: str, a0, a1=0, a2=-1, extra=None,
                 ins=_EMPTY, width: int = 0, flags: int = 0, src: int = 0):
        self.kind = kind
        self.chip = chip
        self.unit = unit
        self.a0 = a0
        self.a1 = a1
        self.a2 = a2
        self.extra = extra
        self.ins = ins
        self.width = width
        self.flags = flags
        self.src = src
        self.user0 = None
        self.users = None
        self.cycle = -1
        self.dir = 0
        self.streams = None
        self.vid = -1

    @property
    def res(self):
        return self

    @property
    def name(self) -> str:
        return OP_NAMES[self.kind]

    def to_args(self) -> dict:
        """转换成模拟器 Instr.args 所用的普通 Python 字典(口径与 sim._pyval 完全一致)。"""
        k = self.kind
        if k == OP_READ:
            return {"slice": self.a0, "addr": self.a1}
        if k == OP_INSTALL:
            d = {"plane": self.a0, "row": self.a1}
            if self.extra is not None:
                d["fmt"] = self.extra
            if self.a2 >= 0:
                d["tile"] = self.a2
            return d
        if k == OP_INSTALL4:
            d = {"plane": self.a0, "row": self.a1}
            if self.a2 >= 0:
                d["tile"] = self.a2
            return d
        if k == OP_ACTIVATE:
            d = {"plane": self.a0}
            if self.a2 >= 0:
                d["tile"] = self.a2
            return d
        if k == OP_MATVEC or k == OP_MATVEC_OUT:
            d = {"plane": self.a0, "slot": self.a1}
            if self.a2:
                d["first"] = True
            if self.extra is not None:
                d["fmt"] = self.extra
            return d
        if k == OP_WRITE:
            d = {"slice": self.a0, "addr": self.a1}
            if self.a2 >= 0:
                d["byte"] = self.a2
            return d
        if k == OP_VXM:
            return self.extra
        if k == OP_SEND or k == OP_RECV:
            return {"link": self.a0}
        if k == OP_READ_IND:
            return {"slice": self.a0, "base": self.a2, "stride": self.extra, "reg": self.a1}
        if k == OP_ROUTE:
            n_e, sc, off, merge = self.extra
            d = {"k": self.a1, "n_experts": n_e, "scale": sc, "reg0": self.a0}
            if self.a2 >= 0:
                d["slot"] = self.a2
            if off:
                d["off"] = off
            if merge:
                d["merge"] = True
            return d
        if k == OP_TLOAD:
            d = {"unit": self.a0, "row": self.a1}
            if self.extra is not None:
                d["perm"] = self.extra
            if self.a2:
                d["first"] = True
            return d
        if k == OP_TEMIT:
            return {"unit": self.a0, "col": self.a1}
        if k == OP_PERM:
            return {"unit": self.a0, "perm": self.extra}
        raise ValueError(f"未知 FastOp 标签 {k}")


@dataclass
class FastProgram:
    name: str
    vl: int
    ops: list          # list[FastOp]
    preloads: list     # [(chip, slice, addr, tensor, index_tuple, byte, xform)]
    outputs: list      # [(chip, slice, addr, tensor, index_tuple, shape_tuple, byte)]
    node_kinds: list   # list[str]
    sram_bytes: int
    n_chips: int
    makespan: int = -1
    written_addrs: frozenset | None = None
    n_instr: int = 0


def emit_fast(fp: FastProgram):
    """把已调度的 FastProgram 直接转成扁平指令表 Binary(零 xDSL IR 开销)。"""
    from operator import attrgetter
    from .sim import Binary, Instr

    ops = fp.ops
    ports = OP_PORTS
    names = OP_NAMES
    instrs = []
    append = instrs.append
    next_vid = 0
    for op in ops:
        k = op.kind
        if op.cycle < 0:
            raise ValueError(f"{names[k]} 没有 cycle:先运行调度")
        if k == OP_INSTALL_TILE:
            rows_loc, f_norm, rd_cycs, inst_cycs, row_st = op.extra
            ch, pl, t_id, d, src, u_mxm = op.chip, op.a0, op.a2, op.dir, op.src, op.unit
            base_ia = {"plane": pl}
            if f_norm is not None:
                base_ia["fmt"] = f_norm
            if t_id >= 0:
                base_ia["tile"] = t_id
            for r, ((s, a), cr, ci, st) in enumerate(zip(rows_loc, rd_cycs, inst_cycs, row_st)):
                rv = next_vid
                next_vid += 1
                st_l = [st]
                ia = dict(base_ia)
                ia["row"] = r
                append(Instr(cr, ch, s, "rd", "tsp.read", {"slice": s, "addr": a}, [], (rv, d, st_l), None, None, src))
                append(Instr(ci, ch, u_mxm, "install", "tsp.install", ia, [(rv, d, st_l)], None, None, None, src))
            continue
        ins = []
        link_in = None
        for p in op.ins:
            if p.flags & FLAG_LINK:
                link_in = p.vid
            else:
                ins.append((p.vid, p.dir, list(p.streams)))
        out = None
        link_out = None
        if op.flags & FLAG_RES:
            rv = next_vid
            next_vid += 1
            op.vid = rv
            if op.flags & FLAG_LINK:
                link_out = rv
            else:
                out = (rv, op.dir, list(op.streams))
        append(Instr(op.cycle, op.chip, op.unit, ports[k], names[k],
                     op.to_args(), ins, out, link_in, link_out, op.src))
    instrs.sort(key=attrgetter("cycle"))
    return Binary(instrs, list(fp.preloads), list(fp.outputs), list(fp.node_kinds))


def materialize_program(fp: FastProgram) -> ProgramOp:
    """按需把 FastProgram 物化成 xDSL tsp.program(--print-isa / emit_ir=True / LowerToISA)。"""
    prog = ProgramOp(fp.name)
    blk = prog.body.block
    vl = fp.vl
    for (chip, s, a, name, index, byte, xform) in fp.preloads:
        blk.add_op(PreloadOp(s, a, name, index, chip=chip, byte=byte, xform=xform))
    val_map = {}
    for op in fp.ops:
        k = op.kind
        ch = op.chip
        if k == OP_INSTALL_TILE:
            rows_loc, f_norm, rd_cycs, inst_cycs, row_st = op.extra
            pl, t_id, d, src = op.a0, op.a2, op.dir, op.src
            sched = rd_cycs is not None
            for r, (s, a) in enumerate(rows_loc):
                rd = ReadOp(s, a, vl, chip=ch)
                rd.attributes["src"] = _i(src)
                if sched:
                    rd.attributes["cycle"] = _i(rd_cycs[r])
                    rd.attributes["dir"] = _i(d)
                    rd.attributes["streams"] = _ints((row_st[r],))
                blk.add_op(rd)
                inst = InstallOp(rd.results[0], pl, r, chip=ch, fmt=f_norm)
                if t_id >= 0:
                    inst.properties["tile"] = _i(t_id)
                inst.attributes["src"] = _i(src)
                if sched:
                    inst.attributes["cycle"] = _i(inst_cycs[r])
                blk.add_op(inst)
            continue
        ins = [val_map[p] for p in op.ins]
        if k == OP_READ:
            xop = ReadOp(op.a0, op.a1, vl, chip=ch)
        elif k == OP_READ_IND:
            xop = ReadIndOp(op.a0, op.a2, op.extra, op.a1, vl, chip=ch)
        elif k == OP_WRITE:
            xop = WriteOp(ins[0], op.a0, op.a1, chip=ch, byte=op.a2 if op.a2 >= 0 else None)
        elif k == OP_INSTALL:
            xop = InstallOp(ins[0], op.a0, op.a1, chip=ch, fmt=op.extra)
            if op.a2 >= 0:
                xop.properties["tile"] = _i(op.a2)
        elif k == OP_INSTALL4:
            xop = Install4Op(ins[0], ins[1], op.a0, op.a1, chip=ch)
            if op.a2 >= 0:
                xop.properties["tile"] = _i(op.a2)
        elif k == OP_ACTIVATE:
            xop = ActivateOp(op.a0, chip=ch)
            if op.a2 >= 0:
                xop.properties["tile"] = _i(op.a2)
        elif k == OP_MATVEC:
            xop = MatvecOp(ins[0], op.a0, op.a1, bool(op.a2), chip=ch, fmt=op.extra)
        elif k == OP_MATVEC_OUT:
            xop = MatvecOutOp(ins[0], op.a0, op.a1, bool(op.a2), vl, chip=ch, fmt=op.extra)
        elif k == OP_VXM:
            kw = {}
            for ak, av in op.extra.items():
                if ak == "fn":
                    continue
                if ak == "table":
                    kw[ak] = DenseArrayBase.from_list(i8, [int(x) for x in av])
                elif ak == "fs":
                    kw[ak] = DenseArrayBase.from_list(f64, [float(x) for x in av])
                else:
                    kw[ak] = av
            rt = None
            if op.flags & FLAG_RES:
                rt = vec(f32, vl) if (op.flags & FLAG_F32) else vec(i8, vl)
            xop = VxmOp(ins, op.a0, rt, chip=ch, **kw)
        elif k == OP_ROUTE:
            n_e, sc, off, merge = op.extra
            xop = RouteOp(ins[0], op.a1, n_e, sc, op.a0, chip=ch,
                          slot=op.a2 if op.a2 >= 0 else None, off=off, merge=merge)
        elif k == OP_TLOAD:
            pm = DenseArrayBase.from_list(i32, [int(x) for x in op.extra]) if op.extra is not None else None
            xop = TLoadOp(ins, op.a0, op.a1, pm, bool(op.a2), chip=ch)
        elif k == OP_TEMIT:
            xop = TEmitOp(op.a0, op.a1, vl, chip=ch)
        elif k == OP_PERM:
            pm = DenseArrayBase.from_list(i32, [int(x) for x in op.extra])
            xop = PermOp(ins, op.a0, pm, vl, chip=ch)
        elif k == OP_SEND:
            xop = SendOp(ins[0], op.a0, chip=ch)
        elif k == OP_RECV:
            xop = RecvOp(ins[0], op.a0, vl, chip=ch)
        else:
            raise ValueError(f"未知 FastOp 标签 {k}")
        xop.attributes["src"] = _i(op.src)
        if op.cycle >= 0:
            xop.attributes["cycle"] = _i(op.cycle)
        if op.streams is not None:
            xop.attributes["dir"] = _i(op.dir)
            xop.attributes["streams"] = _ints(op.streams)
        blk.add_op(xop)
        if op.flags & FLAG_RES:
            val_map[op] = xop.results[0]
    for (chip, s, a, name, index, shape, byte) in fp.outputs:
        blk.add_op(OutputOp(s, a, name, index, chip=chip, byte=byte,
                            shape=ArrayAttr([IntegerAttr(x, i64) for x in shape])))
    prog.attributes["node_kinds"] = ArrayAttr([_s(k) for k in fp.node_kinds])
    prog.attributes["sram_bytes_used"] = IntegerAttr(fp.sram_bytes, i64)
    prog.attributes["n_chips"] = IntegerAttr(fp.n_chips, i64)
    if fp.makespan >= 0:
        prog.attributes["makespan"] = IntegerAttr(fp.makespan, i64)
    return prog
