"""tsp 方言(xDSL 实现,文本格式与 MLIR 兼容)。

两层:
  * tensor 层:  tsp.requant           —— 补充 linalg 没有的 int32->int8 重量化
  * ISA 层:     tsp.program 里的每个 op 对应一条硬件指令;SSA 值 = stream 上流动的向量
                (vector<320xi8> 占 1 条 stream,vector<320xi32> 占 4 条)
                host 接口: tsp.preload(运行前写进 SRAM 的数据)、tsp.output(运行后从 SRAM 取回)

调度 pass 运行后,每条指令多出可丢弃属性:
  cycle   = 发射周期
  dir     = 结果向量的流动方向(+1 东 / -1 西)
  streams = 结果占用的 stream 编号
"""
from xdsl.dialects.builtin import (
    ArrayAttr, FloatAttr, IntegerAttr, StringAttr, TensorType, UnitAttr, VectorType,
    Float64Type, i8, i32, i64,
)
from xdsl.ir import Block, Dialect, Region
from xdsl.irdl import (
    IRDLOperation, irdl_op_definition, operand_def, opt_prop_def, prop_def,
    region_def, result_def, traits_def, var_operand_def,
)
from xdsl.traits import NoTerminator


def vec(elem=i8, vl=320):
    return VectorType(elem, [vl])


def _i(v: int) -> IntegerAttr:
    return IntegerAttr(v, i64)


# ======================= tensor 层 =======================
@irdl_op_definition
class RequantOp(IRDLOperation):
    """y = clip(rint(x * scale), -128, 127),可选 relu。"""
    name = "tsp.requant"
    inp = operand_def(TensorType)
    res = result_def(TensorType)
    scale = prop_def(FloatAttr)
    relu = opt_prop_def(UnitAttr)


# ======================= ISA 层 =======================
@irdl_op_definition
class ProgramOp(IRDLOperation):
    """一颗芯片的完整程序(直线代码,无分支)。"""
    name = "tsp.program"
    body = region_def("single_block")
    sym_name = prop_def(StringAttr)
    traits = traits_def(NoTerminator())

    def __init__(self, name: str):
        super().__init__(regions=[Region(Block())], properties={"sym_name": StringAttr(name)})


@irdl_op_definition
class PreloadOp(IRDLOperation):
    """host 在运行前把 tensor[index] 这一行(320 个元素)写到 slice[addr]。"""
    name = "tsp.preload"
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    tensor = prop_def(StringAttr)
    index = prop_def(ArrayAttr)          # [b_or_row, col_tile]

    def __init__(self, slice_: str, addr: int, tensor: str, index: tuple[int, ...]):
        super().__init__(properties={
            "slice": StringAttr(slice_), "addr": _i(addr), "tensor": StringAttr(tensor),
            "index": ArrayAttr([_i(x) for x in index])})


@irdl_op_definition
class OutputOp(IRDLOperation):
    """运行结束后 host 从 slice[addr] 取回 tensor[index]。"""
    name = "tsp.output"
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    tensor = prop_def(StringAttr)
    index = prop_def(ArrayAttr)

    def __init__(self, slice_: str, addr: int, tensor: str, index: tuple[int, ...]):
        super().__init__(properties={
            "slice": StringAttr(slice_), "addr": _i(addr), "tensor": StringAttr(tensor),
            "index": ArrayAttr([_i(x) for x in index])})


@irdl_op_definition
class ReadOp(IRDLOperation):
    """MEM slice 读一个向量,放上 stream。"""
    name = "tsp.read"
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, slice_: str, addr: int, vl: int = 320):
        super().__init__(properties={"slice": StringAttr(slice_), "addr": _i(addr)},
                         result_types=[vec(i8, vl)])


@irdl_op_definition
class WriteOp(IRDLOperation):
    """从 stream 取一个向量,写进 MEM slice。"""
    name = "tsp.write"
    val = operand_def(VectorType)
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)

    def __init__(self, val, slice_: str, addr: int):
        super().__init__(operands=[val], properties={"slice": StringAttr(slice_), "addr": _i(addr)})


@irdl_op_definition
class InstallOp(IRDLOperation):
    """把一行权重装进 MXM plane 的影子缓冲(shadow buffer)第 row 行。"""
    name = "tsp.install"
    val = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    row = prop_def(IntegerAttr)

    def __init__(self, val, plane: int, row: int):
        super().__init__(operands=[val], properties={"plane": _i(plane), "row": _i(row)})


@irdl_op_definition
class ActivateOp(IRDLOperation):
    """交换影子缓冲与工作缓冲:装好的权重从这一拍起生效(双缓冲)。"""
    name = "tsp.activate"
    plane = prop_def(IntegerAttr)

    def __init__(self, plane: int):
        super().__init__(properties={"plane": _i(plane)})


@irdl_op_definition
class MatvecOp(IRDLOperation):
    """acc[slot] (+)= x @ W_active,不输出(K 方向累加的中间步)。"""
    name = "tsp.matvec"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)

    def __init__(self, x, plane: int, slot: int, first: bool):
        props = {"plane": _i(plane), "slot": _i(slot)}
        if first:
            props["first"] = UnitAttr()
        super().__init__(operands=[x], properties=props)


@irdl_op_definition
class MatvecOutOp(IRDLOperation):
    """acc[slot] (+)= x @ W_active,并把 int32 结果放上 stream(K 方向最后一步)。"""
    name = "tsp.matvec_out"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    res = result_def(VectorType)

    def __init__(self, x, plane: int, slot: int, first: bool, vl: int = 320):
        props = {"plane": _i(plane), "slot": _i(slot)}
        if first:
            props["first"] = UnitAttr()
        super().__init__(operands=[x], properties=props, result_types=[vec(i32, vl)])


@irdl_op_definition
class VxmOp(IRDLOperation):
    """VXM 逐元素运算。fn ∈ {requant, requant_relu, add}。"""
    name = "tsp.vxm"
    ins = var_operand_def(VectorType)
    fn = prop_def(StringAttr)
    scale = opt_prop_def(FloatAttr)
    res = result_def(VectorType)

    def __init__(self, ins, fn: str, result_type, scale: float | None = None):
        props = {"fn": StringAttr(fn)}
        if scale is not None:
            props["scale"] = FloatAttr(scale, Float64Type())
        super().__init__(operands=[list(ins)], properties=props, result_types=[result_type])


ISA_OPS = (ReadOp, WriteOp, InstallOp, ActivateOp, MatvecOp, MatvecOutOp, VxmOp)
TSP = Dialect("tsp", [RequantOp, ProgramOp, PreloadOp, OutputOp, *ISA_OPS], [])
