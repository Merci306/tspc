"""tsp 方言(xDSL 实现,文本格式与 MLIR 兼容)。

两层:
  * tensor 层:补充 linalg 里没有、但 int8 推理需要的算子
        tsp.requant   int32 -> int8 重量化(可选 relu)
        tsp.add       两个 int8 张量按各自 scale 相加(残差)
        tsp.lut       int8 查表(GELU / SiLU 等非线性)
        tsp.moe_ffn   MoE FFN:gate -> top-k 路由 -> k 个专家 FFN -> 按 gate 权重合并
  * ISA 层:tsp.program 里每个 op 对应一条硬件指令;SSA 值 = stream 上流动的向量
        vector<320xi8> 占 1 条 stream,vector<320xi32> 占 4 条;!tsp.link 是芯片间链路上的值
        host 接口:tsp.preload(运行前写进 SRAM)、tsp.output(运行后从 SRAM 取回)

所有 ISA op 都带 chip 属性(省略 = 0)。调度 pass 运行后,每条指令多出可丢弃属性:
  cycle = 发射周期;dir = 结果的流动方向(+1 东 / -1 西);streams = 结果占用的 stream 编号
"""
from xdsl.dialects.builtin import (
    ArrayAttr, DenseArrayBase, Float64Type, FloatAttr, IntegerAttr, StringAttr, TensorType,
    UnitAttr, VectorType, i8, i32, i64,
)
from xdsl.ir import Block, Dialect, ParametrizedAttribute, Region, TypeAttribute
from xdsl.irdl import (
    IRDLOperation, irdl_attr_definition, irdl_op_definition, operand_def, opt_prop_def,
    prop_def, region_def, result_def, traits_def, var_operand_def, opt_result_def, opt_operand_def,
)
from xdsl.traits import NoTerminator


def vec(elem=i8, vl=320):
    return VectorType(elem, [vl])


def _i(v: int) -> IntegerAttr:
    return IntegerAttr(v, i64)


def _f(v: float) -> FloatAttr:
    return FloatAttr(v, Float64Type())


def _props(chip: int, **kw) -> dict:
    """把 Python 值包成属性;None 跳过,True 表示 UnitAttr;chip=0 时省略(打印更简洁)。"""
    out = {}
    for k, v in kw.items():
        if v is None or v is False:
            continue
        if v is True:
            out[k] = UnitAttr()
        elif isinstance(v, str):
            out[k] = StringAttr(v)
        elif isinstance(v, float):
            out[k] = _f(v)
        elif isinstance(v, int):
            out[k] = _i(v)
        else:
            out[k] = v
    if chip:
        out["chip"] = _i(chip)
    return out


@irdl_attr_definition
class LinkType(ParametrizedAttribute, TypeAttribute):
    """芯片间链路上传输的一个向量(不占 stream,占链路)。"""
    name = "tsp.link"


# ======================= tensor 层 =======================
@irdl_op_definition
class RequantOp(IRDLOperation):
    """y = clip(rint((x + bias) * scale), -128, 127),可选 relu;bias 是可选的 int32 [N]。"""
    name = "tsp.requant"
    inp = operand_def(TensorType)
    bias = opt_operand_def(TensorType)
    res = result_def(TensorType)
    scale = prop_def(FloatAttr)
    relu = opt_prop_def(UnitAttr)


@irdl_op_definition
class AddOp(IRDLOperation):
    """y = clip(rint(a * scale_a + b * scale_b), -128, 127)。"""
    name = "tsp.add"
    a = operand_def(TensorType)
    b = operand_def(TensorType)
    res = result_def(TensorType)
    scale_a = prop_def(FloatAttr)
    scale_b = prop_def(FloatAttr)


@irdl_op_definition
class LutOp(IRDLOperation):
    """y = table[x + 128],table 是 256 个 int8。"""
    name = "tsp.lut"
    inp = operand_def(TensorType)
    res = result_def(TensorType)
    table = prop_def(DenseArrayBase)


@irdl_op_definition
class MoeFfnOp(IRDLOperation):
    """MoE FFN(语义见 numerics.moe_ffn):
        logits = x·Wg;取 top-k 个专家;g = softmax(logits_sel · scale_gate)
        h_j = requant(x·W1[e_j], scale1, relu);  y = requant(Σ_j g_j · (h_j·W2[e_j]), scale2)
    """
    name = "tsp.moe_ffn"
    x = operand_def(TensorType)
    wg = operand_def(TensorType)        # [D, E]
    w1 = operand_def(TensorType)        # [E, D, F]
    w2 = operand_def(TensorType)        # [E, F, D]
    res = result_def(TensorType)
    k = prop_def(IntegerAttr)
    scale_gate = prop_def(FloatAttr)
    scale1 = prop_def(FloatAttr)
    scale2 = prop_def(FloatAttr)
    relu = opt_prop_def(UnitAttr)


# ======================= ISA 层 =======================
@irdl_op_definition
class ProgramOp(IRDLOperation):
    """整个系统(一颗或多颗芯片)的程序:直线代码,无分支。"""
    name = "tsp.program"
    body = region_def("single_block")
    sym_name = prop_def(StringAttr)
    traits = traits_def(NoTerminator())

    def __init__(self, name: str):
        super().__init__(regions=[Region(Block())], properties={"sym_name": StringAttr(name)})


class _HostIO(IRDLOperation):
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    tensor = prop_def(StringAttr)
    index = prop_def(ArrayAttr)          # 前面几维的下标 + 最后一维的 tile 号
    chip = opt_prop_def(IntegerAttr)

    def __init__(self, slice_: str, addr: int, tensor: str, index, chip: int = 0, **extra):
        super().__init__(properties=_props(chip, slice=slice_, addr=addr, tensor=tensor,
                                           index=ArrayAttr([_i(x) for x in index]), **extra))


@irdl_op_definition
class PreloadOp(_HostIO):
    """host 在运行前把 tensor[index] 这一行(320 个元素,越界部分补 0)写到 slice[addr]。
    byte = b 表示取 int32 张量的第 b 个字节平面(int32 向量拆成 4 个字节平面存在 4 个 slice 上)。"""
    name = "tsp.preload"
    byte = opt_prop_def(IntegerAttr)


@irdl_op_definition
class OutputOp(_HostIO):
    """运行结束后 host 从 slice[addr] 取回 tensor[index];shape 是张量真实形状(用于去掉 padding)。"""
    name = "tsp.output"
    shape = prop_def(ArrayAttr)


class _Isa(IRDLOperation):
    chip = opt_prop_def(IntegerAttr)


@irdl_op_definition
class ReadOp(_Isa):
    """MEM slice 读一个向量,放上 stream。"""
    name = "tsp.read"
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, slice_, addr, vl=320, chip=0):
        super().__init__(properties=_props(chip, slice=slice_, addr=addr), result_types=[vec(i8, vl)])


@irdl_op_definition
class ReadIndOp(_Isa):
    """间接读:addr = base + idx[reg] * stride,idx 是运行时由 tsp.route 写入的索引寄存器。
    同一组专家的数据放在同一个 slice 上,所以无论选中哪个专家,时序都完全相同。"""
    name = "tsp.read_ind"
    slice = prop_def(StringAttr)
    base = prop_def(IntegerAttr)
    stride = prop_def(IntegerAttr)
    reg = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, slice_, base, stride, reg, vl=320, chip=0):
        super().__init__(properties=_props(chip, slice=slice_, base=base, stride=stride, reg=reg),
                         result_types=[vec(i8, vl)])


@irdl_op_definition
class WriteOp(_Isa):
    """从 stream 取一个向量,写进 MEM slice。"""
    name = "tsp.write"
    val = operand_def(VectorType)
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)

    def __init__(self, val, slice_, addr, chip=0):
        super().__init__(operands=[val], properties=_props(chip, slice=slice_, addr=addr))


@irdl_op_definition
class InstallOp(_Isa):
    """把一行权重装进 MXM plane 的影子缓冲第 row 行。"""
    name = "tsp.install"
    val = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    row = prop_def(IntegerAttr)

    def __init__(self, val, plane, row, chip=0):
        super().__init__(operands=[val], properties=_props(chip, plane=plane, row=row))


@irdl_op_definition
class ActivateOp(_Isa):
    """交换影子缓冲与工作缓冲(双缓冲):装好的权重从这一拍起生效。"""
    name = "tsp.activate"
    plane = prop_def(IntegerAttr)

    def __init__(self, plane, chip=0):
        super().__init__(properties=_props(chip, plane=plane))


@irdl_op_definition
class MatvecOp(_Isa):
    """acc[slot] (+)= x · W_active,不输出(K 方向累加的中间步)。"""
    name = "tsp.matvec"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)

    def __init__(self, x, plane, slot, first, chip=0):
        super().__init__(operands=[x], properties=_props(chip, plane=plane, slot=slot, first=first))


@irdl_op_definition
class MatvecOutOp(_Isa):
    """acc[slot] (+)= x · W_active,并把 int32 结果放上 stream(K 方向最后一步)。"""
    name = "tsp.matvec_out"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    res = result_def(VectorType)

    def __init__(self, x, plane, slot, first, vl=320, chip=0):
        super().__init__(operands=[x], properties=_props(chip, plane=plane, slot=slot, first=first),
                         result_types=[vec(i32, vl)])


@irdl_op_definition
class VxmOp(_Isa):
    """VXM 运算。fn:
        requant / requant_relu (int32 -> int8, scale;可再带 4 个 bias 字节平面作为操作数)
        add2   (两个 int8,scale / scale_b)
        lut    (int8 查表,table)
        copy   (原样输出,用于把数据搬到另一个 slice)
        gacc   (vacc[slot] (+)= g[reg] * int32 输入,float32 累加;first 表示清零)
        gout   (无输入:requant(vacc[slot], scale) -> int8)
    """
    name = "tsp.vxm"
    ins = var_operand_def(VectorType)
    fn = prop_def(StringAttr)
    scale = opt_prop_def(FloatAttr)
    scale_b = opt_prop_def(FloatAttr)
    table = opt_prop_def(DenseArrayBase)
    slot = opt_prop_def(IntegerAttr)
    reg = opt_prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    res = opt_result_def(VectorType)

    def __init__(self, ins, fn, result_type=None, chip=0, **kw):
        super().__init__(operands=[list(ins)], properties=_props(chip, fn=fn, **kw),
                         result_types=[[result_type] if result_type is not None else []])


@irdl_op_definition
class RouteOp(_Isa):
    """MoE 路由(在 VXM 上执行):对 int32 logits 的前 n_experts 个 lane 取 top-k,
    把专家号写进索引寄存器 idx[reg0..reg0+k-1],把 softmax(logits_sel·scale) 写进 g[同上]。"""
    name = "tsp.route"
    logits = operand_def(VectorType)
    k = prop_def(IntegerAttr)
    n_experts = prop_def(IntegerAttr)
    scale = prop_def(FloatAttr)
    reg0 = prop_def(IntegerAttr)

    def __init__(self, logits, k, n_experts, scale, reg0, chip=0):
        super().__init__(operands=[logits],
                         properties=_props(chip, k=k, n_experts=n_experts, scale=scale, reg0=reg0))


@irdl_op_definition
class SendOp(_Isa):
    """从 stream 取一个向量,经本芯片第 link 号 C2C 链路发出。"""
    name = "tsp.send"
    val = operand_def(VectorType)
    link = prop_def(IntegerAttr)
    res = result_def(LinkType)

    def __init__(self, val, link, chip=0):
        super().__init__(operands=[val], properties=_props(chip, link=link), result_types=[LinkType()])


@irdl_op_definition
class RecvOp(_Isa):
    """从本芯片第 link 号链路收一个向量,放上 stream(必须恰好在到达那一拍执行)。"""
    name = "tsp.recv"
    msg = operand_def(LinkType)
    link = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, msg, link, vl=320, chip=0):
        super().__init__(operands=[msg], properties=_props(chip, link=link), result_types=[vec(i8, vl)])


ISA_OPS = (ReadOp, ReadIndOp, WriteOp, InstallOp, ActivateOp, MatvecOp, MatvecOutOp, VxmOp,
           RouteOp, SendOp, RecvOp)
TSP = Dialect("tsp", [RequantOp, AddOp, LutOp, MoeFfnOp, ProgramOp, PreloadOp, OutputOp, *ISA_OPS],
              [LinkType])
