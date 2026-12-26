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
from xdsl.ir import Block, Dialect, Operation, ParametrizedAttribute, Region, TypeAttribute
from xdsl.irdl import (
    IRDLOperation, irdl_attr_definition, irdl_op_definition, operand_def, opt_prop_def,
    prop_def, region_def, result_def, traits_def, var_operand_def, opt_result_def, opt_operand_def,
)
from xdsl.traits import NoTerminator


from functools import lru_cache


# 属性对象不可变,可以共享。xDSL 每构造一个属性都要跑一遍校验,百万条指令时这是编译时间的大头,所以全部缓存。
@lru_cache(maxsize=None)
def vec(elem=i8, vl=320):
    return VectorType(elem, [vl])


@lru_cache(maxsize=None)
def _i(v: int) -> IntegerAttr:
    return IntegerAttr(v, i64)


@lru_cache(maxsize=None)
def _f(v: float) -> FloatAttr:
    return FloatAttr(v, Float64Type())


@lru_cache(maxsize=None)
def _s(v: str) -> StringAttr:
    return StringAttr(v)


@lru_cache(maxsize=None)
def _ints(ss: tuple) -> ArrayAttr:
    return ArrayAttr([_i(s) for s in ss])


_UNIT = UnitAttr()


def _props(chip: int, **kw) -> dict:
    """把 Python 值包成属性;None 跳过,True 表示 UnitAttr;chip=0 时省略(打印更简洁)。"""
    out = {}
    for k, v in kw.items():
        if v is None or v is False:
            continue
        if v is True:
            out[k] = _UNIT
        elif isinstance(v, str):
            out[k] = _s(v)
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
    k_shards = opt_prop_def(IntegerAttr)  # 行切分(Megatron 式):见 numerics.matmul_kshards
    k_fmt = opt_prop_def(StringAttr)      # 行切分时各段部分和的传输格式:省略 = float32;e4m3x2 / e4m3 = 先乘 scale 再编码(见 numerics.kshard_out)
    k_block = opt_prop_def(IntegerAttr)   # 行切分按连续的 k_block 行分段(第 s 段 = 第 s·k_block 行起;按 head 切的注意力之后用)


@irdl_op_definition
class RequantPcOp(IRDLOperation):
    """逐通道重量化:y[j] = clip(rint(x[j] · scales[j]));scales 是 float32 [N](真实模型的 per-channel 权重 scale)。"""
    name = "tsp.requant_pc"
    inp = operand_def(TensorType)
    scales = operand_def(TensorType)
    res = result_def(TensorType)
    relu = opt_prop_def(UnitAttr)
    k_shards = opt_prop_def(IntegerAttr)
    k_fmt = opt_prop_def(StringAttr)
    k_block = opt_prop_def(IntegerAttr)


@irdl_op_definition
class RopeOp(IRDLOperation):
    """RoPE(rotate_half 形式):y = clip(rint((x·cos + x[配对 lane]·sin) / 127));
    cos / sin 是 host 按 token 位置生成的 int8 表 [B, D](sin 已带符号)。"""
    name = "tsp.rope"
    x = operand_def(TensorType)
    cos = operand_def(TensorType)
    sin = operand_def(TensorType)
    res = result_def(TensorType)
    head_dim = prop_def(IntegerAttr)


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
class MulOp(IRDLOperation):
    """y = clip(rint(a * b * scale), -128, 127)(逐元素乘,例如 SwiGLU 的 silu(gate)·up)。"""
    name = "tsp.mul"
    a = operand_def(TensorType)
    b = operand_def(TensorType)
    res = result_def(TensorType)
    scale = prop_def(FloatAttr)


@irdl_op_definition
class RmsNormOp(IRDLOperation):
    """RMSNorm(语义见 numerics.rmsnorm):r = 1/sqrt(mean((x·scale_in)²) + eps);
    y = clip(rint(x · w · r · scale_out)),w 是 int8 [D](scale_out 已含 s_x·s_w/s_y)。"""
    name = "tsp.rmsnorm"
    x = operand_def(TensorType)
    w = operand_def(TensorType)
    res = result_def(TensorType)
    scale_in = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    eps = prop_def(FloatAttr)


@irdl_op_definition
class RmsNormHeadOp(IRDLOperation):
    """逐 head 的 RMSNorm(Qwen3 的 q_norm / k_norm):x [B, H·hd] 的每个 head 各自归一化,
    r = 1/sqrt(mean((x_h·scale_in)²) + eps),y = encode(x · w[d] · r · scale_out),w 是 int8 [hd](每个 head 共用)。"""
    name = "tsp.rmsnorm_head"
    x = operand_def(TensorType)
    w = operand_def(TensorType)
    res = result_def(TensorType)
    head_dim = prop_def(IntegerAttr)
    scale_in = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    eps = prop_def(FloatAttr)


@irdl_op_definition
class RmsROp(IRDLOperation):
    """RMSNorm 的统计量(norm 融进矩阵乘时用):r[b] = 1/sqrt(mean((x[b]·scale_in)²) + eps),float32 [B]。
    norm 的权重 w 折进下一个矩阵乘的权重(W' = diag(w)·W),r 在那个矩阵乘的输出重量化时乘上(tsp.requant_r)。"""
    name = "tsp.rms_r"
    x = operand_def(TensorType)
    res = result_def(TensorType)
    scale_in = prop_def(FloatAttr)
    eps = prop_def(FloatAttr)


@irdl_op_definition
class RequantROp(IRDLOperation):
    """带每个 token 一个系数 r 的重量化(norm 融进矩阵乘):y[b, j] = encode(acc[b, j] · r[b] · s_j),
    s_j = scales[j](给了逐通道 scale 时)否则 = scale;可选 relu。"""
    name = "tsp.requant_r"
    inp = operand_def(TensorType)
    r = operand_def(TensorType)
    scales = opt_operand_def(TensorType)
    res = result_def(TensorType)
    scale = opt_prop_def(FloatAttr)
    relu = opt_prop_def(UnitAttr)
    k_shards = opt_prop_def(IntegerAttr)
    k_fmt = opt_prop_def(StringAttr)
    k_block = opt_prop_def(IntegerAttr)


@irdl_op_definition
class LayerNormOp(IRDLOperation):
    """LayerNorm(语义见 numerics.layernorm):μ = mean(x),r = 1/sqrt(var(x·scale_in) + eps);
    y = encode((x − μ)·w·r·scale_out + b·scale_b),w、b 是 int8 [D](scale_out 含 s_x·s_w/s_y,scale_b = s_b/s_y)。
    Σx 与 Σx² 都用 MXM 的全 1 矩阵求;int8 输入时两者都是精确整数,方差按 (D·Σx² − (Σx)²)/D² 精确算。"""
    name = "tsp.layernorm"
    x = operand_def(TensorType)
    w = operand_def(TensorType)
    b = operand_def(TensorType)
    res = result_def(TensorType)
    scale_in = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    scale_b = prop_def(FloatAttr)
    eps = prop_def(FloatAttr)


@irdl_op_definition
class AttentionOp(IRDLOperation):
    """decode / 验证阶段的注意力(语义见 numerics.attention):
        q [B, H·hd];k_cache / v_cache [Lc, KVH·hd];k_new / v_new [B, KVH·hd](本步新 token,追加在 cache 之后)
        mask [B, Lc+B] int8(1 = 可见;用于因果 mask 和树注意力)
        s = q·kᵀ(int32);z = s·scale_qk;p = softmax(z)(float32,被 mask 的位置不参与)
        o = Σ_n rint(127·p)·v(int32);y = requant(o, scale_out)
    """
    name = "tsp.attention"
    q = operand_def(TensorType)
    k_cache = operand_def(TensorType)
    v_cache = operand_def(TensorType)
    k_new = operand_def(TensorType)
    v_new = operand_def(TensorType)
    mask = operand_def(TensorType)
    res = result_def(TensorType)
    heads = prop_def(IntegerAttr)
    kv_heads = prop_def(IntegerAttr)
    head_dim = prop_def(IntegerAttr)
    scale_qk = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    seq_shards = opt_prop_def(IntegerAttr)    # 序列并行:位置分成几段、各段在一颗芯片上算,最后按 log-sum-exp 合并(省略 = 1)
    head_shards = opt_prop_def(IntegerAttr)   # 按 head 切:heads 分成几组(每组整组 kv head)、各组在一颗芯片上对全部位置做注意力


@irdl_op_definition
class ShuffleOp(IRDLOperation):
    """列重排 / 拼接 / 切片:y[:, j] = concat(ins, 最后一维)[:, perm[j]],perm[j] = -1 时填 0。
    纯数据搬运(码字原样移动,SXM 置换),各输入必须是同一种格式、同一个量化 scale。
    例:MLA 每个 head 的 q = [q_lat | q_pe]、KV cache 一行 = [c_kv | k_pe]。"""
    name = "tsp.shuffle"
    ins = var_operand_def(TensorType)
    res = result_def(TensorType)
    perm = prop_def(DenseArrayBase)


@irdl_op_definition
class MatmulNvfp4Op(IRDLOperation):
    """NVFP4 权重的矩阵乘(结果是精确的实数累加值,与 linalg.matmul 一样后接 tsp.requant_pc):
        wq: [K/2, N] int8,每个字节装两行 FP4(E2M1)码字:低 4 位 = 第 2i 行,高 4 位 = 第 2i+1 行
        ws: [K/16, N] E4M3,沿 K 每 16 行一个块 scale;W[k, n] = e2m1(wq) · ws[k/16, n](全局 scale 并进 requant)"""
    name = "tsp.matmul_nvfp4"
    x = operand_def(TensorType)
    wq = operand_def(TensorType)
    ws = operand_def(TensorType)
    res = result_def(TensorType)


@irdl_op_definition
class SparseAttentionOp(IRDLOperation):
    """稀疏注意力(DeepSeek V3.2 DSA / V4 CSA):tsp.topk_index 选出的 k 个压缩 KV 行 + 窗口 cache + 新 token 一起做注意力。
    参与注意力的位置依次是 [ck[sel[0..k-1]] | k_cache | k_new],mask: [B, k + Lc + B];K、V 都取同一张量(MQA)。
    芯片上用索引寄存器间接取行(read_ind),时序与选中哪几行无关。目前要求 B = 1(每个 query 各选各的行)。"""
    name = "tsp.sparse_attention"
    q = operand_def(TensorType)
    k_cache = operand_def(TensorType)
    k_new = operand_def(TensorType)
    mask = operand_def(TensorType)
    ck = operand_def(TensorType)
    sel = operand_def(TensorType)
    res = result_def(TensorType)
    heads = prop_def(IntegerAttr)
    head_dim = prop_def(IntegerAttr)
    scale_qk = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    head_shards = opt_prop_def(IntegerAttr)          # 按 head 切到 stage 内多颗芯片(MQA 共享单 KV head)


@irdl_op_definition
class TopkIndexOp(IRDLOperation):
    """稀疏注意力的 indexer(DeepSeek V3.2 DSA / V4 CSA 的 lightning indexer;语义见 numerics.index_topk):
        score[s] = Σ_h w_h · ReLU(scale · q_h·k_s),只在 valid[s] = 1 的位置里取 top-k(并列取下标小的)
    qi: [1, H·di];kit: [di, S](indexer key cache 的转置:每个维度一行、lane = 位置,由 host 维护);
    valid: [1, S] int8。结果是 k 个位置号,在芯片上存在索引寄存器里,供 tsp.attention 间接取行。"""
    name = "tsp.topk_index"
    qi = operand_def(TensorType)
    kit = operand_def(TensorType)
    valid = operand_def(TensorType)
    res = result_def(TensorType)        # [1, k] i32
    heads = prop_def(IntegerAttr)
    dim = prop_def(IntegerAttr)
    k = prop_def(IntegerAttr)
    scale = prop_def(FloatAttr)
    head_w = prop_def(DenseArrayBase)   # f64 [H]


@irdl_op_definition
class Conv1dOp(IRDLOperation):
    """因果深度卷积(Gated DeltaNet 的短卷积,decode 形式;语义见 numerics.conv_apply):
        xx = concat(hist, x)(hist 是之前 K-1 个 token 的输入行,由 host 保存);
        y[n, c] = silu?( Σ_t xx[n+t, c]·scale_x · w[t, c]·scale_w ),编码成输出格式(scale_out)"""
    name = "tsp.conv1d"
    x = operand_def(TensorType)          # [N, C]
    hist = operand_def(TensorType)       # [K-1, C],与 x 同格式同 scale
    w = operand_def(TensorType)          # [K, C] int8
    res = result_def(TensorType)
    scale_x = prop_def(FloatAttr)
    scale_w = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)
    silu = opt_prop_def(UnitAttr)
    parents = opt_prop_def(DenseArrayBase)   # 树式投机解码:每个新 token 的父节点(-1 = 接在历史之后),窗口沿祖先链取
    dilation = opt_prop_def(IntegerAttr)     # 膨胀(省略 = 1):抽头间隔 dilation 个位置,hist 须有 (K-1)·dilation 行


@irdl_op_definition
class EngramGateOp(IRDLOperation):
    """Engram(DeepSeek V4.1 的 n-gram 条件记忆)的上下文门控(语义见 numerics.engram_gate):
        s[b] = Σ_j k[b, j]·h[b, j] · scale      k = RMSNorm(e·W_K),h = RMSNorm(残差流);scale 含 1/√d
        g[b] = σ(sign(s)·√max(|s|, 1e-6))
        y[b, j] = encode(v[b, j] · g[b] · scale_out)   v = e·W_V
    芯片上:逐元素乘积 / SQ_SCALE 编码成 E4M3,经 MXM 全 1 矩阵求和(同 FP8 的 RMSNorm),g 存在 VXM slot 里再逐 tile 乘 v。"""
    name = "tsp.engram_gate"
    k = operand_def(TensorType)          # [B, D] FP8
    h = operand_def(TensorType)          # [B, D] FP8
    v = operand_def(TensorType)          # [B, D] FP8
    res = result_def(TensorType)
    scale = prop_def(FloatAttr)
    scale_out = prop_def(FloatAttr)


@irdl_op_definition
class GdnOp(IRDLOperation):
    """Gated DeltaNet 的递推核心 + 门控 RMSNorm(Qwen3-Next / 3.5 的线性注意力;语义见 numerics.gdn)。
    N 个 token 依次更新状态。状态 S 按 [dk, H·dv] 存放(第 i 行 = 各 head 的 S_h[i, :]),float32。
        q̂ = l2norm(q)/√dk,k̂ = l2norm(k);β = sigmoid(b);α = exp(-exp(A_log)·softplus(a + dt_bias))
        S ← α·S;δ = β·(v - k̂ᵀS);S ← S + k̂ ⊗ δ;o = q̂ᵀS
        y = RMSNorm_head(o)·w·silu(z)(每个 head 在 dv 维上归一化)
    q, k: [N, KH·dk];v, z: [N, H·dv];a, b: [N, H];A_log, dt_bias: [H] f32;w: [dv] int8"""
    name = "tsp.gdn"
    q = operand_def(TensorType)
    k = operand_def(TensorType)
    v = operand_def(TensorType)
    a = operand_def(TensorType)
    b = operand_def(TensorType)
    z = operand_def(TensorType)
    state = operand_def(TensorType)
    a_log = operand_def(TensorType)
    dt_bias = operand_def(TensorType)
    w = operand_def(TensorType)
    res = result_def(TensorType)
    state_out = result_def(TensorType)
    heads = prop_def(IntegerAttr)
    kv_heads = prop_def(IntegerAttr)
    dk = prop_def(IntegerAttr)
    dv = prop_def(IntegerAttr)
    scales = prop_def(DenseArrayBase)    # f64:[s_q, s_k, s_v, s_a, s_b, s_z, s_w, s_o(o 的量化参考尺度), s_out, eps]
    parents = opt_prop_def(DenseArrayBase)   # 树式投机解码:每个节点从父节点的状态继续递推(-1 = 输入状态);状态结果须是 [N·dk, H·dv]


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
    shards = opt_prop_def(IntegerAttr)   # 专家张量并行:F 按 320 列一块、连续均分到 shards 颗芯片,各片 float32 部分和按芯片顺序相加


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
    __hash__ = object.__hash__
    __eq__ = object.__eq__
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    tensor = prop_def(StringAttr)
    index = prop_def(ArrayAttr)          # 前面几维的下标 + 最后一维的 tile 号
    chip = opt_prop_def(IntegerAttr)

    def __post_init__(self):
        pass

    def __init__(self, slice_: str, addr: int, tensor: str, index, chip: int = 0, **extra):
        p = {"slice": _s(slice_), "addr": _i(addr), "tensor": _s(tensor), "index": _ints(tuple(index))}
        if chip:
            p["chip"] = _i(chip)
        for k, v in extra.items():
            if v is None or v is False:
                continue
            if v is True:
                p[k] = _UNIT
            elif type(v) is str:
                p[k] = _s(v)
            elif type(v) is int:
                p[k] = _i(v)
            elif type(v) is float:
                p[k] = _f(v)
            else:
                p[k] = v
        Operation.__init__(self, properties=p)


@irdl_op_definition
class PreloadOp(_HostIO):
    """host 在运行前把 tensor[index] 这一行(320 个元素,越界部分补 0)写到 slice[addr]。
    byte = b 表示取 int32 张量的第 b 个字节平面(int32 向量拆成 4 个字节平面存在 4 个 slice 上)。"""
    name = "tsp.preload"
    byte = opt_prop_def(IntegerAttr)
    xform = opt_prop_def(StringAttr)     # 特殊布局:"maskT:<H>" 注意力 mask 的转置布局;"zero" 全零行


@irdl_op_definition
class OutputOp(_HostIO):
    """运行结束后 host 从 slice[addr] 取回 tensor[index];shape 是张量真实形状(用于去掉 padding)。"""
    name = "tsp.output"
    shape = prop_def(ArrayAttr)
    byte = opt_prop_def(IntegerAttr)     # 32 位张量(如 float32 状态)的第 byte 个字节平面


class _Isa(IRDLOperation):
    __hash__ = object.__hash__
    __eq__ = object.__eq__
    chip = opt_prop_def(IntegerAttr)

    def __post_init__(self):
        pass


@irdl_op_definition
class ReadOp(_Isa):
    """MEM slice 读一个向量,放上 stream。"""
    name = "tsp.read"
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, slice_, addr, vl=320, chip=0):
        p = {"slice": _s(slice_), "addr": _i(addr)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, result_types=(vec(i8, vl),), properties=p)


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
        p = {"slice": _s(slice_), "base": _i(base), "stride": _i(stride), "reg": _i(reg)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, result_types=(vec(i8, vl),), properties=p)


@irdl_op_definition
class WriteOp(_Isa):
    """从 stream 取一个向量,写进 MEM slice。byte = b:值是 32 位向量(占 4 条 stream),只写第 b 个字节平面。"""
    name = "tsp.write"
    val = operand_def(VectorType)
    slice = prop_def(StringAttr)
    addr = prop_def(IntegerAttr)
    byte = opt_prop_def(IntegerAttr)

    def __init__(self, val, slice_, addr, chip=0, byte=None):
        p = {"slice": _s(slice_), "addr": _i(addr)}
        if chip:
            p["chip"] = _i(chip)
        if byte is not None:
            p["byte"] = _i(byte)
        Operation.__init__(self, operands=(val,), properties=p)


@irdl_op_definition
class InstallOp(_Isa):
    """把一行权重装进 MXM plane 的影子缓冲第 row 行。"""
    name = "tsp.install"
    val = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    row = prop_def(IntegerAttr)
    fmt = opt_prop_def(StringAttr)       # 权重码字的格式(省略 = i8)
    tile = opt_prop_def(IntegerAttr)     # 影子缓冲多于 1 个时:这一行属于本 plane 的第几个 tile(按程序顺序)

    def __init__(self, val, plane, row, chip=0, fmt=None):
        p = {"plane": _i(plane), "row": _i(row)}
        if chip:
            p["chip"] = _i(chip)
        if fmt is not None and fmt != "i8":
            p["fmt"] = _s(fmt)
        Operation.__init__(self, operands=(val,), properties=p)


@irdl_op_definition
class Install4Op(_Isa):
    """NVFP4:一个向量(320 字节 = 640 个 FP4 码字)装两行(row、row+1),乘上该 16 行块的 E4M3 scale 向量。
    只占一个装权重口 —— 装权重带宽按向量计,所以 FP4 的装载速度是 8 位权重的两倍。"""
    name = "tsp.install4"
    val = operand_def(VectorType)
    scale = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    row = prop_def(IntegerAttr)
    tile = opt_prop_def(IntegerAttr)

    def __init__(self, val, scale, plane, row, chip=0):
        p = {"plane": _i(plane), "row": _i(row)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, operands=(val, scale), properties=p)


@irdl_op_definition
class ActivateOp(_Isa):
    """交换影子缓冲与工作缓冲(双缓冲):装好的权重从这一拍起生效。
    影子缓冲多于 1 个时(Target.shadow_depth):按 tile 号取出那个装好的缓冲。"""
    name = "tsp.activate"
    plane = prop_def(IntegerAttr)
    tile = opt_prop_def(IntegerAttr)

    def __init__(self, plane, chip=0):
        p = {"plane": _i(plane)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, properties=p)


@irdl_op_definition
class MatvecOp(_Isa):
    """acc[slot] (+)= x · W_active,不输出(K 方向累加的中间步)。"""
    name = "tsp.matvec"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    fmt = opt_prop_def(StringAttr)       # 输入向量码字的格式(省略 = i8)

    def __init__(self, x, plane, slot, first, chip=0, fmt=None):
        p = {"plane": _i(plane), "slot": _i(slot)}
        if first:
            p["first"] = _UNIT
        if chip:
            p["chip"] = _i(chip)
        if fmt is not None and fmt != "i8":
            p["fmt"] = _s(fmt)
        Operation.__init__(self, operands=(x,), properties=p)


@irdl_op_definition
class MatvecOutOp(_Isa):
    """acc[slot] (+)= x · W_active,并把 int32 结果放上 stream(K 方向最后一步)。"""
    name = "tsp.matvec_out"
    x = operand_def(VectorType)
    plane = prop_def(IntegerAttr)
    slot = prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    fmt = opt_prop_def(StringAttr)
    res = result_def(VectorType)

    def __init__(self, x, plane, slot, first, vl=320, chip=0, fmt=None):
        p = {"plane": _i(plane), "slot": _i(slot)}
        if first:
            p["first"] = _UNIT
        if chip:
            p["chip"] = _i(chip)
        if fmt is not None and fmt != "i8":
            p["fmt"] = _s(fmt)
        Operation.__init__(self, operands=(x,), result_types=(vec(i32, vl),), properties=p)


@irdl_op_definition
class VxmOp(_Isa):
    """VXM 运算。fn:
        requant / requant_relu (int32 -> int8, scale;可再带 4 个 bias 字节平面作为操作数)
        add2   (两个 int8,scale / scale_b)
        lut    (int8 查表,table)
        copy   (原样输出,用于把数据搬到另一个 slice)
        gacc   (vacc[slot] (+)= g[reg] * int32 输入,float32 累加;first 表示清零)
        gout   (无输入:requant(vacc[slot], scale) -> int8)
        mul2   (两个 int8 逐元素相乘再乘 scale)
        sum    (若干个 lane 互不重叠的 int8 向量相加,用于把各 head 的输出拼回自然布局)
        smax / ssum / sprob  (注意力 softmax 的三遍:前 nparts 个操作数是 int32 部分和,
                              可选最后一个是 mask 行;状态存在 VXM 累加器 slot 里)
        sqhi / sqlo  (x² 拆成两个 int8 字节:hi = x²>>8,lo = (x² & 255) - 128)
        rms    (两个 int32 操作数 = Σhi、Σlo(经全 1 矩阵求和并广播)-> 1/rms 存进 slot;
                scale = scale_in,scale_b = eps,dim = 真实维度,lanes = 含 padding 的 lane 数)
        rmsmul (x、w 两个 int8 操作数 × slot 里的 1/rms × scale -> int8)
        gprod / gate / gmul  (Engram 门控:逐元素乘积 -> E4M3;Σ 乘积 -> 门 g 存进 slot;v × slot 里的 g × scale)
        rope   (x、配对 lane 的 x、cos、sin -> int8)
        带 pc 标志的 requant:最后 4 个操作数是逐通道 float32 scale 的字节平面
    """
    name = "tsp.vxm"
    ins = var_operand_def(VectorType)
    fn = prop_def(StringAttr)
    scale = opt_prop_def(FloatAttr)
    scale_b = opt_prop_def(FloatAttr)
    table = opt_prop_def(DenseArrayBase)
    slot = opt_prop_def(IntegerAttr)
    rslot = opt_prop_def(IntegerAttr)    # 行切分 + fold_norm:只读 rms_r 存下的 r(与累加器 slot 分开)
    reg = opt_prop_def(IntegerAttr)
    first = opt_prop_def(UnitAttr)
    nparts = opt_prop_def(IntegerAttr)
    masked = opt_prop_def(UnitAttr)
    dim = opt_prop_def(IntegerAttr)
    lanes = opt_prop_def(IntegerAttr)
    part = opt_prop_def(IntegerAttr)     # 输出 16 位(双 E4M3)时:0 = 输出 hi 字节平面,1 = lo
    pc = opt_prop_def(UnitAttr)
    fa = opt_prop_def(StringAttr)        # 第一个码字类操作数的格式(省略 = i8)
    fb = opt_prop_def(StringAttr)        # 第二个码字类操作数的格式
    fo = opt_prop_def(StringAttr)        # 输出格式
    ush = opt_prop_def(IntegerAttr)      # 来自 MXM 的整数单位累加值:实数 = 整数 × 2^-ush
    fs = opt_prop_def(DenseArrayBase)    # 额外的 f64 参数(Gated DeltaNet 等融合运算的各个 scale)
    alus = opt_prop_def(IntegerAttr)     # 占用的 ALU 数(融合运算 = 多个逐元素运算;省略 = 1)
    res = opt_result_def(VectorType)

    def __init__(self, ins, fn, result_type=None, chip=0, **kw):
        Operation.__init__(self, operands=tuple(ins),
                           result_types=(result_type,) if result_type is not None else (),
                           properties=_props(chip, fn=fn, **kw))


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
    slot = opt_prop_def(IntegerAttr)     # 设了 slot:分数取自 VXM 累加器(float32,转成保序整数键),操作数是有效位掩码行
    off = opt_prop_def(IntegerAttr)      # 位置号 = off + lane(indexer 的第 off/V 个位置 tile)
    merge = opt_prop_def(UnitAttr)       # 与 idx[reg0..] 里已有的 k 个(位置, 键)合并后再取 top-k(流式 top-k,跨 tile)

    def __init__(self, logits, k, n_experts, scale, reg0, chip=0, slot=None, off=None, merge=False):
        Operation.__init__(self, operands=(logits,),
                           properties=_props(chip, k=k, n_experts=n_experts, scale=scale, reg0=reg0, slot=slot,
                                             off=off or None, merge=merge))


@irdl_op_definition
class TLoadOp(_Isa):
    """SXM 转置器:把输入(先按 perm 做 lane 置换,可来自 1~2 个向量)写进转置缓冲的第 row 行;
    first 表示先把缓冲清零。perm[i] 是拼接后输入的下标,-1 表示填 0。"""
    name = "tsp.tload"
    ins = var_operand_def(VectorType)
    unit = prop_def(StringAttr)          # SXM_W / SXM_E
    row = prop_def(IntegerAttr)
    perm = opt_prop_def(DenseArrayBase)
    first = opt_prop_def(UnitAttr)

    def __init__(self, ins, unit, row, perm=None, first=False, chip=0):
        p = {"unit": _s(unit), "row": _i(row)}
        if perm is not None:
            p["perm"] = perm
        if first:
            p["first"] = _UNIT
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, operands=tuple(ins), properties=p)


@irdl_op_definition
class TEmitOp(_Isa):
    """SXM 转置器:输出转置缓冲的第 col 列(即转置后的第 col 行)。"""
    name = "tsp.temit"
    unit = prop_def(StringAttr)
    col = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, unit, col, vl=320, chip=0):
        p = {"unit": _s(unit), "col": _i(col)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, result_types=(vec(i8, vl),), properties=p)


@irdl_op_definition
class PermOp(_Isa):
    """SXM lane 置换:out[i] = concat(ins)[perm[i]],perm[i] = -1 时填 0。"""
    name = "tsp.perm"
    ins = var_operand_def(VectorType)
    unit = prop_def(StringAttr)
    perm = prop_def(DenseArrayBase)
    res = result_def(VectorType)

    def __init__(self, ins, unit, perm, vl=320, chip=0):
        p = {"unit": _s(unit), "perm": perm}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, operands=tuple(ins), result_types=(vec(i8, vl),), properties=p)


@irdl_op_definition
class SendOp(_Isa):
    """从 stream 取一个向量,经本芯片第 link 号 C2C 链路发出。"""
    name = "tsp.send"
    val = operand_def(VectorType)
    link = prop_def(IntegerAttr)
    res = result_def(LinkType)

    def __init__(self, val, link, chip=0):
        p = {"link": _i(link)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, operands=(val,), result_types=(LinkType(),), properties=p)


@irdl_op_definition
class RecvOp(_Isa):
    """从本芯片第 link 号链路收一个向量,放上 stream(必须恰好在到达那一拍执行)。"""
    name = "tsp.recv"
    msg = operand_def(LinkType)
    link = prop_def(IntegerAttr)
    res = result_def(VectorType)

    def __init__(self, msg, link, vl=320, chip=0):
        p = {"link": _i(link)}
        if chip:
            p["chip"] = _i(chip)
        Operation.__init__(self, operands=(msg,), result_types=(vec(i8, vl),), properties=p)


ISA_OPS = (ReadOp, ReadIndOp, WriteOp, InstallOp, Install4Op, ActivateOp, MatvecOp, MatvecOutOp, VxmOp,
           RouteOp, SendOp, RecvOp, TLoadOp, TEmitOp, PermOp)
TSP = Dialect("tsp", [RequantOp, RequantPcOp, RmsROp, RequantROp, RmsNormHeadOp, RopeOp, AddOp, LutOp, MulOp, RmsNormOp, LayerNormOp, AttentionOp, MatmulNvfp4Op, SparseAttentionOp, ShuffleOp, TopkIndexOp, Conv1dOp, EngramGateOp, GdnOp, MoeFfnOp,
                      ProgramOp, PreloadOp, OutputOp, *ISA_OPS], [LinkType])
