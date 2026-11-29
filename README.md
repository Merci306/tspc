# tspc —— 流片前的数据流芯片:模拟器 + MLIR 编译器

一颗 **Groq 式张量流处理器(TSP)** 的软件模型,加上一个**基于 MLIR(xDSL 实现)的编译器**。
还没有流片时,用它在电脑上把模型编译到“模拟芯片”上运行,得到**逐字节正确的结果**和**精确的周期数**,
再通过修改硬件参数做设计空间探索(DSE)。

**能做什么**
- 从 **MLIR**(`linalg.matmul` + `tsp.*`)或 **PyTorch**(torch.fx 导出 + int8 量化)输入模型
- 支持算子:矩阵乘(含 int32 bias)、ReLU 融合、残差加、逐元素乘(SwiGLU)、查表激活(GELU / SiLU / Tanh / Sigmoid)、
  **RMSNorm**、**注意力**(GQA、KV cache、因果 / 树注意力 mask)、**MoE FFN(top-k 路由)** —— 完整的多层语言模型可以在模拟芯片上跑通
- **投机解码真跑**:链式与树式(DDTree 风格)投机解码在模拟芯片上完整运行,输出与目标模型贪心解码逐 token 一致
- **真实模型**:HuggingFace LLaMA 导入(RoPE、逐通道量化),JackFram/llama-160m + llama-68m 的投机解码在模拟芯片上加速 1.44×(8 个 prompt 平均;叠加 NVFP4 权重 1.77×)
- **数据格式**:int8 与 **FP8(E4M3 / E5M2)** 数据通路(格式写在张量类型上,逐字节确定);**NVFP4 权重**(E2M1 + 每 16 个一个 E4M3 块 scale,一个向量装两行,装权重带宽减半)
- **DeepSeek / Qwen 的新结构在模拟芯片上真跑**:MLA(吸收形式,KV cache 只存潜向量)、Gated DeltaNet(float32 递推状态)+ 短卷积、
  DSA / CSA 稀疏注意力(indexer 选 top-k,经索引寄存器间接取行,时序与选中哪几行无关)
- **模型库**:读 HuggingFace config.json 估算 DeepSeek V3 ~ V4.1、Qwen3 ~ 3.8(MLA、DSA、压缩注意力、Gated DeltaNet、MoE)
- **层模板复用**(借鉴 torch_tpu):重复的层只编译一次,其余由链接器盖章;llama-160m 编译 166 s → 17 s,内存 25 GB → 4 GB
- **持久化编译缓存**(借鉴 torch_tpu)
- **多芯片**:C2C 链路建模,流水线并行 × 张量并行,跨 node
- 周期级模拟器**独立核对**编译器的每一个时序承诺;结果与 numpy 参考**逐字节对拍**
- **解析性能模型**:先与周期级模拟对拍(平均误差 5%),再用来估算 70B 级模型

```
PyTorch ──torch.fx + int8 PTQ──┐
                               ▼
MLIR 模型 (func + linalg.matmul + tsp.requant / add / mul / lut / rmsnorm / rope / attention / moe_ffn
           / shuffle / sparse_attention / topk_index / gdn / conv1d)
   │  层模板复用  按 L<层号> 分层,只编译第 0 层和 head(stack.py)
   │  tsp-lower      多芯片切分、切 tile、静态 SRAM 分配、生成未定时 ISA
   ▼
tsp.program(未定时,可跨多颗芯片)
   │  tsp-schedule   时空调度:定每条指令的周期,给每个值分配 stream,排芯片间链路
   ▼
tsp.program(每条指令带 cycle / dir / streams)
   │  emit
   ▼
扁平指令表 ──▶ 模拟器(功能 + 周期级,多芯片) ──▶ 结果 + 周期数 ──▶ 与 numpy 逐字节对拍
                ▲
     Target(硬件描述):编译器、模拟器、性能模型共用的唯一参数来源
```

## 为什么这种芯片适合“编译器 + 模拟器”的做法

Groq 的 TSP 没有 cache、没有分支预测、没有硬件仲裁:**每个数据在第几拍出现在哪个位置,全部由编译器决定**。所以:
- **编译器就是调度器。** GPU 上由硬件动态处理的冲突,在这里全部变成编译期问题。
- **模拟器只需要核对。** 它独立检查编译器做出的每一个时序承诺,对不上就报 `Hazard`。
- **周期数是确定的。** 模拟出的周期数等于编译器算出的周期数,测试里会断言这一点。

## 快速开始

```bash
pip install -e ".[test]"            # xdsl + numpy + pytest;PyTorch 前端另需 torch
python -m tspc examples/mlp.mlir --print-isa 40 --trace trace.json
python -m tspc examples/mlp.mlir --chips 2                   # 两级流水线
python -m tspc examples/mlp.mlir --set install_rows_per_cycle=16 --set lat_mxm=40
python examples/torch_model.py      # PyTorch(FFN + 残差 + GELU + MoE)-> 2 颗芯片
python examples/transformer_block.py   # 完整 decoder 块:decode 1 个 token vs 验证 4 节点草稿树
python examples/specdec_sim.py      # 投机解码在模拟芯片上真跑:贪心 vs 链式 vs 树式
python examples/hf_quant_diag.py    # 真实 LLaMA 的量化格式诊断(int8 / int16 / FP8 / FP4)
TSPC_CACHE=1 python examples/llama_sim.py   # llama-160m + 68m 在模拟芯片上做投机解码(约 5 分钟)
TSPC_CACHE=1 python examples/llama_sim.py --weights nvfp4   # 同上,线性层权重换成 NVFP4
TSPC_CACHE=1 python examples/specdec_tau.py  # 8 个 prompt 统计投机解码的接受率与加速
python examples/model_zoo.py <config 目录>  # DeepSeek / Qwen 系列在 TSP 上的估算
python examples/dse_sweep.py        # 扫“每拍装几行权重 × batch”
python examples/perf_70b.py         # 校验性能模型,并估算 Llama-2-70B / Llama-3-8B
python examples/specdec_70b.py      # 投机解码各方法(EAGLE-3 / DFlash / DDTree / DSpark / Medusa)的代价
python -m tspc examples/moe.mlir    # MoE FFN(8 专家取 2)
pytest -q
```

已验证环境:xdsl 0.77 / numpy 2.5 / Python 3.13 / torch 2.9。`trace.json` 可以用 <https://ui.perfetto.dev> 打开,每颗芯片一个进程,每个功能单元一行。

## 目录

| 文件 | 内容 |
|---|---|
| `tspc/target.py` | 硬件描述 `Target`:版图、延迟、端口容量、C2C 链路与拓扑 |
| `tspc/dialect.py` | `tsp` 方言:tensor 层 `requant/add/mul/lut/rmsnorm/rope/attention/moe_ffn/shuffle/gdn/conv1d/topk_index/sparse_attention/matmul_nvfp4`;ISA 层 `read/read_ind/write/install/install4/activate/matvec/matvec_out/vxm/route/send/recv/tload/temit/perm`;host 接口 `preload/output` |
| `tspc/lower_attention.py` | 注意力的降级:q 权重构造、三遍 softmax、概率转置 + AV、拼回输出 |
| `tspc/models.py` | 常用结构的 MLIR 生成器(注意力、decoder 块、RMSNorm、多层语言模型、mask) |
| `tspc/specrun.py` | host 端推理循环:贪心 decode、链式 / 树式投机解码(在模拟芯片上执行) |
| `tspc/frontend_hf.py` | HuggingFace LLaMA 导入:numpy float 前向、校准、FP8 激活 + int8 逐通道权重、MLIR 生成 |
| `tspc/frontend_ds.py` | DeepSeek 式 MLA 缩小版模型:float 前向(吸收形式与标准形式互相校验)、FP8 量化、MLIR 生成 |
| `tspc/frontend_qwen.py` | Qwen3-Next 式混合模型(Gated DeltaNet + 全注意力)缩小版:float 前向、FP8 量化、MLIR 生成 |
| `tspc/stack.py` | 层模板复用:分层 + 结构检查、模板编译、段级调度、盖章(地址按帧平移、换参数名与立即数) |
| `tspc/zoo.py` | 模型库:解析 DeepSeek / Qwen 的 config.json 并在性能模型上估算 |
| `tspc/lowering.py` | Pass `tsp-lower`:多芯片切分、需求分析、SRAM 分配、结果投递、MoE 展开 |
| `tspc/scheduler.py` | Pass `tsp-schedule`:时空调度(编译器核心) |
| `tspc/sim.py` | 发射 + 事件驱动的多芯片功能/周期级模拟器 + Chrome trace |
| `tspc/numerics.py` | 数值语义的唯一定义(模拟器和参考实现共用) |
| `tspc/frontend_torch.py` | PyTorch 前端:torch.fx + 朴素 int8 PTQ |
| `tspc/perfmodel.py` | 解析性能模型 + 与周期级模拟的对拍 + decoder 模型估算 |
| `tspc/specdec.py` | 投机解码的代价模型:EAGLE-3 / DFlash / DDTree / DSpark / Medusa |
| `tspc/driver.py` | 编译流水线、运行、numpy 参考实现 |

## 硬件模型

单芯片一维版图,数据在 stream 上每拍移动一格(东向 +1,西向 −1):

```
位置: 0      1             2 ........ 45    46    47 ........ 90    91            92
     MXM_W  SXM_W+C2C 西口  MEM_W43 .. MEM_W0  VXM  MEM_E0 .. MEM_E43  SXM_E+C2C 东口  MXM_E
     plane0,1  (偶数号链路)                                          (奇数号链路)    plane2,3
```
SXM:lane 置换(`tsp.perm`)+ 320×320 转置器(`tsp.tload` 写行、`tsp.temit` 读列)。
多芯片:每 8 片一个 node,node 内全互联;node 之间串成一条链。

| 参数 | 默认值 | 来源 |
|---|---|---|
| 主频 / 向量长度 | 0.9 GHz / 320 B | 论文 |
| MEM | 东西各 44 slice × 8192 × 320 B = 230 MB | 论文 |
| stream / MXM / VXM | 每方向 32 条 / 4 个 320×320 int8 plane / 每拍 16 条指令 | 论文 |
| C2C | 每片 16 条链路,每条每方向 15 GB/s(一个向量占 20 拍) | 论文 |
| 每 plane 每拍装权重行数 | 8(装满一个 tile 要 40 拍) | **假设** |
| SRAM 读 / VXM / MXM / 链路接收延迟 | 3 / 4 / 24 / 1 拍 | **假设** |
| 单跳链路延迟 | 500 ns(450 拍) | **假设** |
| 每 slice 每拍读写口 / 索引寄存器 | 1 读 + 1 写 / 64 个 | **假设** |
| SXM:延迟 / 每拍置换数 / 转置器每拍行数 | 2 拍 / 8 / 8 | **假设** |

标“假设”的项没有公开数据,请按你自己的设计填写。

## 编译器设计

### Pass 1:`tsp-lower`
1. **多芯片切分**:带权重的层按顺序均分到各流水线 stage;每个 stage 有 `tp` 颗芯片,矩阵乘按输出列 tile 轮流分给它们。
2. **需求分析 + 静态 SRAM 分配**:算出每个激活 tile 需要出现在哪些(芯片, 侧),再给每个位置分配 slice + 地址。权重只放在使用它的 plane 那一侧;同一个 tile 的相邻行轮流放在不同 slice 上,以便每拍并行读出多行。
3. **结果投递**:本芯片内走 `VXM → stream → write`;发往别的芯片走 `VXM → stream → send ⇒ 链路 ⇒ recv → stream → write`。接收端的值从芯片边缘进来、一路横穿芯片,所以一次接收可以同时写进两侧。
4. **自动 padding**:维度不是 320 的整数倍时,多出的权重行/列由 host 补 0,输出由 host 截掉。
5. **int32 bias**:拆成 4 个字节平面,放在 4 个不同 slice 上,同一拍读出,由 VXM 拼回后与累加结果相加。

### Pass 2:`tsp-schedule`(核心)
- **stream 的时空模型**:值在第 t 拍写在位置 p、方向 d,`k = p − d·t` 沿轨迹不变,一个值就是一条时空对角线。它占用的资源是 `(芯片, d, stream 号, k, 位置区间)`,区间重叠即冲突。可以类比寄存器分配,只不过“寄存器”是时空对角线,而且没有溢出这条退路。
- **刚性组**:stream 上没有缓冲,通过 SSA 相连的指令相对时间是钉死的。同一芯片内,消费者必须恰好在 `t + L + |q−p|` 那一拍执行;跨芯片(send→recv)是 `t + 串行化拍数 + 链路延迟`。一个刚性组可以跨多颗芯片,整组只有起始周期一个自由度。
- **解耦点**:SRAM、MXM 权重/累加器(双缓冲)、VXM 累加器、索引寄存器。它们给出组与组之间的先后约束。
- **算法**:带资源预约表的贪心表调度。端口容量、链路独占(串行化期间)、stream 对角线都在预约表里。

### MoE:运行时路由 + 静态时序
难点在于专家是运行时才选出来的。关键性质是:**每个专家的计算时序完全相同,只有权重地址不同。**
- 同一行权重的 E 个专家放在**同一个 slice 的 E 个连续地址**上。
- `tsp.route` 在 VXM 上做 top-k + softmax,把专家号写进索引寄存器;`tsp.read_ind` 按 `base + idx[reg]` 取数。
- 无论选中哪个专家,数据都从同一个位置出发、在同一拍到达。编译器静态地排 k 个“专家槽”,时序与路由结果无关。测试 `test_moe_timing_independent_of_routing` 验证了这一点。
- gate 权重 × 专家输出在 VXM 的 float32 累加器里合并。

### 注意力:KV cache 自然布局 + SXM 转置
- **KV cache 每个位置一行。** 新 token 的 k/v 就是 K/V 投影的输出向量,直接当作新行使用,“追加”不需要任何搬运。
- **QKᵀ:把 q 装进 MXM 当权重,K 的每一行流过去。** 一拍就得到位置 n 对所有 query head 的分数,结果是转置布局:每个位置一个向量,lane 对应 (token, head)。构造这份 q 权重时,先用 SXM 置换把每个 query 移到所属 kv head 的 lane 上(GQA 即块对角,不匹配的 head 填 0),再经转置器转成权重行。
- **softmax 两遍,每遍重算一次 QKᵀ**:`smax` 求最大值 m → `sexp` 直接产出未归一化的权重 `e = rint(127·exp(z − m))`(最大的一项恒为 127)。分数的 lane 本来就对应 query,所以两遍都是 VXM 上逐 lane 的 float32 运算,**不需要跨 lane 规约**。
- **AV:权重按 320 个位置一块经 SXM 转置**,变成“每个 query 一个向量”,再与装进 MXM 的 V 行相乘、累加。KV cache 用自然布局时,这一次转置无法避免;这也是 Groq 芯片上设置转置单元的原因。
- **归一化放在 AV 之后**:`l = Σe` 由“每个 query 的权重向量 × 全 1 矩阵”得到(另一个 plane,与 AV 并行,精确整数,每个 lane 都是这个和),存进 VXM slot;AV 的结果出 MXM 时除以它。权重之和恰为 1。旧的三遍做法(先除以 l 再量化)在长上下文时会把绝大多数权重舍成 0。
- **拼回输出**:各 head 的输出经 SXM 置换移到 `[B, H·hd]` 中自己的位置,VXM 把互不重叠的部分相加。
- **mask** 支持因果 mask 和树注意力,按转置布局预置进 SRAM。
- **序列并行**(`seq_shards = S`):位置均分成 S 段,每颗芯片对自己那段做两遍 softmax 注意力(各用各的最大值、各自归一化),再把输出(8 位)和 `lse = m + ln(Σe/127)`(float32,4 个字节平面)经链路送到第一颗芯片。合并:`w_i = softmax_i(lse_i)` 量化成 int8,SXM 把它从“每个 query 一个 lane”广播到该 head 的所有输出 lane,VXM 算 `Σ w_i·y_i / Σ w_i`。只过一次链路,传的是输出本身而不是累加器。
- **代价**:一颗芯片上约 `2·L + ⌈L/320⌉·max(40, J) + 450` 拍(L = 位置数,J = token 数 × head 数;kv 维占满 4 个 plane 时 Σe 不能与 AV 并行,再加 `J·⌈L/320⌉`),与周期级模拟的误差约 3%。序列并行时 L 换成 `⌈L/S⌉`,再加合并的一跳链路(450 拍 + 每个向量 20 拍)和约 120 拍计算。

### RMSNorm:用全 1 矩阵做跨 lane 求和
- Σx² 是跨 lane 的和。做法是在 MXM 里装一个**全 1 矩阵**:任何向量乘它,每个 lane 都得到全部 lane 的和,求和的同时就广播好了,不需要新增硬件。
- x² 最大为 16384,超出 int8,所以拆成两个字节:`hi = x²>>8`、`lo = (x²&255)−128`。两部分走两个 plane,同一拍完成求和,VXM 再按 `256·Σhi + Σlo + 128·lanes` 精确拼回(padding 的 lane 由最后一项抵消)。
- 1/rms 存在 VXM 的 slot 里,再逐 tile 计算 x·w·(1/rms)。

### 层模板复用(借鉴 torch_tpu:重复的层只编译一次)
静态芯片上每层的指令流都不一样(权重地址、标量立即数都写死在指令里),所以复用发生在**编译期**:最终二进制仍是完全展开的指令表,模拟器照常逐条核对。
- **分层与结构检查**:参数名以 `L<层号>` 结尾的属于该层;只用到全局权重(末层 norm、lm_head)的算子归 head。各层与第 0 层逐节点比较:算子种类、类型、层内数据流、非标量属性必须相同;**只允许标量不同**(重量化 scale、残差系数、LUT 表、注意力 scale、eps),按节点号逐层替换立即数。不符合就自动回退整体编译。
- **帧**:每层占一个地址帧。层间传递的残差流,出口放在“入口地址 + 帧大小”——正好是下一层读入口的位置,**层与层之间不需要任何搬运**。
- **段级调度**:每段(一层 / head)作为整体,找最早的起始周期,使它与已放置的段在端口、stream 对角线、MXM plane / 累加器、VXM slot、索引寄存器、转置器、接口地址上都不冲突。相邻层因此可以重叠(下一层的权重装载与上一层的尾巴并行)。
- **效果**:llama-160m 单 token 程序(127 万条指令)编译 **166 s → 17 s**,内存 **25 GB → 4 GB**,周期数 36249 → 36246(不变)。配合属性对象缓存、调度器端口占满时的并查集式跳转(不再逐拍试探),整体编译还快了 3.7 倍。

### MLA:吸收形式 + 共享潜向量 cache
- decode 用吸收形式:`q_lat_h = q_nope_h·W_UK_h`(块对角矩阵),`q_h = [q_lat_h | q_pe_h]`;KV cache 每个位置只存一行潜向量 `[c_kv | k_pe]`,所有 head 共享,即 head 维 576 的多查询注意力。
- 新算子 `tsp.shuffle`:列重排 / 拼接,SXM 置换、码字原样搬运,用来拼 q 和潜向量行。
- 注意力的 K、V 是同一个张量时只存一份(`o_lat = Σp·[c_kv | k_pe]`,`W_UV` 里 k_pe 那几维的权重为 0)。

### Gated DeltaNet:float32 递推状态
- 状态 S 按 `[dk, H·dv]` 存成 4 个字节平面(float32),每个 token 原地更新。MXM 只吃 8 位权重,所以递推放在 VXM 上。
- 第 i 行:SXM 把 `k_i`、`q_i` 广播到各 head 的 dv 个 lane,VXM 一次累加 `u=Σk·S`、`w=Σq·S`、`|k|²`、`|q|²`、`q·k`。**l2norm 折成每个 head 的标量**,整个递推不需要跨 lane 规约。
- `o = α·w·rq + (q̂·k̂)·δ`,`S ← α·S + k̂⊗δ`;32 位结果占 4 条 stream,4 个字节平面分别写回。输出端逐 head 的 RMSNorm 用 MXM 块对角全 1 矩阵求和。
- 短卷积 `tsp.conv1d`(K=4 + SiLU):历史行由 host 保存,和 KV cache 一样每步换入换出。

### NVFP4 权重:一个向量装两行
- `tsp.matmul_nvfp4`:权重按字节打包两行 E2M1 码字,沿 K 每 16 行一个 E4M3 块 scale,全局 scale 并进逐通道重量化。
- 新指令 `tsp.install4`:一个 320 字节向量装两行(低 4 位、高 4 位),乘上该块的 scale 向量。**装权重口按向量计**,所以行速率翻倍;每 8 条 `install4` 共用一个 scale 向量,同一拍装进 MXM。
- 仍是精确整数累加:E2M1 是 0.5 的整数倍、E4M3 是 2⁻⁹ 的整数倍,权重的整数单位是 2⁻¹⁰。

### 稀疏注意力(DSA / CSA):像 MoE 一样间接寻址
- indexer 的 key cache 转置存放(每个维度一行、lane = 位置),装进 MXM 后**一次矩阵向量乘得到全部位置的分数**;VXM 累加 `w_h·ReLU(·)`,转成保序整数键,由 `route` 取 top-k 写进索引寄存器。
- 注意力用 `read_ind` 只取选中的 k 个压缩行(同一 slice 的连续地址),再加滑动窗口和新 token。**选中哪几行都不影响时序**,静态调度照样成立。
- 限制:每个 query 各选各的行,目前 B = 1;indexer 一次最多扫 320 个位置。

### 投机解码的 host 循环
- 每种“新 token 数 N”只编译一次程序,反复执行。这对应静态芯片上的做法:按 N 分档预编译,由 host 选择执行哪一段。
- KV cache 容量固定,没用到的行用 mask 屏蔽。每步的新 k/v 作为程序的返回值,由 host 决定是否追加进 cache。
- 正确性:贪心验证下,投机解码的输出必须与目标模型逐 token 贪心解码**完全相同**。这一点成立,依赖两个性质:每一步都逐字节精确;被 mask 屏蔽的位置在 softmax 求和里贡献的是精确的 0,所以非零项的累加顺序与逐 token 解码时一致。

### 模拟器
- 事件驱动:stream 按对角线存储,只在有指令的周期做计算。
- 独立核对:每个消费者拿到的值编号必须与约定一致;recv 必须恰好在数据到达那一拍执行;端口容量与链路独占不得违反;同一时空点不得写两次。
- 只看指令表,延迟取自它自己的 `Target`:“为 A 编译、拿到 B 上跑”会被抓出来。

## 实测结果

### 测试
`pytest -q`:**84 个全部通过**,包括:
- **注意力提速**:两遍 softmax 在长上下文时比旧做法准;序列并行(2 / 4 / 8 片,含整段被 mask 的情形)逐字节对拍,误差与不分段相当,8 片时明显变快;
- **NVFP4 权重**:编解码;大矩阵乘逐字节对拍,装权重口占用正好减半;FP4 权重的小 LLaMA 走层模板复用并逐字节一致;
- **层模板复用**:与整体编译逐字节一致(含各层不同的残差系数、SiLU 表、FP8 LLaMA),周期数相当;结构不同时自动回退;
- **MLA**:吸收形式与标准形式在 float 下一致;芯片逐字节对拍;没有单独的 V cache;decode 循环;
- **Gated DeltaNet**:3 种形状(含 GQA 式分组、多 token 递推)逐字节对拍,状态与独立的 float64 实现(HF 写法)相对误差 < 1e-4;短卷积;混合模型 decode 循环;
- **稀疏注意力**:选中的行与 float top-k 一致、无效位置不会被选中、不同输入选中不同行而周期数完全相同;V4 式 CSA 块(压缩器 + indexer + 稀疏注意力 + 窗口)整段对拍;
- FP8 数据通路:编解码往返、三种矩阵乘组合、逐元素运算 / RoPE / RMSNorm、带树 mask 的 FP8 注意力;
- RoPE(head 跨 tile)、逐通道重量化、编译缓存;
- RMSNorm(含 padding);多层语言模型前向的全部返回值(logits + 每层 k/v)逐字节一致;
- **投机解码端到端**:链式、树式的输出与目标模型贪心解码逐 token 一致;
- 单芯片 / 多芯片(4 级流水线、4 片 TP、4 级 × 2 片 TP、跨 node 的 10 级流水线)的逐字节对拍;
- padding、残差 + GELU 查表、MoE(含 padding);
- 注意力:decode、GQA、head 跨 tile 边界、上下文超过 320、kv 分 3 块、树注意力 mask(并验证换 mask 结果会变);
- **完整 decoder 块**(QKV → 注意力 → O → 残差 → SwiGLU FFN → 残差),单片与双片;
- MoE 时序与路由无关:同一份二进制,6 组输入选中不同专家组合,周期数完全相同;
- 反向测试:指令挪后 1 拍、recv 早到 1 拍、硬件延迟改 1 拍,模拟器都报 `Hazard`;
- PyTorch 前端(1 片、2 片);
- 性能模型与周期级模拟的误差回归。

### PyTorch 模型跑在 2 颗模拟芯片上
`python examples/torch_model.py`(FFN + 残差 + GELU + MoE[8 专家取 2] + 带 bias 的输出层,batch 2):
```
[导出] MLIR 20 行,9 个参数张量,int8 权重 11.28 MB
[编译] 总周期 2525 拍 = 2.806 us | 指令 42636 条 / 刚性组 21282 个 | matvec 80 次, 装权重 21120 行, 芯片间传输 4 个向量
[运行] 模拟 2525 拍 = 2.806 us | 2 颗芯片 | 42636 条指令 | MXM 计算占用率 0.40%
[对拍] 模拟芯片 vs 量化 IR 参考: 逐字节一致
[精度] 与 float PyTorch 的余弦相似度 0.9995(朴素 per-tensor int8 PTQ)
```

### 完整 decoder 块跑在模拟芯片上
`python examples/transformer_block.py`:d=640,10 个 query head / 5 个 kv head(GQA),head_dim 64,FFN 960,已有上下文 256。
```
[decode 1 个 token   ] 模拟 1800 拍 = 2.000 us | 1 颗芯片 | 24243 条指令 | MXM 计算占用率 7.83% | SXM 指令 607 条 | 逐字节一致
[验证 4 节点草稿树   ] 模拟 1892 拍 = 2.102 us | 1 颗芯片 | 25065 条指令 | MXM 计算占用率 9.51% | SXM 指令 700 条 | 逐字节一致
验证 4 个 token 的耗时 = decode 1 个的 1.05 倍
```
这是周期级模拟直接测出来的,不是估算:用树注意力一次验证 4 个候选 token,只比 decode 1 个 token 多 5%。

### 投机解码在模拟芯片上真跑
`python examples/specdec_sim.py`:目标模型是 3 层小语言模型(d=320,4 个 query head / 2 个 kv head,FFN 640,词表 640,含 RMSNorm);drafter 是它的第 1 层,与目标模型共享末层 norm 和 lm_head(早退式)。生成 24 个 token,统计 decode 阶段的总周期数(含 drafter)。

| 方法 | 与贪心一致 | 轮数 | τ | 目标模型拍数 | drafter 拍数 | 总拍数 | 加速比 |
|---|---|---|---|---|---|---|---|
| 普通贪心 decode | — | 24 | 1.00 | 113688 | 0 | 113688 | 1.00× |
| 链式 k=2 | 是 | 9 | 2.78 | 46017 | 47242 | 93259 | 1.22× |
| 链式 k=4 | 是 | 6 | 4.50 | 33510 | 52693 | 86203 | 1.32× |
| **树式 深 3 × 宽 2** | 是 | 6 | 3.83 | 33132 | 44227 | 77359 | **1.47×** |
| 树式 深 4 × 宽 2 | 是 | 6 | 4.50 | 31188 | 56347 | 87535 | 1.30× |

目标模型单次前向的周期数:N=1 时 4737 拍,N=9 时 5198 拍。

- **验证几乎免费,这一点在周期级上得到确认。** 一次验证 9 个 token 只比 1 个多 10%。
- **瓶颈在 drafter。** drafter 只有目标模型 1/3 的层数,但每次前向都有大量固定延迟:流水线填充、横穿芯片、注意力的两遍扫描。链式 k=4 时,drafter 的总拍数甚至超过了目标模型。
- **树式比同等 τ 的链式快。** 两条分支在 drafter 上批量起草,每次前向产出 2 个 token,摊薄了固定延迟。这也说明 DFlash / DDTree / DSpark 这类**一次前向出一整块草稿**的 drafter,特别契合这种芯片。
- 注意:模型权重是随机的,τ 不代表真实模型。表中展示的是完整流程,以及芯片侧代价的真实测量。

### 真实模型:量化格式诊断
`python examples/hf_quant_diag.py`:JackFram/llama-160m。在 float 前向里只对指定的张量做“量化后再反量化”,其余保持 float,比较 44 个位置上的 top-1 与 float 的一致率。

| 方案(激活 / 权重) | top-1 一致率 |
|---|---|
| W8A8,全部 int8 | 6.8% |
| int8 + 残差流 int16 + 残差加法融合 | 63.6% |
| **FP8 E4M3 激活 + int8 逐通道权重** | **84.1%** |
| FP8 E4M3 激活 + E4M3 权重 | 79.5% |
| FP8 E5M2 激活 | 63.6% |
| FP8 激活 + NVFP4 权重(W4A8) | 81.8% |
| NVFP4 激活 + NVFP4 权重(W4A4) | 52.3% |

- **llama-160m 有“巨大激活”**:残差流在第 4 层从约 54 跳到约 1905,int8 激活会把普通通道全部压成 0。FP8 有指数位,能同时表示两种量级。
- **FP4 权重只掉约 2 个点**,但装权重的字节数减半。在这种受装权重限制的芯片上,这几乎就是 decode 速度翻倍。
- **FP8 E4M3 的值都是 2⁻⁹ 的整数倍**,所以矩阵单元仍按整数精确累加,模拟器和参考实现逐字节一致。

### 真实模型在模拟芯片上做投机解码
`TSPC_CACHE=1 python examples/llama_sim.py`:目标模型 llama-160m(12 层),drafter 是 llama-68m(2 层),都用 FP8 激活 + int8 逐通道权重,在模拟芯片上完整跑一遍(单个 prompt、16 个 token)。
`TSPC_CACHE=1 python examples/specdec_tau.py`:8 个 prompt、各生成 32 个 token 统计接受率。τ 只取决于数值(参考实现与模拟芯片逐字节一致),周期数 = 每种 N 的调用次数 × 该程序在模拟芯片上的周期数。

- **量化质量**:teacher-forced 下(70 个位置),FP8 量化版与 float 的 top-1 一致率,160m 为 81.4%,68m 为 90.0%。
- **编译**:160m 的单 token 程序有 127 万条指令,单片 SRAM 占 189 MB,36186 拍 = 40.2 µs。层模板复用后编译 17~22 秒(原来 166 秒),整个流程墙钟约 5~7 分钟、内存峰值 7.5 GB(原来 18 分钟、25 GB)。

| 方法(8 个 prompt × 32 个 token) | 与贪心一致 | τ 平均(最小~最大) | 平均总拍数 | 加速比 |
|---|---|---|---|---|
| 普通贪心 decode | — | 1.00 | 1157952 | 1.00× |
| 链式 k=3 | 8/8 | 2.57(1.94~3.67) | 883462 | 1.31× |
| 树式 深 3 × 宽 2 | 8/8 | 2.84(2.21~3.67) | 805514 | **1.44×** |

- 这里的 τ 是真实模型之间的接受率,不是随机权重。
- **单个 prompt 的 τ 波动很大。** 同一对模型,τ 在不同 prompt 上从 1.9 到 3.7 不等。之前单个 16 token 样例测到的 τ 3.75 / 2.06× 只是一个幸运的 prompt;改成两遍 softmax 后,这个样例在第 4 个 token 碰到近似平局、走向了另一段文本,τ 跟着掉到 2.57。所以接受率要按多个 prompt 统计。
- drafter 的代价接近目标模型的一半。68m 有 2 层,但 lm_head(768 × 32000)就占了它约三分之一的参数,每次起草都要装一遍。一次前向出整块草稿的 drafter(DFlash / DSpark)能把这部分摊薄。

### 注意力提速:两遍 softmax + 序列并行
同样的注意力,周期级模拟的单层注意力周期数:

**两遍 vs 三遍**(单芯片):

| 形状 | 三遍(旧) | 两遍 | 快 |
|---|---|---|---|
| 8 head,上下文 300 | 1371 | 1068 | 1.28× |
| GQA 8/2 head、hd 128,上下文 700 | 2724 | 2019 | 1.35× |
| B=4、16 head,上下文 1200 | 4231 | 3027 | 1.40× |
| 32 head、kv 8×128,上下文 2000 | 7316 | 5220 | 1.40× |

**序列并行**(两遍 softmax,位置分到 S 颗芯片):

| 形状 | 1 片 | 2 片 | 4 片 | 8 片 |
|---|---|---|---|---|
| 70B 式:64 head、kv 8×128,上下文 2048 | 5344 | 3932 | 2697 | **2189**(2.4×) |
| 70B 式:上下文 8192 | 19572 | 10680 | 6087 | **4017**(4.9×) |
| B=4、32 head、kv 8×64,上下文 2048 | 5168 | 3950 | 2742 | 2252(2.3×) |

- **两遍 softmax**:去掉一遍对全部位置的扫描(3·L → 2·L),并且更准。上下文 3000、注意力分散时,输出相对精确值的最大误差明显小于旧做法(测试里断言至少小一半),因为量化的是 (0, 1] 里的 `exp(z − m)` 而不是除以 l 之后的小数。 真实模型上也是如此:teacher-forced top-1 与 float 的一致率,llama-160m 从 80.0% 升到 81.4%,llama-68m 从 77.1% 升到 90.0%。
- **序列并行**:上下文 8192 时 8 片快 4.9×;上下文 2048 时 2.4×。合并的固定代价约 1000 拍(一跳链路 450 拍 + 输出 26 个向量 × 20 拍),上下文越长收益越大。逐字节与参考实现一致,误差与不分段相当(测试对照精确的 float 注意力)。
- **Llama-2-70B 估算**(TP=8,上下文 2048):注意力核心从每 token 611 µs 降到 205 µs,整体 517 → **654 tok/s**。

### NVFP4 权重在模拟芯片上真跑
`TSPC_CACHE=1 python examples/llama_sim.py --weights nvfp4`、`python examples/specdec_tau.py --weights nvfp4`:同样的 llama-160m + 68m、FP8 激活,线性层权重换成 NVFP4(E2M1 + 每 16 个一个 E4M3 块 scale)。

| | int8 逐通道权重 | NVFP4 权重 |
|---|---|---|
| 160m 单 token 程序 | 127 万条指令,36186 拍 = 40.2 µs | 73 万条指令,29515 拍 = 32.8 µs(**快 1.23×**) |
| 片上 SRAM | 189 MB | 108 MB |
| 贪心 decode(8 个 prompt × 32 token 平均) | 1157952 拍 | 944480 拍 |
| 链式 k=3:τ 平均 / 加速 | 2.57 / 1.31× | 2.63 / 1.39× |
| 树式 深 3 × 宽 2:τ 平均 / 加速 | 2.84 / 1.44× | 2.82 / 1.45× |
| 树式投机解码相对 int8 贪心 | 1.44× | **1.77×** |

单个矩阵乘(batch 1)的加速随尺寸增大而接近 2×:1280² 为 1.32×,2560² 为 1.66×,5120² 为 1.84×。

- **装权重的时间确实减半,但 160m 的单 token 时间只有约一半花在装权重上。** 其余是注意力、RMSNorm,以及数据横穿芯片的固定延迟,所以整体只快 1.23×。模型越宽,FP4 越接近翻倍。
- **FP4 没有拉低投机解码的接受率**(8 个 prompt 平均 τ 2.63 对 2.57、2.82 对 2.84),两者可以叠加:FP4 + 树式投机解码比 int8 贪心快 1.77×。之前“FP4 拉低接受率”的结论来自单个 prompt,是样本波动,已更正。

### DeepSeek / Qwen 的新结构在模拟芯片上真跑
缩小版、随机权重(按真实模型的初始化分布),FP8 激活 + int8 逐通道权重,单 token decode:

| 模型 | 单 token 周期 | 说明 |
|---|---|---|
| MLA 2 层(d=320,4 head,潜向量 448 维) | 5774 拍 = 6.4 µs | KV cache 每位置 448 B,同规格的标准多头注意力要 768 B |
| 4 层全注意力(GQA) | 6661 拍 = 7.4 µs | 对照组 |
| 3 层 Gated DeltaNet + 1 层全注意力 | 6626 拍 = 7.4 µs | Qwen3-Next 的层型比例 |
| 4 层 Gated DeltaNet | 6286 拍 = 7.0 µs | 状态大小固定,与上下文长度无关 |
| 稀疏注意力:indexer 从 40 个压缩行选 8 个 + 窗口 16 | 809 拍 | 对全部 56 个位置做稠密注意力是 577 拍 |

- **FP8 精度**:MLA 与 float 标准形式的 logits 余弦相似度 > 0.98。4 层纯注意力约 0.99,**4 层纯 GDN 约 0.96**。
- **GDN 对 q/k 的精度明显更敏感**。排查过程:给定相同输入时,芯片上的 GDN 与 float64 实现一致到 cos ≥ 0.9994,所以误差全部来自输入;逐个换入芯片的输入后发现,只换 q(累积误差约 10%)就能让该层输出的 cos 掉到 0.64。机理是状态 S 在 q 方向上相消时 o 很小,输出端逐 head 的 RMSNorm 又把这个小量放大回满幅。**部署时 GDN 的 q/k 宜比 FP8 精度更高。**
- **稀疏注意力在这个规模上反而更慢**:indexer 有固定开销(装 key cache、每个 head 一次矩阵向量乘、top-k),注意力本身也有约 450 拍的下限。它的价值在长上下文:注意力代价约为 `3·L`,稀疏后 L 只剩 k + 窗口。
- MoE 部分(DeepSeek / Qwen 都是 MoE)由 `tsp.moe_ffn` 单独验证;这里的缩小版模型 FFN 用 dense SwiGLU。

### 模型库:DeepSeek V3 ~ V4.1、Qwen3 ~ 3.8
`python examples/model_zoo.py <config 目录>`:直接读 HuggingFace 的 config.json。上下文 8k,dense 权重 FP8,专家按配置格式(V4 / V4.1 为 FP4)。

| 模型 | 总参数 | 激活 | 片上权重 | 每序列 KV/状态 | 芯片 | tok/s |
|---|---|---|---|---|---|---|
| DeepSeek-V3 | 671B | 36.6B | 671 GB | 288 MB | 3248 | 796 |
| DeepSeek-V3.2(DSA) | 672B | 37.4B | 672 GB | 288 MB | 3248 | 724 |
| DeepSeek-V4-Flash | 281B | 10.4B | 151 GB | 27 MB | 744 | 1611 |
| DeepSeek-V4-Pro | 1562B | 37.4B | 834 GB | 39 MB | 4032 | 959 |
| DeepSeek-V4.1-Flash | 549B | 13.2B | 293 GB | 5 MB | 1440 | 1683 |
| Qwen3-30B-A3B | 31B | 3.0B | 31 GB | 403 MB | 152 | 1741 |
| Qwen3-235B-A22B | 235B | 21.6B | 235 GB | 789 MB | 1136 | 745 |
| Qwen3-Next-80B-A3B | 80B | 3.6B | 80 GB | 176 MB | 392 | 2238 |
| Qwen3.5-397B-A17B | 396B | 16.3B | 396 GB | 315 MB | 1920 | 1524 |
| Qwen3.8-27B(dense) | 27B | 25.6B | 27 GB | 419 MB | 136 | 1198 |
| Qwen3.8-Flash-Next | 125B | 6.0B | 125 GB | 214 MB | 608 | 2281 |
| Qwen3.8-2.4T-A95B | 2420B | 93.2B | 2419 GB | 965 MB | 11776 | 738 |

- **解析校验**:参数量与公开数字误差都在 2% 以内。例如 V3 公开为 671B / 37B;V4.1-Flash 技术报告给的主干是 552B;Qwen3-235B-A22B、Qwen3.5-397B-A17B、Qwen3.8-2.4T-A95B 也都对得上。
- **纯 SRAM 跑前沿 MoE 需要几千颗芯片。** FP4 专家能省一半(V4-Flash 只要 744 颗)。
- **V4.1 的 KV 压缩加跨层共享非常适合纯 SRAM 芯片**:8k 上下文时每条序列只要 5 MB。
- **稀疏注意力的收益取决于上下文长度。** 有了序列并行,8k 上下文的稠密注意力已经很便宜,V3.2 的 indexer 多出来的权重反而让它比 V3 慢 9%(724 对 796)。上下文到 32k 时 V3.2 反超(629 对 589),128k 时快 1.43×(413 对 288)。Qwen 的 DeltaNet 混合结构达到 1500–2300 tok/s。
- 标 [近似] 的部分:V4 / V4.1 的 O-LoRA 分组、压缩器、hyper-connection、Engram。这些配置里有超参数,但公开资料没有给出精确的计算图。MoE 在 batch>1 时按期望激活专家数计算。

### 设计空间扫描(单芯片)
`python examples/dse_sweep.py`:一层 `[B,1280]×[1280,1280]` int8。单元格依次为:总周期 / 每个 batch 向量的平均周期 / MXM 占用率。

| 每拍装权重行数 | B=1 | B=8 | B=32 | B=64 |
|---|---|---|---|---|
| 4(装一个 tile 80 拍) | 418 / 418.0 / 1.0% | 456 / 57.0 / 7.0% | 477 / 14.9 / 26.8% | 510 / 8.0 / 50.2% |
| 8(40 拍) | 270 / 270.0 / 1.5% | 309 / 38.6 / 10.4% | 332 / 10.4 / 38.6% | 436 / 6.8 / 58.7% |
| 16(20 拍) | 213 / 213.0 / 1.9% | 252 / 31.5 / 12.7% | 307 / 9.6 / 41.7% | 436 / 6.8 / 58.7% |
| 32(10 拍) | 201 / 201.0 / 2.0% | 241 / 30.1 / 13.3% | 307 / 9.6 / 41.7% | 436 / 6.8 / 58.7% |

- **batch=1 时 MXM 只用到 1~2%**:受限于装权重速率,加上数据横穿芯片约 160 拍的固定延迟。
- **batch 超过约 320/r 之后变成计算受限**:每个 plane 每拍只能做 1 次 matvec。

### 解析性能模型 vs 周期级模拟
`python examples/perf_70b.py` 第一部分:10 个用例(单芯片 / 流水线 / TP / 不同 batch 与装权重速率),**平均绝对误差 5.3%,最大 20.0%**。最大误差出在一个很小、各 plane 负载不均的两层用例上;TP 用例误差在 1% 以内。

### 70B 级模型的单 token decode 估算
batch=1,上下文 2048,int8 权重。注意力核心按 `tsp.attention` 的实现计时(对周期级模拟拟合),norm 的延迟未计入。

| 模型 | 切分 | 芯片数 | 每片权重 | 估算 | 其中注意力核心 |
|---|---|---|---|---|---|
| Llama-3-8B | TP=1 | 32 | 235 MB | 放不下(SRAM 231 MB) | — |
| Llama-3-8B | TP=2 | 64 | 117 MB | 709 µs/token ≈ 1411 tok/s | 133 µs |
| Llama-3-8B | TP=8 | 256 | 29 MB | 339 µs/token ≈ 2953 tok/s | 71 µs |
| Llama-2-70B | TP=4,每 stage 1 层 | 320 | 215 MB | 2649 µs/token ≈ 378 tok/s | 262 µs |
| Llama-2-70B | TP=8,每 stage 2 层 | 320 | 215 MB | 1529 µs/token ≈ 654 tok/s | 205 µs |
| Llama-2-70B | TP=8,每 stage 1 层 | 640 | 107 MB | 1529 µs/token ≈ 654 tok/s | 205 µs |

Llama-2-70B(TP=8)在不同装权重速率 r 下:4 行/拍 → 387 tok/s;8 → 654;16 → 998;32 → 998。

几点解读:
- **batch=1 的延迟取决于每层能同时动用多少个 plane 装权重,而不是总芯片数。** 320 片时 TP=8 比 TP=4 快 1.5 倍;TP=8 用 640 片也没有更快。原因是各 stage 依次执行,多出来的 stage 只增加容量和多用户流水的吞吐。
- **注意力核心从约 32% 降到约 13%。** 两遍 softmax + 序列并行之后,stage 内的 8 颗芯片按位置分担注意力(每 token 611 µs → 205 µs)。性能模型会在“按位置切 S 段 × 按 head 分 8/S 组”里选最快的组合:decode 一个 token 时按位置切最好;验证很多 token 时每颗芯片的 query 变多、合并流量变大,改按 head 切更划算。
- **r 超过 16 之后不再提速。** 每侧 32 条 stream 由 2 个 plane 分,装权重被 stream 条数封顶。想继续提速,就要同时加 stream。
- **量级上与 Groq 公开数据一致。** Groq 公开过的 Llama-2-70B 速度约为每用户 300 tok/s(576 片),和本估算同一量级。但这里的硬件参数是假设值、权重精度也未必相同,**不能当作对真实芯片的预测**。

### 投机解码:各种 draft 方法在这种芯片上的代价
`python examples/specdec_70b.py`:目标模型 Llama-2-70B(320 片,TP=8,每 stage 2 层),batch=1。

**目标模型一次验证 N 个 token 的耗时:**

| N | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| 耗时(相对 N=1) | 1.00 | 1.08 | 1.17 | 1.34 | 2.02 | 3.76 |
| 其中链路(us) | 220 | 220 | 220 | 362 | 1244 | 2564 |
| 每链路带宽 ×4 时 | 1.00 | — | 1.11 | 1.24 | 1.39 | 2.30 |

- N 较小时,N 个 token 共享一次装权重,验证 8 个只多 17%。它不再像以前那样“几乎免费”(旧估算是 1%):单 token decode 的注意力变快了,而序列并行注意力的合并流量随 N 增长(每个 token 的输出都要送去合并)。
- **N 超过约 16 后变贵,主要原因是芯片间链路,不是计算。** TP 每层要 all-gather 输出,FFN 中间层有 57344 宽,传输量随 N 线性增长。每链路带宽翻 4 倍后,验证 32 个 token 比验证 1 个多花 39%(默认带宽下多 102%)。
- 注意:编译器的 TP 目前对每层都按列切分,并在每层之后做 all-gather。Megatron 式的“列切分 + 行切分 + 规约”能减少一部分流量,但同样受链路带宽约束。

**各方法一步的代价。** τ* 是盈亏平衡点:实测的 τ(每步平均接受的 token 数)必须大于 τ* 才有收益,加速比 = τ / τ*。

| 方法 | 草稿 us | 验证 us | τ* | τ=4 时加速 | τ=6 时加速 | drafter 芯片 |
|---|---|---|---|---|---|---|
| EAGLE-3 链(6 步,验 7) | 144 | 1760 | 1.25 | 3.21× | 4.81× | 8 |
| EAGLE-3 树(深 6,验 32) | 164 | 3091 | 2.13 | 1.88× | 2.82× | 8 |
| DFlash(块 16,验 16) | 82 | 2041 | 1.39 | 2.88× | 4.32× | 8 |
| DDTree(块 16,树 32 节点) | 82 | 3091 | 2.08 | 1.93× | 2.89× | 8 |
| DSpark(验 8) | 82 | 1795 | 1.23 | 3.25× | 4.88× | 8 |
| DSpark(验 16) | 82 | 2041 | 1.39 | 2.88× | 4.32× | 8 |
| Medusa-4(验 32) | 7 | 3091 | 2.03 | 1.97× | 2.96× | 32 |

普通自回归为 1529 us/token(654 tok/s)。块扩散 drafter 的层数(3 层)、host 每步开销(2 us)、链路单跳延迟是假设值。

- **在默认链路带宽下,大树代价偏高。** 32 节点的树(DDTree、EAGLE-3 树)验证代价是 16 节点链的约 1.5 倍。例如 DFlash 实测 τ=5 时,DDTree 要达到约 τ≥7.5 才能赢。
- **DSpark 的动态验证长度很契合这种芯片。** 验证代价在 8~16 之后陡增,按置信度截短验证长度能省下真实的时间。实现方式是对每档长度各预编译一段静态程序,由 host 选择执行哪一段(`specdec.best_bucket`)。
- **树方法是否值得,取决于互联带宽。** 链路带宽 ×4 后,N=32 只贵 8%,DDTree 这类大树才能把多接受的 token 变成真正的加速。
- **τ 需要实测。** 本模型只给出芯片这一侧的代价。各方法的 τ 取决于 drafter 和数据,可以在 GPU 上测出来再代入。

## 已知限制 / 路线图

### 已完成

**编译器与模拟器**
- [x] `tsp-lower`:多芯片切分、需求分析、静态 SRAM 分配、结果投递;自动 padding
- [x] `tsp-schedule`:带资源预约表的时空调度(stream 对角线、端口、链路、各单元状态)
- [x] 周期级模拟器独立核对全部时序承诺;结果与 numpy 参考逐字节对拍;模拟周期数 = 编译器算出的周期数
- [x] 层模板复用(借鉴 torch_tpu):一层编译、多层盖章,段级调度让相邻层重叠
- [x] 编译器核心提速 3.7×(属性对象缓存、端口占满时跳转);持久化编译缓存;Chrome / Perfetto 时间线

**算子与模型结构**
- [x] 矩阵乘(int32 bias、逐通道重量化)、残差加、逐元素乘、查表激活、RMSNorm(全 1 矩阵求和)、RoPE
- [x] 注意力:GQA、KV cache 追加、因果 / 树注意力 mask(SXM 置换 + 转置器)
- [x] 注意力提速:两遍 softmax(归一化放到 AV 之后,Σe 用全 1 矩阵求)、序列并行(位置切到多颗芯片,按 log-sum-exp 合并)
- [x] MoE:运行时 top-k 路由 + 间接寻址,时序与路由无关
- [x] MLA(吸收形式,共享潜向量 cache)
- [x] Gated DeltaNet(float32 递推状态)+ 短卷积;Qwen3-Next 式混合模型
- [x] DSA / CSA 稀疏注意力(indexer + top-k + 间接取行);V4 式 CSA 块(压缩器 + indexer + 窗口)

**数值格式**
- [x] int8、FP8(E4M3 / E5M2)数据通路,格式写在张量类型上
- [x] NVFP4 权重:一个向量装两行,装权重带宽减半,仍是精确整数累加

**多芯片**
- [x] C2C 链路建模;流水线并行 × 张量并行;跨 node

**推理流程、前端与分析工具**
- [x] 投机解码(链式、树式)在模拟芯片上完整运行,输出与贪心解码逐 token 一致
- [x] HuggingFace LLaMA 导入 + 校准量化;PyTorch 前端(torch.fx;换成 torch-mlir 时只需把 linalg 图接到 `tsp-lower` 前)
- [x] 解析性能模型(与周期级模拟对拍,平均误差 5%);模型库(DeepSeek V3 ~ V4.1、Qwen3 ~ 3.8);投机解码代价模型(盈亏平衡 τ*)

### 已知限制

**硬件模型**
- 装权重速率、各单元延迟、链路延迟、SXM 能力都是假设值(见“硬件模型”一节)。结论应看趋势和相对比较,**不能当作对真实芯片的预测**。
- 装权重口按“每拍 8 个向量”计。FP4 的行速率翻倍依赖这个假设;如果真实瓶颈在 MXM 每拍能写入的行数,FP4 不会提速。

**注意力**
- 每颗芯片上 B·H ≤ 320(查询多时需要按 query 分块),KV 维 ≤ 4 × 320。
- 序列并行最多 8 段(合并时每拍最多 8 个 SXM 置换),只在一个 node 的直连芯片之间;编译器还没有实现“按 head 切”的注意力(性能模型里有)。
- 合并时各段输出和合并权重都是 8 位,比单芯片多一次量化(误差与不分段相当)。
- 稀疏注意力:B = 1;indexer 一次最多扫 320 个位置;V4 的压缩器用深度卷积近似可学习池化;HCA 的整层 decode 循环没有做。

**线性注意力(Gated DeltaNet)**
- dv 必须整除 320(每个 head 不跨 tile)。
- 只支持逐 token decode:投机解码需要每个 token 之后的中间状态才能按接受长度回滚。
- q/k 用 FP8 时误差偏大:4 层纯 GDN 的 logits 余弦相似度约 0.96,纯注意力约 0.99(机理见上文)。

**编译器**
- 层模板复用只支持单个流水线 stage(`n_chips == tp`),且要求各层结构完全相同;混合层型(如 3 GDN + 1 注意力)会回退整体编译。
- 只支持直连链路(node 内全互联、node 间相邻芯片),没有多跳路由。
- MoE 整层放在 stage 的第一颗芯片上,没有专家并行。
- 多操作数到达时间不一致时不会自动经 SRAM 中转(当前降级策略下尚未遇到)。

**数值与模型**
- 激活只有 8 位(int8 / FP8),没有 16 位数据通路。
- FP4 只用于权重;W4A4 掉点大(见量化格式诊断)。160m 上 FP4 权重单 token 只快 1.23×(装权重只占约一半时间)。
- DeepSeek / Qwen 的新结构是随机权重的缩小版。`tsp.moe_ffn` 是 softmax top-k + ReLU FFN,与 DeepSeek 的 sigmoid 门控 + 共享专家 + SwiGLU 不完全一致;Qwen3-Next 全注意力层省略了 q/k norm、输出门、部分 RoPE。

### 路线图(按优先级)

1. **16 位激活数据通路。** 一个值占两条 stream,优先给 GDN 的 q/k 和残差流用。目标是把 4 层 GDN 的余弦相似度拉回 0.99,并量化它的带宽代价。
2. **层模板复用扩展。** 跨流水线 stage(出口经链路送到下一组芯片)、周期性混合层型。做完以后,70B 级模型也能在周期级模拟器上编译,而不只是靠解析模型估算。
3. **单 token 时间拆解。** 按层、按单元统计时间去向(装权重 / 注意力 / norm / 固定延迟)。160m 上 FP4 只快 1.23×,要先看清剩下的时间在哪里,再决定优化方向。
4. **注意力的其余部分。** B·H > 320 时按 query 分块;编译器里实现“按 head 切”的注意力,与序列并行组合(验证很多 token 时更划算);稀疏注意力的 B > 1、分块 top-k(indexer 扫描超过 320 个位置)、V4 HCA 的整层 decode 循环。
5. **GDN 投机解码。** 程序返回每个 token 之后的中间状态,host 按接受长度回滚。
6. **结构补全。** LayerNorm(在 RMSNorm 基础上用全 1 矩阵再求 Σx);多跳路由;MoE 专家并行;模调度(相邻层的指令更细粒度地交错)。
7. **借鉴 torch_tpu 的其余部分。** 按 320 分桶 + 并行编译;调度 / 内存校验器;OpInfo 式对拍;HF 模型的 FX 规范化。
8. **块式 drafter(DFlash / DSpark 式)。** 一次前向出整块草稿,需要训练好的 drafter 权重;随机权重下的接受率没有意义。

## 参考资料
- Abts et al., *Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads*, ISCA 2020
- Abts et al., *A Software-defined Tensor Streaming Multiprocessor for Large-scale Machine Learning*, ISCA 2022 —— <https://groq.com/isca-2022-paper/>
- Groq RealScale 芯片间互联文档
- xDSL:<https://github.com/xdslproject/xdsl>
