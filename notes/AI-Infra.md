# AI Infra 面试复习资料

> 本资料汇编 AI 编译器、端侧部署、GPU 算子、大模型推理系统、训练与分布式并行方向的面经，并补充前沿开源模型的架构演进。
>
> - 第 1–4 章按技术方向收录各公司面经，每场面试保留原稿可识别的公司、轮次和问题；第 5 章是模型架构综述；第 6、7 章是模拟面试复盘和分布式训练专题答案；第 8 章是 GPU 与推理的基础知识速查，基础薄弱时建议先读第 8 章；第 9 章是 CUDA 手写题模板（代码在 RTX 5090 上测试过），第 10 章是 Python 与 C++ 基础，第 11 章对比主流推理引擎。
> - 题目下的「原文要点 / 原文示例」来自面经原作者；「详解 / 参考要点」为整理补充。
> - 同一考点只在一处详细展开（下表「主讲」一列），其他场次只给要点并注明"详见 x.x"，避免重复。
> - 性能数字均为原作者的示例，需结合硬件、框架版本和测试条件理解。面试中只讲自己真正做过、经得起追问的内容。
> - 简历上四个项目的答题详解（含本仓库 tspc 的编译器与模拟器）单独放在 [项目经历-面试答题详解.md](项目经历-面试答题详解.md)。

## 目录

- **第 1 章 AI 编译器与端侧部署**
  - 1.1 MLIR 与 NPU 部署问答
  - 1.2 NVIDIA 框架岗位面试（含 Column / Row Parallel 详解）
  - 1.3 字节跳动编译器岗位
  - 1.4 PTQ 与 QAT 的编译器问题
  - 1.5 RK3588 与 MCU 部署面试
  - 1.6 MLIR Tensor DSL 项目与通用问题
- **第 2 章 GPU 架构与算子优化**
  - 2.1 地平线算子开发面试
  - 2.2 Kimi AI Infra 一面
  - 2.3 摩尔线程 AI Infra 一面
  - 2.4 阿里云 AI Infra 一面与二面
  - 2.5 平头哥性能分析一面
  - 2.6 字节跳动 AI Infra 二面
- **第 3 章 大模型推理系统**
  - 3.1 NVIDIA AI Infra 一面
  - 3.2 字节跳动社招 AI Infra 一面
  - 3.3 小米推理框架团队
  - 3.4 字节跳动 AI Infra 三面
  - 3.5 腾讯混元推理团队二面
  - 3.6 蚂蚁 AI Infra 一面
  - 3.7 百度 AI Infra 一面
  - 3.8 通用推理服务与后端问题
  - 3.9 推理方向面试：基础题与实习追问（CP / DCP）
- **第 4 章 训练框架与分布式并行**
  - 4.1 字节跳动芯片部门训练方向一面
  - 4.2 拼多多 AI Infra 二面
  - 4.3 沐曦 AI 工程师面试
  - 4.4 字节跳动大模型算法一面
  - 4.5 NVIDIA 测试开发实习一面
- **第 5 章 前沿开源模型架构演进（2024-12 至 2026）**
- **第 6 章 大模型推理模拟面试复盘**
  - 6.1–6.11 Prefill / Decode、KV Cache、GQA 与 PagedAttention、W4A16、FlashAttention、投机解码、NCU 看 GEMV、Continuous batching、张量并行、RMSNorm、TTFT / TPOT
  - 6.12–6.14 延伸：NCU 指标对比、推理 Top 5 kernel、SwiGLU
  - 6.15 复盘总结
- **第 7 章 分布式训练参考答案**
  - 7.1–7.4 DP / TP / PP 组合、ZeRO 与 FSDP、Ring AllReduce、显存怎么压
  - 7.5–7.9 梯度检查点、GPU 利用率震荡、NVLink / IB / RoCE、Checkpoint 与续训、LoRA / QLoRA
- **第 8 章 基础知识速查（GPU 与推理）**
  - 8.1–8.5 GPU 执行模型、存储层次、合并访存、同步与原子操作、Stream 与 CUDA Graph
  - 8.6–8.8 浮点格式、峰值算力与性能估算、集合通信原语
  - 8.9–8.10 一次前向与采样、怎样正确地测性能
- **第 9 章 CUDA 手写题模板**
  - 9.1–9.3 通用骨架、归约、按行 Softmax
  - 9.4–9.6 前缀和、矩阵转置、分块 GEMM
  - 9.7 手写题的答题顺序
- **第 10 章 Python 与 C++ 基础**
  - 10.1 Python：对象模型、拷贝、生成器、内存管理、并发、类、复杂度、与 C++ / CUDA 衔接
  - 10.2 C++：指针与引用、类的基础、对象生命周期、多态与继承、编译链接与内存布局、智能指针、异常、STL 与容器、模板与类型推导、并发、未定义行为、整数与位运算、lambda、C++11–23 新特性、五道手写题
- **第 11 章 推理引擎对比：vLLM、SGLang、TensorRT-LLM、llama.cpp**
  - 11.1 总览对比
  - 11.2–11.5 各引擎的架构与取舍
  - 11.6–11.7 选型与公平对比、常见面试问答
- **附录 A 来源链接**
- **附录 B 原稿截图说明**

## 高频考点交叉索引

同一考点在多家面试中反复出现，复习时可以按考点串读：先读「主讲」位置的完整讲解，再看其他场次的问法。

| 考点 | 主讲 | 其他出现 |
|---|---|---|
| MLIR：Dialect、Pass、Pattern、Lowering | 1.1 Q1–Q2 | 1.3、1.4 |
| 算子融合与拆分 | 1.1 Q3 | 2.6 |
| 量化基础：公式、粒度、校准、PTQ / QAT | 1.6 Q4 | 1.4、1.5、4.2 |
| 量化掉点修复、敏感度分析、混合精度 | 1.1 Q4 | 1.5、1.6 Q5、2.1 |
| weight-only（W4A16）与 W8A8 / FP8 各自在哪个阶段加速 | 6.4 | 3.8 |
| 低比特格式：FP8、MXFP、NVFP4 | 3.7 格式表 | 2.1、2.2、3.5 |
| GPTQ / AWQ / SmoothQuant | 4.4 Q8 | 3.8 |
| Prefill vs Decode、算术强度 | 6.1 | 1.6 补充、3.7、3.9 |
| GEMM 分块、边界处理 | 1.6 Q1–Q2 | 2.1、9.6（代码与实测） |
| GEMV、memory-bound 算子 | 2.3 | 3.2、6.7 |
| NCU 指标、Profile 热点 kernel | 6.12、6.13 | 2.3、2.5 五 |
| RMSNorm、SwiGLU | 6.10、6.14 | 2.6 |
| Shared Memory Bank Conflict（Padding / Swizzle / 统计） | 2.4 二面 | 1.6 Q3、2.5 手撕、2.6、3.7、9.5、9.6 |
| Ampere → Hopper → Blackwell（TMA、WGMMA、TMEM、tcgen05） | 3.5 一 | 2.2、2.4、2.6 |
| TMA 与 cp.async、mbarrier | 2.6 一–二 | 2.2 |
| Occupancy、Persistent Kernel | 2.6 三 | 2.2 |
| FlashAttention、Online Softmax | 1.6 Q6–Q7（入门）、4.4 Q1（推导与反向） | 2.4（FA1–FA4）、2.5（FA3）、3.2、3.4、6.5、9.3 |
| LSE 合并（Ring / DCP / Split-KV） | 2.2 详解 3 | 3.4 |
| KV Cache 优化、PagedAttention、Prefix / Radix Cache、多级缓存 | 4.3（优化清单）、3.3（多级缓存） | 1.1 Q8、2.1、3.1、3.7、3.8、6.2、6.3、11.2–11.3 |
| KV Cache 量化（INT8 / FP8）的收益与风险 | 3.9 Q5 | 1.1 Q8、4.3 |
| Continuous batching、TTFT / TPOT | 6.8、6.11 | 3.1、3.4、3.8、3.9 |
| PD 分离、路由、调度 | 3.2、3.5 二（路由打分） | 3.3 |
| 投机解码 | 4.4 Q9 | 3.2、3.9、6.6 |
| 张量并行 Column / Row | 1.2 | 3.3、6.9 |
| Ulysses、Ring Attention、DCP | 2.2 详解 2 | 3.4、3.7、4.2、4.4 Q10 |
| Ring 与 All-Gather 式 CP 对比；DCP 的收益归因、开销取舍与精度验证 | 3.9 Q6–Q12 | 2.2 详解 2 |
| MoE EP、DeepEP、通信计算重叠 | 2.2 详解 1、2.5 一 | 3.3、3.4、4.1 |
| DP / TP / PP 组合、通信量、PP bubble | 7.1、4.4 Q5 | 1.2、4.1、3.9 Q9（bubble 怎么实测） |
| ZeRO / FSDP 显存账与流程 | 7.2 | 4.1、4.3、4.4 Q5 |
| Ring AllReduce、互联（NVLink / IB / RoCE） | 7.3、7.7 | 1.2、4.1 |
| 训练显存优化、梯度检查点 | 7.4、7.5 | 4.1 |
| 训练稳定性工程：利用率震荡、Checkpoint 与续训 | 7.6、7.8 | 2.4 一面、4.1 |
| 微调：LoRA / QLoRA / 全量 | 7.9 | 3.8 |
| MLA、稀疏注意力、线性注意力 | 3.2 Q13–Q14、第 5 章 | 3.4、4.3、3.9 Q11（MHA / MQA / GQA / MLA 的 KV 布局） |
| 性能分析方法：Roofline、nsys / ncu、MFU | 2.3 详解 2、2.4 一面 | 1.1 Q10、3.2、3.7、6.7、7.6 |
| GPU 执行模型、存储层次、合并访存 | 8.1–8.3 | 2.1、2.3 |
| 同步、原子操作、内存可见性 | 8.4 | 2.1 代码题检查清单 |
| Stream、Event、CUDA Graph | 8.5 | 2.6 三、6.13 |
| 浮点格式（FP32 → FP4）、次正规数、舍入 | 8.6 | 3.7、4.4 Q11 |
| 峰值算力、ridge point、参数量与显存估算 | 8.7 | 1.6 补充、2.6 六、5.3.3、6.1、6.2 |
| 集合通信原语 | 8.8 | 7.1、7.3 |
| 一次前向流程、采样方法 | 8.9 | 3.8 第 4 题 |
| 性能测量方法学（热身、计时、L2、锁频） | 8.10 | 1.1 Q10、2.1 第 21 题、11.6 |
| 手写 kernel 模板：归约、Softmax、前缀和、转置、分块 GEMM | 9.1–9.6 | 1.6 Q1、2.3 详解 4、2.5 六、3.4 代码题、6.10 |
| Python 基础：对象模型、拷贝、生成器、GC、多进程与 CUDA | 10.1 | 3.1 Q8–Q12 |
| C++ 基础：指针与引用、类、多态与继承、编译链接与内存布局、异常、STL、类型推导、并发、新特性；手写 shared_ptr、阻塞队列、String、单例、memmove | 10.2 | 1.6 Q8–Q12、3.3（LRU） |
| 推理引擎对比与选型（vLLM / SGLang / TensorRT-LLM / llama.cpp） | 第 11 章 | 3.1 Q7、3.3、3.6 Q2 / Q5、4.3 |
| ML 基础：正则、Dropout、BERT、双塔检索、手写 backprop | 1.2 | — |
| 长上下文：RoPE 外推、attention sink | 4.4 Q2 / Q10 | — |
| 训练算法：RLHF（PPO / DPO）、MoE 路由稳定性、Scaling Law | 4.4 | — |
| 端侧部署：ONNX 导出、RKNN、MCU | 1.1、1.5 | — |
| 自我介绍与项目讲法 | 3.1 Q1、1.1 项目追问 | 1.5、3.8、4.5 |

## 第 1 章 AI 编译器与端侧部署

### 1.1 MLIR 与 NPU 部署问答

> 来源：AI 编译器学长 · 知乎

#### Q1 MLIR 的 Dialect 机制是什么？为什么这么设计？

> **原文要点**：Dialect 是 MLIR 的核心抽象，允许不同硬件层级定义专属表达方式，解决 IR 碎片化问题。
>
> **原文示例**：结合做过的 Lowering 讲——"我在做 TopDialect 到 TpuDialect 的 Lowering 时，不同 Dialect 之间的 Op 映射关系是……这样设计的好处是……"

##### 1. 一句话定义

Dialect 是 MLIR 里的命名空间和扩展单元，用来把一组 Op、Type、Attribute 以及它们的语义约束（Verifier、Trait、Interface、Canonicalization）打包在一起。不同抽象层级（图层、量化层、硬件层、LLVM 层）各自定义一个 Dialect，**同一个 Module 里可以混合多个 Dialect 共存**，通过 Pattern Rewrite 逐步 lowering，同时复用同一套基础设施。

##### 2. Dialect 由什么组成

| 组成 | 作用 | 定义方式 |
|---|---|---|
| Operation | 计算或结构单元，例如 `top.Conv`、`tpu.Conv2D` | ODS (TableGen) `def XXX_Op` |
| Type | 值类型，例如 `!quant.uniform<i8:f32, 0.1>`、`memref` | `TypeDef` |
| Attribute | 编译期常量，例如 stride、pad、量化 scale | `AttrDef` |
| Trait | 结构性质，例如 `Pure`、`SameOperandsAndResultType` | 通用 Trait 加自定义 |
| Interface | 让 Pass 跨 Dialect 调用统一接口，例如 `InferShapedTypeOpInterface` | `OpInterface` |
| Verifier | Op 级别的合法性检查 | `hasVerifier = 1` |
| Folder / Canonicalizer | 常量折叠、局部化简 | `hasFolder`、`hasCanonicalizer` |

**关键点**：Op 本身只是 "名字 + operands + results + attributes + regions" 的通用结构，语义由 Dialect 的 Trait、Interface 和 Verifier 赋予。所以通用 Pass（CSE、DCE、Inliner）可以在不认识具体 Op 的情况下工作，只需查询 Trait 和 Interface。

##### 3. 为什么这么设计

| 问题（MLIR 之前） | Dialect 的解决方式 |
|---|---|
| **IR 碎片化**：TF Graph、XLA HLO、TVM Relay/TIR、TFLite、各厂商私有 IR 各成一套，parser、printer、pass manager、验证、序列化重复造轮子 | 所有 Dialect 共享同一套基础设施，新硬件只需定义 Dialect 和 Pattern |
| **抽象鸿沟**：从框架图直接降到指令，一步跨度太大，优化信息过早丢失 | **渐进式 lowering**：每层只做一件事，在合适的层做合适的优化（图融合放高层、tiling 放中层、寄存器分配放底层） |
| **高层语义丢失**：降到 LLVM IR 后，"这是一个 Conv" 的信息就没了 | 高层 Dialect 保留领域语义，优化在语义最丰富的层完成 |
| **扩展性差**：给固定 IR 加新 Op 需要改核心代码 | Dialect 是开放的，第三方可以独立定义，不用修改 MLIR 核心 |
| **异构共存**：一个模型里有部分 Op 跑 TPU、部分 fallback 到 CPU | 同一个 Module 中 `tpu.*` 和 `func`、`arith`、`scf` 可以共存，partial conversion 只转换能转的部分 |

**本质**：把编译器从"一条固定的 IR 流水线"变成"可组合的 IR 生态"。Dialect 是复用单元，Pattern 是变换单元，Pass 是调度单元。

##### 4. Lowering 的机制

MLIR 的 Dialect Conversion 框架由四个部分组成：

```cpp
// 1. ConversionTarget：声明转换后哪些 Op 合法、哪些必须消除
ConversionTarget target(ctx);
target.addLegalDialect<tpu::TpuDialect, func::FuncDialect>();
target.addIllegalDialect<top::TopDialect>();
target.addLegalOp<top::WeightOp, top::NoneOp>();   // 部分 Op 保留到后续 Pass 处理

// 2. TypeConverter：处理类型变化，例如 f32 tensor → 带量化信息的 i8 tensor
// 3. RewritePatternSet：每个 Op 的映射规则
RewritePatternSet patterns(&ctx);
populateTopToTpuPatterns(patterns, chip, quantMode);

// 4. 驱动：partial 允许残留合法 Op，full 要求全部合法
if (failed(applyPartialConversion(module, target, std::move(patterns))))
  signalPassFailure();
```

| 驱动方式 | 语义 | 适用场景 |
|---|---|---|
| `applyFullConversion` | 所有 illegal Op 都必须被转换，否则失败 | 最终降到单一目标 |
| `applyPartialConversion` | 只转换能转的，其余保留 | 异构 fallback、分阶段 lowering |
| `applyPatternsGreedily` | 不检查合法性，反复应用到不动点 | canonicalization、局部优化 |

##### 5. 示例完善：TopDialect → TpuDialect

这里以 tpu-mlir（算能开源编译器）的结构为例。**如果这段经历不是你本人做的，面试中不要直接套用**，见下文第 8 节。

###### 5.1 整体流水线

```
ONNX / PyTorch / TFLite
      │ model_transform（前端导入）
      ▼
 Top Dialect   硬件无关、精度无关（f32），表达"算什么"
      │ shape infer → canonicalize（如 Conv+BN 融合）→ calibration（统计 threshold）
      ▼
 Tpu Dialect   绑定目标芯片和量化模式，表达"在这颗芯片上用什么精度怎么算"
      │ LayerGroup → 地址分配 → codegen
      ▼
 bmodel（指令 + 权重）
```

###### 5.2 Op 映射关系

| 映射类型 | 例子 | 说明 |
|---|---|---|
| **1:1** | `top.Conv` → `tpu.Conv2D` | 语义一致，但带上量化参数（multiplier、rshift）和芯片相关属性 |
| **1:N** | `top.Softmax`（INT8 模式）→ `tpu.Cast(i8→f16)` + `tpu.Softmax(f16)` + `tpu.Cast(f16→i8)` | 硬件不支持该精度时插入 Cast，做局部混合精度 |
| **N:1** | `top.MatMul` + `top.Add`（bias）→ `tpu.MatMul(with bias)` | 通常在 Top 层 canonicalize 先融合，再 1:1 降 |
| **按量化模式分发** | 同一个 `top.Conv` 分别走 LoweringF32 / F16 / BF16 / INT8 / INT4 | 一个 Pattern 内按 mode 分派到不同实现 |
| **按芯片分发** | BM1684X 与 CV18xx 的同名 Op 实现不同 | 每颗芯片注册一套 Pattern |
| **Fallback** | 硬件不支持的 Op → `tpu.GenericCpu` | 配合 partial conversion |
| **量化边界** | 精度不一致的 Op 之间自动插入 `tpu.Cast` / Requant | 由 TypeConverter 和后处理 Pass 保证类型一致 |

###### 5.3 Pattern 代码骨架（简化示意，非原样源码）

```cpp
// 通用模板：一个 Top Op 对应一个 Lowering 类，内部按量化模式分派
template <typename OpTy>
struct TopLowering : public OpRewritePattern<OpTy> {
  LogicalResult matchAndRewrite(OpTy op, PatternRewriter &rw) const override {
    switch (getQuantMode(op)) {          // 来自全局配置或 qtable 的逐层覆盖
      case QMode::F32:  LoweringF32(rw, op);  break;
      case QMode::F16:  LoweringF16(rw, op);  break;
      case QMode::INT8: LoweringINT8(rw, op, asymmetric); break;
      ...
    }
    return success();
  }
};

// INT8 Conv：根据 calibration 阈值计算 scale，把 f32 权重量化，生成 tpu.Conv2D
void ConvLowering::LoweringINT8(PatternRewriter &rw, top::ConvOp op, bool asym) {
  auto [in_scale, out_scale] = getCalibratedScales(op);      // 来自 calibration table
  auto w_i8   = quantizeWeight(op.getFilter(), per_channel);  // top.Weight → i8 权重
  auto [mul, shift] = computeRequant(in_scale, w_scale, out_scale);
  auto newType = getQuantInt8Type(op.getOutput(), asym);      // 结果类型带量化信息
  rw.replaceOpWithNewOp<tpu::Conv2DOp>(op, newType, operands,
      withAttrs(op, {"multiplier", mul}, {"rshift", shift}, {"quant_mode", "INT8"}));
}
```

###### 5.4 这样设计的好处

1. **关注点分离**：Top 层只管"算什么"，前端导入和图优化与芯片无关，可以复用到所有芯片；Tpu 层只管"在这颗芯片上怎么算"。新增一颗芯片时，主要工作是写一套新的 Lowering Pattern，前端完全不动。
2. **量化决策集中在边界上**：精度选择、scale 计算、Cast 插入都集中在 Top→Tpu 这一步完成。上层不用关心精度，下层拿到的是已确定精度的 Op，便于 codegen。
3. **逐层可验证**：每层 Op 都可以实现推理接口，Top 层用 f32 跑出参考结果，Tpu 层用量化参数模拟推理，然后逐层对比相似度（cosine、欧氏距离），能直接定位到是哪一层量化掉点。这是单一 IR 很难做到的。
4. **混合精度天然支持**：同一个 Module 里不同 Op 可以是不同精度，Cast 是显式 Op，可见、可优化（例如相邻的 Cast 对可以 canonicalize 消掉）。
5. **异构 fallback**：partial conversion 允许不支持的 Op 保留或降到 CPU Op，编译不会因为个别 Op 失败。
6. **复用基础设施**：Pass Manager、Pattern 驱动、Verifier、`.mlir` 文本 dump 都是现成的。调试时可以在任何阶段 dump IR，用 `mlir-opt` 单独跑某个 Pass 复现问题。

##### 6. 面试口述版（约 1.5 分钟）

> Dialect 是 MLIR 的核心扩展单元，每个 Dialect 定义一组 Op、Type、Attribute，以及 Verifier、Trait、Interface 等语义约束。它要解决的是 IR 碎片化问题：以前每个框架和每家硬件都有一套私有 IR，基础设施重复建设，而且从框架图直接降到指令跨度太大，高层语义过早丢失。MLIR 让不同抽象层各自定义 Dialect，在同一个 Module 里共存，通过 Dialect Conversion 框架渐进式 lowering，所有 Dialect 共享 Pass Manager 和 Pattern Rewrite。
>
> 以 Top 到 Tpu 的 lowering 为例。Top 层是硬件无关、f32 精度的图层，Tpu 层绑定具体芯片和量化模式。Op 映射主要有几类：大部分是 1:1，比如 `top.Conv` 到 `tpu.Conv2D`，但会根据 calibration 阈值算出 multiplier 和 rshift 写进属性；硬件不支持某个精度时是 1:N，比如 INT8 模式下的 Softmax 会插入两个 Cast，内部用 F16 计算；同一个 Op 会按量化模式和芯片分派到不同实现；不支持的 Op 通过 partial conversion fallback 到 CPU。
>
> 这样设计的好处，一是前端和图优化与芯片解耦，加新芯片只写 Pattern；二是量化决策集中在一个边界上；三是每层都能做推理对比，量化掉点能定位到具体层；四是混合精度和异构 fallback 是自然支持的。

##### 7. 常见追问

| 追问 | 答题要点 |
|---|---|
| ConversionPattern 和 RewritePattern 有什么区别？ | ConversionPattern 拿到的 operands 是已经过 TypeConverter 转换的值（adaptor），并配合 legality 检查和回滚；RewritePattern 用于贪心改写，不涉及类型转换 |
| 类型变了，上下游 Op 怎么衔接？ | TypeConverter 注册 source/target materialization，自动插入 cast（如 `unrealized_conversion_cast`），后续 Pass 再消除或换成真正的 Cast Op |
| 为什么 Conv+BN 融合放在 Top 层，而不放在 Tpu 层？ | 融合与硬件和精度无关，放在高层只需写一次；而且要在量化之前做，否则 BN 参数折叠进权重后 scale 会变，calibration 要基于融合后的图 |
| Interface 有什么用？ | 让 Pass 不依赖具体 Op。例如 shape 推导、FLOPs 统计、推理验证都通过 Interface 统一调用，新增 Op 只需实现接口，Pass 本身不用改 |
| MLIR 和 TVM 的 Relay/TIR 有什么区别？ | TVM 是固定的两层 IR；MLIR 是 IR 的框架，层数和语义由用户定义。TVM 的强项是 schedule 和 auto-tuning；MLIR 的强项是可组合性和基础设施复用 |
| 你在 lowering 中遇到过什么坑？ | 准备 1–2 个真实案例，例如量化后某层相似度骤降、按层对比定位后，发现是 per-tensor 量化不够，改为 per-channel |

##### 8. 结合个人经历

JD 写的是"lower to our instruction set and configuration images"，面试官会追问细节。如果 tpu-mlir 不是你亲手做过的项目，建议换成你实际接触过的 MLIR 栈。比较自然的切入点是 **CuTeDSL**：它基于 MLIR，从 Python DSL 到 PTX 也是多层 Dialect 渐进式 lowering。你可以讲 CuTe 的 layout 代数在哪一层被具体化，以及量化 kernel 中低比特类型、scale 如何在 IR 中表达。这些都能用第 3–5 节的框架去讲，而且经得起追问。

#### Q2 PassManager 是怎么工作的？

> **原文要点**：PassManager 组织和调度 Pass pipeline。具体的重写 Pass 调用模式匹配与重写机制，贪心重写驱动可反复应用模式，直到收敛或达到配置的迭代上限。
>
> **原文示例**：我写过一个冗余算子消除的 Pass，注册到 PassManager 之后……

PassManager 是按既定顺序调度、执行和管理一串 IR 变换 / 分析 Pass 的引擎。可以把每个 Pass 看成流水线上的一道工序（DCE、内联、融合、lowering……），PassManager 决定工序怎么排、怎么避免重复劳动、出错时怎么定位。它的职责有四项：

1. **编排**：把 Pass 串成有序 pipeline，满足先后依赖（例如先做常量折叠和 DCE，再做内联、向量化，最后 lowering 与代码生成）。
2. **嵌套与并行**：IR 有层级（Module → Func → Region / Block / Op）。模块级 Pass 扫描整个 Module；函数级或特定 Op 级 Pass 在各自作用域内调度，互不干扰的子单元（如不同函数）可以多线程并行。同一作用域的多个 Pass 放在一起跑，减少反复遍历 IR。
3. **分析缓存与失效**：CFG、支配树、活跃变量、别名分析等按需计算并缓存；每个变换 Pass 结束时声明哪些分析仍然有效，其余失效，避免用过时的分析算出错误代码。
4. **调试与报错**：每个 Pass 前后可 dump IR、统计耗时，定位"哪个 Pass 把 IR 改坏了"；Pass 失败时中止后续 Pass，并按 Location 报错。

##### MLIR 中的具体机制（面试重点）

| 环节 | 机制 | 关键 API / 细节 |
|---|---|---|
| 定义 | 在 `Passes.td` 中用 TableGen 声明 Pass（名字、命令行参数、依赖的 Dialect），生成 Pass 基类 | `def MyPass : Pass<"my-pass", "func::FuncOp">` |
| 注册 | 生成的 `registerXXXPasses()` 把 Pass 登记到全局注册表，`mlir-opt` 才能用命令行名字调用 | `PassRegistration<T>`、`PassPipelineRegistration` |
| 组装 | `PassManager` 本身是作用于顶层 Op（通常是 `builtin.module`）的 `OpPassManager`；嵌套的 pass manager 作用于子 Op | `pm.addPass(...)`、`pm.addNestedPass<func::FuncOp>(...)`、文本形式 `builtin.module(func.func(cse))` |
| 执行 | `pm.run(module)` 按顺序执行；嵌套层由 `OpToOpPassAdaptor` 遍历子 Op；子 Op 带 `IsolatedFromAbove` 特性时可多线程并行 | 调试时用 `--mlir-disable-threading` 关闭并行 |
| 分析 | `getAnalysis<T>()` 按需计算并缓存；Pass 结束时声明保留哪些分析，其余失效 | `markAllAnalysesPreserved()`、`markAnalysesPreserved<T>()` |
| 失败 | Pass 内调用 `signalPassFailure()`，PassManager 中止后续 Pass，并按 Location 报错；默认每个 Pass 后运行 Verifier | — |
| 观测 | 通过 `PassInstrumentation` 钩子实现 IR dump 和计时 | `--mlir-print-ir-before-all`、`--mlir-print-ir-after-all`、`--mlir-print-ir-after-failure`、`--mlir-timing` |

**Pass 的分类**（1.3 字节编译器面也问过）：

- 按作用对象：Module 级、Function 级、Op 无关（可挂在任意 Op 上）。
- 按功能：Analysis Pass（只读，计算分析结果）、Transform / Optimization Pass（CSE、Canonicalize、Inline、循环优化等）、Conversion / Lowering Pass（Dialect 之间的转换）。

**PassManager 与 Pattern 驱动的分工**：PassManager 只决定"跑哪些 Pass、按什么顺序、在哪个作用域"；Pass 内部再调用 Pattern 驱动——`applyPatternsGreedily` 反复匹配改写直到不动点（或达到迭代上限），`applyPartialConversion` / `applyFullConversion` 做带合法性检查的转换。

**结合"冗余算子消除 Pass"的示例**：

```cpp
// 1. 在 Passes.td 中声明后，实现 runOnOperation
struct RemoveRedundantOpsPass
    : public impl::RemoveRedundantOpsBase<RemoveRedundantOpsPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    // 例如：两个互逆的 transpose 相邻 → 直接用输入替换；恒等 reshape → 删除
    patterns.add<FoldDoubleTranspose, RemoveIdentityReshape>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

// 2. 组装进 pipeline
PassManager pm(&ctx);
pm.addNestedPass<func::FuncOp>(createRemoveRedundantOpsPass());  // 函数级，可并行
pm.addPass(createCSEPass());
pm.addPass(createCanonicalizerPass());
if (failed(pm.run(module)))
  return failure();
```

> 口述顺序：Pass 定义在哪一层、为什么（函数级，可并行）→ Pattern 怎么匹配和替换 → 怎么验证（lit + FileCheck 测试，前后各 dump 一次 IR 对比，再跑端到端精度）。

#### Q3 算子融合是什么？为什么要做？

> **原文要点**：把多个连续算子合并成一个，减少中间结果的读写。
>
> **原文示例**：Conv+BatchNorm+SiLU 融合后，单帧推理延迟从 16.2 ms 压到 11.8 ms，因为减少了片外 DDR 访问次数。

算子融合（Operator Fusion / Kernel Fusion）是指在深度学习编译优化或推理部署阶段，将计算图中原本独立执行的多个连续算子合并为单个内核函数（Kernel）或单一计算节点执行，使前驱算子的输出直接保留在高速片上存储（寄存器、Shared Memory / SRAM）中供后继算子消费，避免写回片外主存（HBM / DDR）再重新读取。

##### 一、未融合 vs 融合：硬件执行链路对比

以经典的 Conv → BatchNorm → SiLU 为例，假设输入特征图为 $X$，在未融合与融合两种模式下的硬件行为截然不同：

###### 1. 未融合执行（3 次独立 Kernel 调用）

1. Conv Kernel：从片外内存（DDR / HBM）读取输入特征图 $X$ 和卷积核权重 $W$，在计算单元完成乘加后，将中间激活张量 $Y_1$ 完整写回片外内存。
2. BatchNorm Kernel：重新从片外内存读取 $Y_1$ 及均值、方差、缩放偏移参数，逐元素计算归一化结果后，再次将中间张量 $Y_2$ 写回片外内存。
3. SiLU Kernel：第三次从片外内存读取 $Y_2$，计算 $Y_2 \cdot \sigma(Y_2)$，最后将最终结果 $Y_3$ 写回片外内存。

整个过程产生了 2 次完全多余的中间张量全局写回与重读，以及 3 次内核启动（Kernel Launch）与同步开销。

###### 2. 融合执行（参数折叠 + 单一 Epilogue 融合）

工程上对 Conv + BatchNorm + SiLU 分两步完成：

- 静态常量折叠（Constant Folding）：推理阶段 BatchNorm 的均值 $\mu$、方差 $\sigma^2$、缩放 $\gamma$ 和偏置 $\beta$ 均已固定，且与 Conv 均属于线性变换，因此可直接把 BN 参数数学合并进 Conv 的权重 $W$ 与偏置 $b$ 中，使 BN 在运行时完全消失。
- 后处理融合（Epilogue Fusion）：Conv 的累加器结果仍在寄存器（Register File）中时，直接紧接执行 SiLU 激活指令，只将最终的 $Y_3$ 一次性写回片外内存。

原文中单帧延迟从 16.2 ms 降至 11.8 ms（降低约 27.2%），主要正是消除了中间特征图反复进出片外 DDR 的带宽瓶颈与等待延迟。

##### 二、为什么要做算子融合？（四大核心收益）

1. 打破“内存墙”（Memory Wall），降低访存带宽与功耗
   - 逐元素算子（Element-wise，如 BiasAdd、BN、SiLU/GELU、Residual Add）和归约算子（Reduction，如 Softmax、RMSNorm）的计算密度极低，属于典型的 Memory-bound（访存受限） 算子。
   - 现代芯片（GPU / NPU）的片上寄存器/SRAM 与片外 HBM/DDR 带宽相差一到两个数量级，能耗更是相差数十倍。融合把中间结果锁在片上高速缓存中，直接削减 DDR/HBM 读写字节数。
2. 减少 Kernel Launch 与调度同步开销
   - 每次启动独立算子都伴随着 CPU 侧驱动下发、指令队列排队以及算子间的屏障同步（Barrier / Stream Sync）。当模型层数多、单算子执行时间极短（微秒级）时，调度开销甚至会超过计算本身；融合后多个算子共享一次启动与线程网格映射。
3. 提升并行度与计算单元利用率
   - 单独执行小算子或逐元素算子时，容易出现线程块分片小、流水线无法充分重叠的问题。将其并入主计算算子（如 Conv 或 GEMM）的尾声阶段（Epilogue），可以让计算流水线更紧凑地掩盖访存延迟。
4. 降低峰值临时显存占用
   - 无需为中间张量 $Y_1, Y_2$ 在片外内存中分配独立的缓冲区，减少了全局内存碎片和显存峰值压力，在端侧 NPU 或大 Batch 推理时尤为关键。

##### 三、常见的算子融合模式分类

| 融合类型 | 典型组合示例 | 核心优化逻辑 |
|---|---|---|
| 线性代数折叠（结构消除） | Conv + BN、Linear + BN | 推理期将相邻线性仿射变换合并为单一权重与偏置，零运行时开销 |
| 主算子 + Epilogue 融合 | Conv/GEMM + Bias + SiLU/GELU + Residual | 乘加结果留在寄存器内直接做逐元素运算，只写出最终张量 |
| 连续访存密集算子融合 | RMSNorm + RoPE、Softmax + Dropout/Mask、Add + LayerNorm | 避免多趟扫描同一块输入数据，单次加载完成多步变换与规约 |
| 复杂多阶段算子融合 | FlashAttention（QK^T + Mask + Softmax + PV） | 通过分块（Tiling）与在线归一化（Online Softmax），将原本 $O(N^2)$ 的中间注意力矩阵彻底消除，不落片外显存 |
| 多分支/水平融合（Horizontal Fusion） | Q/K/V 三个独立 Linear 合并为单个大 QKV GEMM | 复用同一份输入读取，扩大矩阵规模以提升硬件算力利用率 |

##### 四、算子融合的工程代价与边界限制

算子融合并非越多越好，实际编译器（如 TensorRT、TVM、Inductor、MLIR）在决定是否融合时必须权衡以下限制。这也是 2.6"大融合 kernel 为什么最后可能拆开"的答案：

- **寄存器与片上存储压力**：把过多逻辑塞进单个 kernel，单线程寄存器用量或 Shared Memory 占用大增，Occupancy 下降，严重时寄存器溢出（Register Spill）到 Local Memory，反而更慢。
- **数据依赖与同步壁垒**：前后算子之间有全局跨块归约依赖（例如必须等所有分块算完全局最大值才能继续）时，硬融合需要昂贵的全局同步或多次重算；kernel 内部的 barrier 和复杂分支也会让部分线程空等。
- **丢失并行与重叠机会**：原本可以放在不同 stream 上并行的独立工作，或可以与通信重叠的计算，被绑进一个大 kernel 后反而只能串行。
- **形状变化与调优复杂度**：动态 shape 下，融合 kernel 的地址对齐、边界分支和调优空间都会膨胀。

#### Q4 做过 INT8 量化吗？精度掉了怎么修？

> **原文示例**：YOLOv8 的检测头对量化很敏感，我用敏感度扫描定位到这几个层，对它们改用 FP16，其他层保持 INT8，mAP 掉点从 3.2% 控制到 0.8% 以内。

INT8 量化的核心思路是把原本 FP32/FP16 的权重或激活映射到 8 位有符号/无符号整数（范围通常为 [-128, 127] 或 [0, 255]），借助缩放因子（Scale）与零点（Zero-Point）做近似计算，从而降低显存占用并调用硬件的 INT8 张量核/指令加速。量化公式、粒度和校准算法的基础见 1.6 Q4，本题重点讲掉点的原因和修复，是"敏感度分析 + 混合精度"的主讲位置。

##### 一、INT8 量化为什么会掉精度？

1. 动态范围与离群值挤压（Outlier / Clipping）：INT8 只有 256 个离散档位。若某层存在极端值或长尾分布，直接按最大绝对值算 scale 会导致大部分正常数值挤在很少的量化区间里，丢失细粒度差异；若做截断（Clip）又会直接裁剪掉极值信息。
2. 敏感层对数值误差放大：不同网络结构对量化噪声的容忍度差异很大。例如检测类模型的检测头（Detect Head）直接输出类别置信度与回归框坐标，微小的数值扰动在经过后处理阈值或 IoU 过滤后，容易演变成漏检、误检或框定位偏移；注意力机制中的 Softmax 前后或残差支路也常比较敏感。
3. 校准集（Calibration Dataset）代表性不足：训练后量化（PTQ）依赖校准数据统计激活分布。若校准集样本少、缺乏极端光照/遮挡/小目标或长尾场景，统计出的 scale 就会失真，导致真实测试集掉点明显。
4. 量化粒度与对称/非对称选择不当：权重常用逐通道（Per-Channel）量化以减少通道间尺度差异，而激活常采用逐张量（Per-Tensor）或逐 Token/块量化；若对非对称分布强行用对称量化，或缩放颗粒度过粗，误差会进一步放大。

##### 二、INT8 精度掉了怎么排查与修复？

在工程落地中，通常按“先看数据与校准 → 再做逐层敏感度分析与混合精度 → 必要时上 QAT 或结构/算子级调整”的顺序推进：

###### 1. 检查校准集与基础量化配置

- 扩充并贴近真实分布的校准集：确保校准样本覆盖业务中的关键场景（如小目标、密集目标、暗光/逆光、复杂背景），通常几百到上千张有代表性的样本即可明显改善 PTQ 统计偏差。
- 优化量化粒度与校准算法：权重优先采用 Per-Channel（而非 Per-Tensor）；激活可对比 MinMax、Entropy（KL 散度）、Percentile 等校准方法，缓解离群值对 scale 的拉扯。

###### 2. 逐层敏感度扫描 + 混合精度回退（Mixed Precision）

- 敏感度扫描（Sensitivity Analysis）：逐层或分组将当前层临时回退到 FP16/FP32（其余层保持 INT8），在验证集上评估指标（如 mAP、准确率、BLEU/困惑度或层间输出余弦相似度/MSE），找出对精度影响最大的“高敏感层”。
- 精准回退（如 YOLOv8 Detect Head 改用 FP16）：只把 Top-K 敏感层恢复为 FP16，其余占计算/访存大头的 Backbone/Neck 层继续保留 INT8。
  - 效果权衡：回退少量敏感层通常只增加极小的延迟或显存开销，却能把掉点从不可接受的幅度（如示例中的 3.2%）压回可接受范围（如 < 0.8%），在精度与推理速度之间取得最佳折中。

###### 3. 进阶修复手段（PTQ 仍不达标时）

- 量化感知训练（QAT, Quantization-Aware Training）：在微调阶段插入伪量化节点（FakeQuant），让网络权重在反向传播中提前适应量化噪声，通常能把纯 INT8 的精度拉回接近 FP16 水平，但需要训练算力与标注/蒸馏数据。
- 平滑/重参数化或算子调整：对激活离群值严重的层，可结合通道缩放迁移（类似 SmoothQuant 思路把激活难度转移到权重）或调整特定层的融合/归一化方式。

##### 三、面试或复盘时如何把这类案例讲扎实？

讲 YOLOv8 检测头这类案例时，建议突出三个关键逻辑：

1. 现象与根因：检测头直接决定分类得分与边界框回归，对量化误差敏感，全量 INT8 会导致 mAP 下降较明显（如 3.2%）。
2. 定位方法：通过逐层/分模块敏感度扫描量化每层对最终指标或输出误差的贡献，锁定关键敏感层，而不是盲目整网重训或整网退回 FP16。
3. 取舍闭环：仅对敏感层启用 FP16、主干保持 INT8，在保证端到端推理加速收益的同时，将 mAP 掉点控制在业务容忍阈值内（如 0.8% 以内）。

#### Q5 ONNX 到 NPU 执行的完整流程是什么？

> **原文示例**：ONNX 解析生成 TopDialect IR → 图优化（算子融合 + DCE + 常量折叠）→ INT8 量化校准 → Lowering 到 TpuDialect → LayerGroup 内存编排和指令调度 → 代码生成 BModel → NPU 加载执行 + Profiling。要能一口气说完，每一步都说清楚。

| 阶段 | 做什么 | 产物 / 可追问点 |
|---|---|---|
| 1. 前端导入 | 解析 ONNX（注意 opset 版本、把动态 shape 固定），每个节点映射为 Top Op | Top Dialect 的 `.mlir`；不支持的 Op 在这一步暴露 |
| 2. 图优化 | shape 推导、常量折叠、DCE、Conv+BN 折叠、算子融合、layout 规整 | 优化后的 Top IR；可与原 ONNX 做 f32 逐层比对 |
| 3. 量化校准 | 用校准集跑 f32 推理，统计每层激活分布（MinMax / KL / Percentile），生成 calibration table；可用 qtable 指定混合精度 | 每层 threshold / scale |
| 4. Lowering | Top → Tpu，按芯片和量化模式分派实现，计算 multiplier / rshift，必要时插入 Cast | Tpu Dialect；可逐层模拟量化推理，与 f32 结果比较 cosine |
| 5. LayerGroup 与地址分配 | 把多层分组，组内按 N / H / C 切片，使数据驻留片上 SRAM，只有组的边界才回 DDR；分配地址并安排时序，让搬运与计算并行 | 内存布局与指令时序 |
| 6. 代码生成 | 生成芯片指令序列，打包权重 | BModel |
| 7. 部署与验证 | Runtime 加载 BModel，比对输出，Profiling 查看各层耗时和 DDR 带宽 | 端到端延迟、精度、带宽利用率 |

#### Q6 在 NPU 上部署过什么模型？性能怎么样？怎么优化的？

> **原文示例**：YOLOv8，4 路 1080P 视频 30 FPS 实时检测。CBS 模块手工融合后延迟从 16.2 ms 降到 11.8 ms，静态内存编排减少 DDR 访问量约 20%。或者 Qwen 大模型，W8A8 量化后推理速度提升 3.2 倍，首 token 延迟控制在 80 ms 以内。

**答题结构**：模型与场景 → 指标要求（延迟 / 吞吐 / 精度）→ 瓶颈定位方法 → 具体优化及各自收益 → 最终结果与测试口径（硬件、batch、输入尺寸、计时范围）。每个数字都要能说清来源，经得起"怎么测的"追问。

#### Q7 LayerGroup 是什么？怎么做算子切分和内存编排？

> **原文示例**：LayerGroup 把多个算子分组，同一组内的数据留在片上内存复用，避免反复搬进搬出 DDR。做 YOLOv8 时，通过静态内存编排把片外 DDR 访问量降了约 20%。

**补充要点**：

- **为什么要分组**：片上 SRAM 容量有限，整层的输入输出往往放不下；逐层回写 DDR 又会让访存成为瓶颈。分组后只有组的输入和输出经过 DDR，组内中间结果全部留在片上。
- **怎么切分**：组内张量放不下时，沿 batch / H / C 等维度切 slice，每个 slice 依次流过组内所有层。沿 H 切分时，卷积的感受野会让相邻 slice 有重叠区域（halo），需要从输出反推每层的输入范围。
- **怎么分组**：本质是搜索问题——组越大，DDR 访问越少，但片上内存压力和 halo 带来的重复计算越大。常用动态规划或贪心，目标是"片上内存放得下且估算周期最少"。
- **内存编排**：静态分析每个张量的生命周期，复用地址（类似寄存器分配）；安排 DMA 与计算流水（ping-pong buffer），让加载下一个 slice 与计算当前 slice 重叠。

#### Q8 KV Cache 在 NPU 上怎么管理？

> **原文示例**：用显存池化管理，预分配固定空间给 KV Cache，避免动态分配引起的内存碎片和延迟抖动。Qwen 部署时首 token 延迟控制在 80 ms 以内。PagedAttention 也是一个思路，但我们的场景显存够用，池化管理更简单高效。

**补充要点**：端侧 NPU 通常要求静态 shape 和静态地址，所以常按最大上下文长度预分配 `[layers, 2, max_seq, kv_heads, head_dim]` 的连续缓冲区，decode 时按位置写入，attention 用有效长度做 mask。并发请求多、长度差异大时，再考虑分页（PagedAttention）或分桶预分配；还可以把 KV 量化为 INT8 / FP8，同时减少容量和带宽。完整的 KV Cache 优化清单见 4.3。

#### Q9 部署时遇到不支持的算子怎么办？

> **原文示例**：先看能不能用已有算子组合替代，比如用 Conv + Elementwise 拼出 GroupNorm。如果不行，考虑手写 TpuDialect 的自定义 Op。做 YOLOv8 时遇到过 SiLU 不支持的情况，最后通过 CBS 融合绕过：先把 Conv+BN+SiLU 融成一个算子，就不需要单独支持 SiLU 了。

**处理顺序**：

1. **等价改写**：在前端或 Top 层用已有算子组合替代，例如 SiLU = x · Sigmoid(x)，GELU 用 tanh 近似，GroupNorm 拆成 reshape + reduce + elementwise。
2. **融合绕过**：把不支持的算子融进已支持的融合算子（如上文的 CBS）。
3. **CPU fallback**：降为 `tpu.GenericCpu` 等 CPU 实现，代价是 NPU 与 CPU 之间的数据搬运和同步，要评估对端到端延迟的影响。
4. **自定义算子**：定义新 Op（ODS + Lowering + 后端 kernel 或指令序列），并补充单测和逐层比对。
5. **修改模型**：与算法同学协商替换为硬件友好的结构，作为最后手段。

#### Q10 推理延迟很高，你怎么排查？

> **原文示例**：先用 Profiling 工具抓每个算子的耗时，定位瓶颈在哪，是计算密集型还是访存密集型。如果是访存瓶颈，看能不能通过 LayerGroup 重新编排内存，减少 DDR 访问；如果是计算瓶颈，看能不能进一步做算子融合或者换更激进的量化策略。

**补充排查顺序**：

1. 确认测量口径：是否包含前后处理、是否预热、设备是否独占。
2. 看端到端时间线：区分 NPU 计算、CPU 前后处理、数据搬运和同步等待。
3. 对热点算子用 Roofline 判断是算力瓶颈还是带宽瓶颈。
4. 检查是否有 CPU fallback 算子、多余的 layout 转换或 Cast。
5. 对症优化后，在同一口径下复测。

#### 项目追问

选择一个有挑战的编译器项目，说明约束、瓶颈定位、优化方案，以及在一致测试口径下取得的性能或精度变化。

**回答框架**：

1. **背景与约束**：模型、目标芯片、指标要求（延迟 / 精度 / 内存），以及硬约束（片上 SRAM 大小、支持的算子与精度）。
2. **瓶颈定位**：用什么工具、看到了什么数据（例如某几层占 60% 耗时、DDR 带宽打满），得出什么判断。
3. **方案与取舍**：做了哪几项优化，为什么选这个方案而不是另一个，代价是什么。
4. **结果**：每项优化各自的收益，以及最终结果；写明测试口径（硬件、batch、输入尺寸、是否包含前后处理）。
5. **反思**：还有哪些没做完，如果重做会怎么改。

### 1.2 NVIDIA 框架岗位面试

> 来源：Rooters · 知乎

#### 面试流程

| 轮次 | 内容 |
|---|---|
| HM 沟通 | 根据背景匹配到框架偏前端的岗位。HM 技术氛围浓，聊到技术很投入 |
| Screen | 两道题：一道简单 LeetCode；一道问 Column Parallel 和 Row Parallel Linear Layer 的实现与 pros & cons，写少量伪代码（看过 Megatron / DeepSpeed 源码问题不大） |
| Assignment | 给一个能 trace 神经网络 graph representation（values、ops）的框架，要求从零实现梯度计算，组件包括 weight、bias、激活函数、softmax 等 |
| Onsite 1 | 给 Python notebook，按 skeleton 实现 assignment 中的 graph tracing 功能（比 assignment 简单）；浅聊 PyTorch 和 JAX |
| Onsite 2 | ML 八股：L1 / L2、dropout、overfitting；BERT 是什么、怎么训练、怎么做 doc embedding；双塔做 doc retrieval 的训练、loss、inference；开放追问其他思路（如 contrastive loss） |
| Onsite 3 | 在 Colab 中实现 backprop（assignment 简化版，接口与 PyTorch 类似）；追问实现 gradient accumulation |
| Onsite 4 | Compiler：PyTorch 中的 stride、contiguous tensor；如何根据 tensor shape 在编译期优化（考点是合并连续维度 collapse contiguous dimensions） |
| Onsite 5 | 高级别 IC：问经历（几轮中唯一问经历的）、C++ 语言知识，用 C++ 写一道不难的题 |
| 结果 | 加上 Screen 共六轮技术面（4 轮前端、2 轮后端），约 3 天出 offer。后续与 manager 和大老板交流，团队技术氛围很浓（原稿"几点体验比较好"之后的内容缺失） |

**补充：collapse contiguous dimensions**：若相邻两维 `i`、`i+1` 满足 `stride[i] == stride[i+1] * size[i+1]`，它们在内存中是连续的，可以合并为一维（size 相乘，stride 取内层）。合并后循环层数减少，向量化和地址计算都更简单。例如 contiguous 的 `[N, C, H, W]` 做 elementwise 时可整体视为一维；只交换了 H / W 时，仍可以把 N、C 合并。MLIR 中对应 `tensor.collapse_shape` / `memref.collapse_shape`，以及 Linalg 的维度折叠变换。

#### Onsite 题参考要点

**Onsite 2：ML 基础**

| 问题 | 要点 |
|---|---|
| L1 / L2 正则 | L1 = λΣ\|w\|，梯度为常数 λ·sign(w)，会把小权重直接压到 0，得到稀疏解（可用于特征选择），对应 Laplace 先验；L2 = λΣw²，梯度与 w 成正比，把权重整体缩小但不为 0，对应高斯先验。SGD 下 L2 等价于 weight decay；Adam 下两者不等价，所以有 AdamW（解耦的 weight decay） |
| Dropout | 训练时以概率 p 把激活置 0，保留的激活乘以 1/(1−p)（inverted dropout），推理时关闭，使期望一致。作用是防止神经元共适应，近似对大量子网络做集成。Transformer 中常用于 attention 权重和残差分支；大模型预训练常设为 0 |
| Overfitting | 训练误差继续下降而验证误差回升。应对：更多数据或数据增强、正则（L2、dropout）、early stopping、减小模型容量、label smoothing、用交叉验证选超参 |
| BERT 是什么 | Encoder-only Transformer，双向注意力；输入为 token、segment、position 三种 embedding 之和，句首为 [CLS] |
| BERT 怎么训练 | 预训练两个任务：MLM（随机选 15% 的 token，其中 80% 换成 [MASK]、10% 换成随机词、10% 不变，预测原词）；NSP（判断两句是否相邻，RoBERTa 证明可以去掉）。然后在下游任务上微调 |
| 怎么做 doc embedding | 取 [CLS] 的输出，或对所有 token 输出做 mean pooling。原生 BERT 的句向量直接算相似度效果差（向量空间各向异性），需要用对比学习微调（Sentence-BERT、SimCSE）；超过 512 token 的长文档分段编码后再池化 |
| 双塔做 doc retrieval | Query 塔和 Doc 塔分别编码（可共享权重），用点积或 cosine 算相似度。训练：(query, 正例 doc) 对，负例用 in-batch negatives（同 batch 其他 doc）加 hard negatives（BM25 或旧模型召回的高分非正例），损失为带温度 τ 的 InfoNCE（softmax 交叉熵）。推理：离线编码全部文档并建 ANN 索引（FAISS 的 HNSW / IVF-PQ），在线只编码 query 做 top-k 检索，再用 cross-encoder 精排 |
| 其他思路 | 对比学习损失（InfoNCE、triplet loss）；cross-encoder 精排（精度高但无法预先编码文档）；late interaction（ColBERT，保留 token 级向量做 MaxSim）；稀疏检索（BM25、SPLADE）与稠密检索混合；把 cross-encoder 蒸馏到双塔 |

**Assignment / Onsite 1 / Onsite 3：从零实现 graph tracing 与 backprop**

- **Tracing**：每个 Value 记录数据、梯度、产生它的 op 和输入节点。通过运算符重载（`__add__`、`__mul__`、`matmul` 等）在前向计算的同时建图。
- **反向传播**：从 loss 出发做拓扑排序，按逆拓扑序调用每个 op 的 backward，把上游梯度乘以局部导数后**累加**（`+=`）到输入的 `.grad` 上——同一个值可能被多个 op 使用。
- **常见算子的梯度**：
  - `Y = XW + b`：`dX = dY·Wᵀ`，`dW = Xᵀ·dY`，`db` 为 `dY` 沿 batch 维求和（广播的反向是求和）。
  - ReLU：`dX = dY ⊙ (X > 0)`；Sigmoid：`dX = dY ⊙ s(1 − s)`。
  - Softmax 与交叉熵合并求导：`dz = (softmax(z) − onehot(y)) / B`，数值上也更稳定。单独的 softmax 反向：`dz = s ⊙ (ds − Σ(ds ⊙ s))`。
- **Gradient accumulation**：把大 batch 拆成 k 个 micro-batch，每个 micro-batch 做完前向、反向后**不清零梯度**，梯度自然累加；loss 先除以 k，保证与大 batch 等价；累计 k 次后再 `optimizer.step()` 和 `zero_grad()`。注意 BatchNorm 统计量仍按 micro-batch 计算，与大 batch 不完全等价；DDP 下前 k−1 次放在 `no_sync()` 中，避免每次都 all-reduce。

```python
class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad = data, 0.0
        self._parents, self._backward = parents, lambda: None

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad     # 累加：一个值可能被多处使用
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def backward(self):
        order, seen = [], set()
        def topo(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    topo(p)
                order.append(v)
        topo(self)
        self.grad = 1.0
        for v in reversed(order):                  # 逆拓扑序
            v._backward()
```

**Onsite 4：stride 与 contiguous**

- PyTorch 的 tensor = storage（一维内存）+ size + stride + storage_offset。元素 `[i, j]` 的位置为 `offset + i·stride[0] + j·stride[1]`。
- `transpose`、`permute`、`expand`、切片只改元信息、不拷贝数据，结果可能不连续；`view` 要求 stride 兼容，否则报错；`reshape` 在必要时拷贝；`contiguous()` 按当前逻辑顺序拷贝出一份行主序的新 storage。`expand` 出来的维度 stride 为 0（广播不占内存）。
- 编译期优化：合并连续维度（见上）；消除不必要的 contiguous 拷贝；把转置融合进下游 kernel 的访存索引；根据最内层 stride 和对齐情况选择向量化宽度。

**Onsite 5**：C++ 题原稿未记录题目。

#### Screen 题详解：Column Parallel 与 Row Parallel Linear Layer

这是 **Megatron-LM 的张量并行（Tensor Parallelism, TP）**：把一个 Linear 层的权重矩阵切到多张卡上，每张卡算一部分，再通过集合通信拼出正确结果。Column 和 Row 指的是**沿权重矩阵的哪个维度切**。面试问这个，主要考三点：切法与通信位置、为什么 MLP 要"先 Column 后 Row"、各自的取舍。

##### 1. 基本记号

$$Y = XW,\quad X \in \mathbb{R}^{B\times K},\ W \in \mathbb{R}^{K\times N},\ Y \in \mathbb{R}^{B\times N}$$

共 $p$ 张卡（TP size = $p$）。以下 $W$ 按数学惯例写成 $[K, N]$。PyTorch 的 `nn.Linear.weight` 存储为 $[N, K]$，切分维度正好相反，写代码时要留意。

##### 2. Column Parallel：沿输出维 N 切

$$W = [W_1, W_2, \dots, W_p],\quad W_i \in \mathbb{R}^{K\times N/p}$$

$$Y_i = X W_i \in \mathbb{R}^{B\times N/p},\qquad Y = [Y_1, \dots, Y_p]$$

```
        X (每卡完整一份)
   ┌──────┼──────┐
   ▼      ▼      ▼
 X·W1   X·W2   X·W3      每卡算 N/p 列，前向无通信
   │      │      │
  Y1     Y2     Y3       输出按列切开（可选 all-gather 拼回完整 Y）
```

| | 前向 | 反向 |
|---|---|---|
| 输入 X | 每卡完整复制 | $dX = \sum_i dY_i W_i^T$，每卡只有一个部分和 → **all-reduce** |
| 输出 Y | 按列切分；只有 `gather_output=True` 时才需要 all-gather | — |
| 权重梯度 | — | $dW_i = X^T dY_i$，本地计算，无通信 |
| bias | 也按 N 切，每卡加自己那段 | — |

Megatron 把这个通信模式抽象成算子 **f**：前向是 identity，反向是 all-reduce。

##### 3. Row Parallel：沿输入维 K 切

$$W = \begin{bmatrix} W_1 \\ \vdots \\ W_p \end{bmatrix},\ W_i \in \mathbb{R}^{K/p\times N},\qquad X = [X_1, \dots, X_p],\ X_i \in \mathbb{R}^{B\times K/p}$$

$$Y = \sum_{i=1}^{p} X_i W_i \quad\Rightarrow\quad \text{前向需要 all-reduce}$$

```
  X1     X2     X3       输入本来就是按列切开的（通常直接来自上一层 Column 的输出）
   ▼      ▼      ▼
 X1·W1  X2·W2  X3·W3     每卡得到一个 [B, N] 的部分和
   └──────┼──────┘
       all-reduce        → 每卡得到完整 Y
          + bias         bias 只能在 all-reduce 之后加一次
```

| | 前向 | 反向 |
|---|---|---|
| 输入 | 按列切分 | $dX_i = dY\, W_i^T$，本地计算，无通信 |
| 输出 | **all-reduce** 之后每卡都有完整 Y | $dY$ 每卡都完整，直接用 |
| bias | 不切；all-reduce 之后加。若每卡都先加再 all-reduce，bias 会被加 p 次 | 梯度在各卡相同 |

对应算子 **g**：前向 all-reduce，反向 identity。可以看出 f 和 g 互为共轭。

##### 4. 关键：MLP 为什么是 Column → Row

Transformer MLP：$Z = \text{GeLU}(XA)\,B$

```
X ─f─▶ [Column: A 按列切] ─▶ GeLU（本地）─▶ [Row: B 按行切] ─g─▶ Z
       前向无通信              无通信           前向 all-reduce
       反向 all-reduce                          反向无通信
```

**为什么不能反过来，先 Row 后 Column？** 如果 A 按行切，各卡得到的是部分和 $X_iA_i$，而 GeLU 是非线性的：

$$\text{GeLU}\Big(\sum_i X_i A_i\Big) \neq \sum_i \text{GeLU}(X_i A_i)$$

所以必须先做一次 all-reduce 才能过 GeLU，通信次数翻倍。

先 Column 切的话，每卡拿到的是**完整的若干列**，逐元素的 GeLU 可以直接在本地算。它的输出天然按列切开，正好就是 Row Parallel 需要的输入格式，中间**零通信**。

**整个 MLP：前向 1 次 all-reduce，反向 1 次 all-reduce。**

Attention 层同理：

- QKV 投影用 Column 切，**按 head 切**，每卡负责 $h/p$ 个 head。
- 每个 head 的 attention 计算完全在本地完成，互不依赖。
- 输出投影用 Row 切。

所以一个 Transformer layer 共 **前向 2 次 + 反向 2 次 all-reduce**。

##### 5. 伪代码（PyTorch 风格）

```python
import torch, torch.distributed as dist

# f：前向 identity，反向 all-reduce
class CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):  return x
    @staticmethod
    def backward(ctx, g): dist.all_reduce(g, group=tp_group); return g

# g：前向 all-reduce，反向 identity
class ReduceFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):  dist.all_reduce(x, group=tp_group); return x
    @staticmethod
    def backward(ctx, g): return g

class ColumnParallelLinear(nn.Module):
    def __init__(self, K, N, p, gather_output=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(N // p, K))   # nn.Linear 布局 [out, in]，切 out
        self.bias   = nn.Parameter(torch.empty(N // p))
        self.gather_output = gather_output
    def forward(self, x):                      # x: [B, K]，每卡完整
        x = CopyToTP.apply(x)
        y = F.linear(x, self.weight, self.bias)   # [B, N/p]
        if self.gather_output:
            y = all_gather_last_dim(y)         # 拼回 [B, N]，同样要实现对应的反向
        return y

class RowParallelLinear(nn.Module):
    def __init__(self, K, N, p):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(N, K // p))   # 切 in
        self.bias   = nn.Parameter(torch.empty(N))           # 不切
    def forward(self, x):                      # x: [B, K/p]，已切分
        y = F.linear(x, self.weight)           # 部分和 [B, N]，此处不能加 bias
        y = ReduceFromTP.apply(y)
        return y + self.bias                   # all-reduce 之后只加一次

class ParallelMLP(nn.Module):
    def __init__(self, H, p):
        super().__init__()
        self.fc1 = ColumnParallelLinear(H, 4 * H, p, gather_output=False)
        self.fc2 = RowParallelLinear(4 * H, H, p)
    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))   # 中间无通信
```

**面试中容易写错的点**：

1. Row Parallel 的 bias 要在 all-reduce **之后**加。
2. Column 的 `gather_output` 在 MLP 里应该设为 False。
3. 权重初始化要保证切分后与单卡等价：用相同的种子生成完整权重再切，或者为每个 rank 设置独立但确定的 RNG。
4. dropout 的随机数：TP 区域内各卡需要不同的种子，区域外需要相同的种子（Megatron 用 `get_cuda_rng_tracker` 管理）。

##### 6. Pros & Cons

###### 6.1 Column vs Row

| | Column Parallel | Row Parallel |
|---|---|---|
| 切分维度 | 输出维 N | 输入维 K |
| 输入要求 | 完整复制（占显存） | 已切分 |
| 输出 | 切分；后面接逐元素算子很方便 | 完整（all-reduce 之后） |
| 前向通信 | 无（不 gather 时） | **all-reduce**，在关键路径上 |
| 反向通信 | dX 需要 all-reduce | 无 |
| bias | 切开，每卡各加各的 | all-reduce 后只加一次 |
| 适合的位置 | 层的入口：QKV 投影、MLP 的 up/gate | 层的出口：O 投影、MLP 的 down |

###### 6.2 张量并行整体

| Pros | Cons |
|---|---|
| 单卡的权重、梯度和优化器状态降为 1/p，可以装下更大的层 | 每层都有同步 all-reduce，通信频繁且位于关键路径 |
| 单卡计算量降为 1/p，**单请求延迟降低**，所以推理 decode 很常用 | 对带宽要求高，一般只在节点内 NVLink 上用，TP ≤ 8 |
| 数学上与单卡严格等价，不改变收敛性 | GEMM 被切小后（N/p 或 K/p）硬件利用率下降，p 越大越明显 |
| 与 DP、PP 正交，可以组合成 3D 并行 | LayerNorm、dropout 和残差的激活在每卡上都完整保留，激活显存没有减少，需要配合 Sequence Parallel |

###### 6.3 通信量

每次 all-reduce 的数据量为 $B \cdot S \cdot H$ 个元素。ring all-reduce 下每卡的发送量约为：

$$2\cdot\frac{p-1}{p}\cdot BSH\cdot \text{bytes}$$

每层前向加反向共 4 次。这个量与 p 基本无关，但计算量随 p 线性下降，所以 **p 越大，通信占比越高**。这就是 TP 很难扩展到节点外的原因。

##### 7. 进阶点（加分项）

| 主题 | 要点 |
|---|---|
| **Sequence Parallel**（Megatron-SP） | 把 all-reduce 拆成 reduce-scatter 加 all-gather。在 LayerNorm、dropout 这类逐 token 的区域，激活沿序列维切分，激活显存再降为 1/p，通信总量不变 |
| **Vocab Parallel** | Embedding 按词表切，每卡查自己负责的那段，不在范围内的 token 置零，再 all-reduce；LM head 用 Column 切，再配合并行 cross-entropy，避免 gather 完整的 logits |
| **合并 GEMM** | vLLM 的 `QKVParallelLinear` 和 `MergedColumnParallelLinear` 把 Q/K/V 或 gate/up 合并为一个 Column GEMM，减少 kernel 启动次数 |
| **GQA 下的切分** | KV head 数可能小于 p，此时 KV head 需要复制而不是切分 |
| **通信与计算重叠** | Row 的前向 all-reduce 很难重叠；可以把 GEMM 切成小块与通信流水（如 Megatron 的 TP comm overlap、userbuffers），或者用 Async TP |
| **MoE** | 专家通常用 Expert Parallel（all-to-all）而不是 TP；专家内部再做 TP 时同样遵循 Column → Row |
| **量化** | 按输出通道（per-channel）的 scale 随 Column 切分天然对齐；Row 切分时，group-wise 量化的 group 边界需要与 K/p 的分片边界对齐，否则同一个 group 会跨卡 |

最后一行与量化推理直接相关，面试时可以主动提，能体现实际经验。

##### 8. 面试口述版（约 1 分钟）

> Column 和 Row Parallel 是 Megatron 张量并行的两种基本切法。对 $Y=XW$：Column 沿输出维切 W，输入在每卡完整复制，每卡算出输出的一部分列，前向不需要通信，反向 dX 需要 all-reduce；Row 沿输入维切 W，输入也按列切，每卡算出一个部分和，前向需要 all-reduce，反向不需要通信，bias 要在 all-reduce 之后只加一次。
>
> 两者配对使用：MLP 的第一层用 Column，因为 GeLU 是逐元素的，可以直接在列切分的输出上本地计算，而它的输出正好就是第二层 Row 需要的输入格式，所以整个 MLP 前向和反向各只有一次 all-reduce。Attention 层是 QKV 按 head 做 Column，输出投影做 Row。如果先做 Row，部分和要先 all-reduce 才能过非线性，通信就会翻倍。
>
> 优点是权重和计算都降为 1/p，单请求延迟低，数学上与单卡等价；缺点是每层都有位于关键路径上的同步通信，对带宽依赖大，通常限制在节点内；GEMM 被切小后利用率下降；激活显存没有减少，需要配合 Sequence Parallel。

##### 9. 常见追问

| 追问 | 答法 |
|---|---|
| TP 和 PP、DP 分别用在什么场景？ | TP 放在节点内的高带宽链路上，切层内计算；PP 跨节点，切层间，通信只有点对点的激活，但有气泡；DP 在最外层复制模型，只同步梯度 |
| 推理时为什么常用 TP 而不用 PP？ | decode 的延迟由单个请求决定，TP 能真正缩短每个 token 的计算时间；PP 只提升吞吐，不降低单请求延迟 |
| TP=8 时 GQA 只有 4 个 KV head 怎么办？ | KV head 在每 2 张卡之间复制，KV cache 也随之复制，显存收益会打折扣 |
| Row 的 all-reduce 能不能换成 reduce-scatter？ | 可以，这就是 Sequence Parallel 的做法：下一个区域按序列切分，到下一个 Column 之前再 all-gather |
| 怎么验证实现是正确的？ | 用相同的种子在单卡和 TP 上跑同一输入，对比输出和梯度，误差应在数值精度范围内 |

##### 10. 延伸：从手工切分到编译器自动切分

如果面的是"把 LLM 计算图划分并放置到多芯片空间阵列"一类的编译器岗位（原稿提到的 Symatics JD 即属此类），可以把 Megatron 的手工 Column / Row 切分与编译器自动切分（GSPMD 的 sharding 传播、Alpa 的 ILP 搜索）联系起来讲：后者本质上就是在编译期自动做这类切分决策，再把 all-reduce 静态调度到确定性的互连上。

### 1.3 字节跳动编译器岗位

#### 一面（约 50 分钟）

- **项目**：架构和多缓冲的 load 耗时估算问得很细，会追问具体参数怎么算。
- **八股（集中在 MLIR 体系）**：Pass 怎么分类；PassManager 的注册和调用链路；Interface 的设计思路；SCF 里有哪些具体 Op。考察的是对 MLIR 基础设施的理解深度，背概念过不了。
- **手撕**：最大子数组和，要求一次写出 O(n) 解法。

#### 二面（约 60 分钟）

偏工程落地和系统思维：

1. 大 shape 怎么切分到不同核上执行（并行策略与 tiling 设计）
2. ping-pong 双缓冲项目深挖，从 IR 变换到硬件流水线全链路
3. Pattern 注册的两种方式（MLIR 的 rewrite 机制）
4. 对 LLM 和大模型的了解程度
5. 对 Torch Inductor 的理解——区分度最大的一题，看能否从编译器视角看 PyTorch

- **手撕**：链表重排成首尾交替（LeetCode 143），需要现场想清楚指针操作。

#### 参考要点

| 问题 | 要点 |
|---|---|
| Pass 分类、PassManager 注册与调用链路 | 见 1.1 Q2 |
| Interface 的设计思路 | 把"能力"与具体 Op 解耦：Op 在 ODS 中声明实现某个 Interface（如 `InferTypeOpInterface`、`TilingInterface`、`LoopLikeOpInterface`），Pass 只面向接口编程，新增 Op 无需改 Pass。分为 Op / Type / Attribute / Dialect Interface，底层是类型擦除的 concept-model 实现，不需要在 Op 上引入虚函数 |
| SCF 中的 Op | `scf.for`（可带 `iter_args`）、`scf.while` + `scf.condition`、`scf.if`、`scf.yield`、`scf.parallel` + `scf.reduce`、`scf.forall`（配合 `scf.forall.in_parallel`）、`scf.execute_region`、`scf.index_switch` |
| Pattern 注册的两种方式 | ① C++：继承 `OpRewritePattern<OpTy>` 实现 `matchAndRewrite`，再 `patterns.add<MyPattern>(ctx)`；② 声明式：TableGen DRR（`def : Pat<(SrcOp ...), (DstOp ...)>`）或 PDLL，生成后通过 `populateWithGenerated` 加入。Op 还可通过 `getCanonicalizationPatterns` 把模式挂到 canonicalize 上 |
| 大 shape 切分到多核 | 优先按输出的独立维度（batch、M、N、H）切给各核，避免跨核归约；必须切归约维 K 时，各核算部分和后再归约（split-K）。块大小由片上 SRAM 容量、对齐要求和负载均衡（尾块）共同决定 |
| ping-pong 双缓冲 | 片上两块 buffer 交替使用：DMA 向 A 搬第 i+1 块时，计算单元在算 B 中的第 i 块，用同步信号（flag / barrier）保证读写不冲突。理想情况下总时间约为 max(搬运, 计算) × 块数，而不是两者之和 |
| Torch Inductor | `torch.compile` 中 TorchDynamo 捕获 FX Graph → AOTAutograd 生成前反向联合图，并分解为 ATen / Prims 算子 → Inductor 在 loop-level IR 上做调度与融合（把 pointwise / reduction 融成一个 kernel）→ GPU 生成 Triton kernel，CPU 生成 C++ / OpenMP 代码；GEMM 等调用 cuBLAS 或自动调优模板 |
| 最大子数组和 | Kadane：`cur = max(x, cur + x); best = max(best, cur)`，O(n) 时间、O(1) 空间；`best` 初始化为首元素，以处理全负数 |
| 链表重排 | 快慢指针找中点 → 反转后半段 → 两段交替合并；O(n) 时间、O(1) 空间 |
| 多缓冲 load 耗时估算（一面项目追问） | 单块搬运时间 ≈ 启动延迟 + 块字节数 / 有效带宽；单块计算时间 ≈ 块 FLOPs /（峰值算力 × 利用率）。双缓冲稳态下每块耗时 ≈ max(搬运, 计算)，总时间 ≈ 首块搬运 + n × max(搬运, 计算) + 末块计算。要讲清带宽用的是理论值还是实测值、DMA 启动开销多大、片上 buffer 能放几级、搬运与计算是否争用同一存储端口，以及据此选定的块大小 |
| 对 LLM 和大模型的了解 | 从编译器视角讲：Decoder-only Transformer 的算子构成（GEMM、Attention、Norm、RoPE、激活）；Prefill 偏计算、Decode 偏带宽；KV Cache；量化（W4A16、FP8）；序列长度变化带来的动态 shape 对编译器的挑战；MoE、长上下文带来的新算子（grouped GEMM、稀疏 / 线性注意力） |

### 1.4 PTQ 与 QAT 的编译器问题

1. **Q/DQ 在哪一步融合？** 在量化图就位之后、硬件 legalize 和算子分解之前，与算子融合 Pass 协同完成。太早则 scale 还没就位；太晚则算子已被拆成硬件原语，Q/DQ 的语义边界会丢失。典型情形是：量化张量经 DQ 进入浮点算子、算子输出经 Q 重新量化时，把 `DQ → Op → Q` 匹配并下沉为后端量化算子。
2. **融合不是无条件的**，需要同时满足：
   - Op 必须有后端 INT8 实现；
   - Q/DQ 的 scale 和 zero-point 必须与 Op 的量化语义匹配；
   - Q/DQ 不能被其他消费者共享，否则会切断另一条路径的输入。
3. **PTQ 和 QAT 在编译器侧差在哪？** 部署图表达一致时，后端可以复用同一套 Q/DQ 模式匹配。PTQ：校准 → 插 Q/DQ → 改写 → 融合；QAT：训练时 fake quantize → 导出 Q/DQ 图 → 部署时同样融合。区别在于 QAT 的训练图通常不做激进融合，以保证梯度正确，到导出和部署阶段才像 PTQ 一样收口。

**面试官常追问**（没准备过的人第二问容易乱）：

- **后端没有 INT8 实现还能融吗？** 不能融成量化算子，只能保留 `DQ → FP Op → Q`，以浮点执行该算子（相当于局部回退），或者用已有的 INT8 算子做等价改写。
- **fake quantize 和部署 Q/DQ 是同一套处理吗？** 数学形式相同（`round(x / s) + z`，clamp 后再反量化），但用途不同：fake quantize 是训练图中的模拟节点，需要 STE 支持反向传播，scale 还可能是可学习参数；部署时的 Q/DQ 是导出后的静态节点，scale 已固化，供后端模式匹配后消除或下沉。

### 1.5 RK3588 与 MCU 部署面试

**开场**

1. 自我介绍

**项目一：RK3588 部署**

2. 第一个项目的具体输入输出、完成的业务场景
3. 网络维度、参数规模、设计逻辑
4. 网络的部署流程，torch 导出静态图时遇到的问题和解决思路
5. torch 和 ONNX 的一致性验证怎么做，遇到过什么问题（追问：怎么改的，改 ONNX 还是改 torch）
6. 项目中的 PTQ 量化怎么做，精度下降怎么衡量，可接受的阈值怎么确定
7. 量化后精度下降较严重时，可以用什么方法补偿，PTQ 能调哪些参数
8. 激活和权重一般选什么粒度量化（追问：per-channel 和 per-tensor 背后的原理）
9. 校准算法一般选哪种
10. 用过 QAT 吗（原作者答没有，讲了对技术的理解，以及因工作量未选用；追问 QAT 相比 PTQ 的工作增量）
11. 用 RKNN Toolkit 部署到板子上跑起来，写了哪些代码
12. CPU 预处理、NPU 推理和后处理各做什么，有没有做过具体优化
13. CPU 与 NPU 协同处理时，CPU 是等待还是去处理下一帧（追问：要同时处理下一帧需要考虑哪些因素，怎么做）
14. RK3588 上有几个 NPU 核，有没有都用上，有没有并行跑其他网络
15. 排查量化参数、算子布局和驱动 runtime 时，最花时间的问题是什么，怎么解决（追问：怎么排查、怎么定位到原因）
16. 项目有没有具体指标要求，最关键的指标是什么，对推理时延、内存占用有没有硬性要求

**项目二：MCU 部署**

17. 应用场景与整体介绍
18. 机器学习方法相比传统算法有多少提升
19. 为什么选用算力这么弱的 MCU 平台
20. 模型结构与算力要求
21. 训练好的模型在 MCU 上做了哪些推理耗时优化
22. 端到端延迟是多少，最关键的延迟点在哪里
23. 模型权重放在哪里，怎么做的
24. 循环展开前后的推理加速比大概是多少，循环展开为什么能加速

**其他项目与工程能力**

25. Qwen3 部署量化项目在哪些平台上做，量化是否自己做，量化前后性能对比，用了哪些工具（原作者坦言没有深入，面试官未继续追问）
26. 实习中做 Linux 开发有没有遇到崩溃、线程挂死，怎么定位和解决
27. 实时性、调度不及时的问题怎么排查
28. 有没有多线程开发经验
29. 嵌入式开发中，哪些编译选项与推理优化相关，一般怎么配置
30. 项目有没有和学术界、工业界的方案做过横向对比
31. 反问

#### 参考要点

| 题号 | 要点 |
|---|---|
| 1 | 结构见 3.1 Q1 |
| 2–3 | 项目介绍框架：业务场景与输入输出（如摄像头图像 → 检测框和类别）；为什么部署在端侧（延迟、隐私、成本）；网络选型（backbone / neck / head）、参数量与 FLOPs、输入分辨率，以及这些设计如何受端侧算力和内存约束驱动 |
| 4 | 常见问题：动态 shape（固定输入尺寸，或导出时声明 dynamic axes）；依赖数据的 Python 控制流（改写成张量运算或 `torch.where`）；算子不支持或 opset 过低（换等价实现、升级 opset、自定义算子）；后处理（解码、NMS）难以导出（移到 CPU 侧实现）；`.item()`、in-place 操作打断追踪。导出后用 onnx-simplifier 做常量折叠和图化简 |
| 5 | 固定输入（随机张量 + 真实图片），分别跑 torch 和 onnxruntime，比较最大绝对误差、相对误差、cosine 相似度；不一致时把中间节点加为输出逐层对比，二分定位第一个出现偏差的算子。常见原因：resize 的对齐方式（`align_corners`、取整模式）、忘记切 eval 模式（BN、dropout）、数据类型差异。原则上改 torch 侧，让它导出等价实现（从源头修复、可复现）；只有导出器本身有缺陷时才直接改 ONNX 图 |
| 6 | 在同一验证集上对比 FP32 与量化模型的任务指标（mAP、准确率），再用逐层 cosine 相似度（RKNN 的 `accuracy_analysis`）定位问题层。阈值来自业务：例如 mAP 下降不超过 1 个点、关键类别召回率不下降，或由下游的漏检率要求反推 |
| 7 | 补偿方法：换校准算法（KL、MMSE）；扩充并改进校准集；权重改为 per-channel；敏感层用混合精度（FP16 或 INT16）；用 SmoothQuant 或跨层均衡（cross-layer equalization）处理离群值；仍不达标再上 QAT（排查顺序详见 1.1 Q4）。PTQ 可调参数：校准算法、校准样本数量与分布、量化粒度、对称 / 非对称、跳过量化的层、mean / std 预处理是否放进模型 |
| 8 | 不同输出通道的权重分布差异大，per-tensor 只用一个 scale，会让幅值小的通道只用到很少的量化档位；per-channel 每个输出通道一个 scale，误差明显更小，而且 scale 可以在 GEMM / Conv 的输出端按通道统一乘回，几乎没有额外开销。激活若按通道量化，scale 落在归约维 K 上，无法在累加后提出，所以激活通常用 per-tensor 或 per-token |
| 9 | MinMax（简单，受离群值影响大）、KL 散度 / Entropy（在截断误差与舍入误差之间折中）、Percentile（如按 99.99% 截断）、MSE 搜索。RKNN Toolkit 的 `quantized_algorithm` 提供 normal、mmse、kl_divergence 等选项 |
| 10 | QAT 的工作增量：需要训练代码与带标签的数据；插入 fake quant 节点并处理 BN 折叠；微调训练（算力与调参时间）；导出时保证 Q/DQ 与部署端的量化方式一致；重新做精度验证。适用于 PTQ 怎么调都达不到要求的场景 |
| 11 | PC 端用 RKNN Toolkit2：`rknn.config(mean_values, std_values, target_platform='rk3588', quantized_algorithm=...)` → `load_onnx` → `build(do_quantization=True, dataset=...)` → `export_rknn`，可在 PC 上模拟推理并做 `accuracy_analysis`。板端用 RKNN Runtime C API：`rknn_init` → `rknn_query` 查询输入输出属性 → `rknn_inputs_set` → `rknn_run` → `rknn_outputs_get` → 后处理 → `rknn_destroy`；可用零拷贝接口（`rknn_create_mem`、`rknn_set_io_mem`）省掉拷贝 |
| 12 | 预处理：解码、resize / letterbox、颜色空间转换、归一化，可交给 RGA 硬件加速，或把归一化放进模型、直接喂 uint8。NPU 推理：注意输入输出布局（NHWC / NCHW）。后处理：解码 box、阈值过滤、NMS；可以先按置信度过滤再做 NMS，或在量化域直接比较阈值，避免对全部输出反量化，并用多线程并行 |
| 13 | 做成生产者-消费者流水：预处理第 i+1 帧、NPU 推理第 i 帧、后处理第 i−1 帧同时进行。需要考虑缓冲区数量与所有权（不能覆盖还没用完的数据）、帧序与丢帧策略、线程同步开销、CPU 核绑定，以及零拷贝（RGA、DMA buffer） |
| 14 | RK3588 有 3 个 NPU 核，合计约 6 TOPS（INT8）。可以通过 core mask 指定单核运行、多核协同跑一个模型，或三个核各跑一个模型实例 / 不同网络以提高吞吐 |
| 15 | 回答框架：现象（精度骤降 / 输出全错 / 偶发崩溃）→ 排查路径（PC 模拟器与板端结果对比、逐层精度分析、检查输入布局和 mean/std 是否重复处理、检查驱动与 Toolkit 版本是否匹配）→ 定位到的原因 → 修复与验证。典型例子：归一化在模型内外各做了一次；输出布局（如 NC1HWC2）与后处理预期不符；某层激活分布极端导致量化溢出 |
| 16 | 常见指标：端到端延迟（30 FPS 即每帧 33 ms 以内）、吞吐（路数）、精度（mAP）、内存、功耗与温度。回答时给出具体数字和测试口径，并指出最关键的那个约束 |
| 17–18 | 讲清问题本身、为什么传统算法不够（固定阈值规则在复杂工况下误报高、难以泛化），并给出可量化的对比（准确率、误报率提升多少） |
| 19 | 成本、功耗（电池供电）、体积、实时性，以及产品已有的硬件平台；任务本身算力需求小（如传感器时序信号分类、关键词唤醒），不需要 NPU |
| 20 | 小模型：1D-CNN、小 MLP、深度可分离卷积；参数量几 K 到几百 K。按 MACs 估算算力，并确认权重放得进 Flash、激活放得进 RAM |
| 21 | INT8 量化（CMSIS-NN / TFLite Micro）；算子融合；使用 SIMD / DSP 指令；循环展开；定点代替浮点；激活函数查表；规划张量 arena 复用内存；常量放 Flash，热数据放 SRAM / TCM |
| 22 | 端到端 = 采集 + 预处理（滤波、FFT、特征提取）+ 推理 + 后处理。用 GPIO 翻转配合示波器，或 DWT 周期计数器（CYCCNT）测各段耗时；常见瓶颈在特征提取或某个大卷积层 |
| 23 | 权重作为 const 数组编进固件，放在 Flash 中直接读取（XIP），不占 RAM；激活放 SRAM 并复用同一块 arena；频繁访问的小表可拷到 TCM / SRAM 提速 |
| 24 | 减少循环控制指令（比较、跳转、计数器更新）和分支开销；暴露更多指令级并行，便于编译器调度、隐藏访存延迟、配合 SIMD。代价是代码体积变大，可能挤占 MCU 的 I-Cache 和 Flash |
| 25 | 没有深入的项目如实说明做到了哪一步（例如用 llama.cpp / vLLM 跑了 AWQ / GPTQ 量化模型，测了速度和显存），讲清对比口径，不要编造细节 |
| 26 | 崩溃：开启 core dump，用 gdb 查看栈回溯（`bt`），配合 `addr2line`；用 AddressSanitizer 查越界和 use-after-free。线程挂死：`gdb attach` 或 `pstack` 查看所有线程的栈，判断是否死锁（互相等待锁）或在等一个不会到来的条件变量；`strace` 查看卡在哪个系统调用 |
| 27 | 用 cyclictest 测调度延迟；看 CPU 负载与中断分布（`top`、`/proc/interrupts`）；关键线程设实时调度策略（SCHED_FIFO）和优先级；隔离 CPU 并绑核（`isolcpus`、`taskset`）；关键路径上避免内存分配、日志和锁竞争；必要时使用 PREEMPT_RT 内核 |
| 28 | 讲线程池、生产者-消费者、锁与条件变量、原子操作的实际使用，以及遇到过的并发问题（死锁、竞态）和解决方法 |
| 29 | `-O2` / `-O3` / `-Ofast`；`-mcpu=` / `-march=` 指定目标核；`-mfpu=` 与 `-mfloat-abi=hard` 启用硬件浮点；启用 SIMD / DSP 扩展（如 Arm Helium，配合 CMSIS-NN）；`-flto`；`-ffunction-sections -fdata-sections` 配合 `--gc-sections` 减小体积 |
| 30 | 与公开 benchmark、论文方法或厂商 demo 对比精度与速度，并说明差异的来源 |
| 31 | 可以问团队业务与目标平台、当前技术难点、对岗位的期望 |

### 1.6 MLIR Tensor DSL 项目与通用问题

#### 候选人背景（原稿）

- 背景：双非本（机械）+ 985 硕（计算机），2027 届，无实习、无论文。主要项目是一个基于 MLIR 的 Tensor DSL：Python AST → 三层 dialect（语义 / 布局 / 硬件）→ LLVM IR / PTX / CUBIN，在 RTX 5090（sm_120）上跑通 GEMM，并完成数值对齐。下面是候选人对自己技术面的如实描述：
- 编译：能读改 MLIR / LLVM 的 C++，写过 dialect、Op、verifier 和 conversion pass；传统编译优化（SSA、数据流分析、常见 pass）比较熟悉。算子融合只读过 TVM fuse_kernels 的源码，图优化与融合没有实践；量化只有理论了解，没做过。
- C++：了解模板、STL、对象与内存模型；API 细节需要查文档。
- GPU：CUDA kernel（FlashAttention、FlashMLA 之类）能写；了解 SM、warp、shared memory、bank conflict、occupancy。
- 性能：用 roofline 判断瓶颈在算力还是带宽，用 nsys 看 timeline，对照实验自己做。
- 生态：看过 CuTe 的 CopyAtom、TileAtom 和 Layout 相关源码，并用 CuTe 写过 kernel；用过 Triton / TileLang，了解编译流程和一些重要的优化 pass。

#### 面试题

1. 详细讲一下 matmul 怎么分块
2. 不能整除的矩阵怎么处理
3. bank conflict 怎么处理
4. 怎么做量化
5. 怎么做混合精度量化
6. 了解 FlashAttention 吗
7. 手撕 FlashAttention
8. 内联和宏定义的区别
9. 左值引用和右值引用
10. 智能指针
11. 可变参数模板
12. 怎么看编译产物

#### 参考答案

这 12 个问题覆盖 GPU 算子（GEMM / FlashAttention）、模型量化、现代 C++ 特性和底层编译工具链，是 AI 推理与系统岗的高频题组。其中 GEMM 分块（Q1–Q2）、量化基础（Q4）、FlashAttention 入门与手写（Q6–Q7）是全书的主讲位置。

##### 一、GPU 算子与硬件微架构（1–3）

###### 1. 详细讲一下怎么对 Matmul 进行分块（Tiling）

矩阵乘 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$ 的计算量是 $2MNK$，数据量仅 $MK + KN + MN$，核心目标是通过**多级分块**提高数据复用率，让算力吃满而不是卡在 HBM 带宽上：

1. **Block Tiling（CTA / Thread Block 级）**：将输出矩阵 $C$ 划分为 $B_M \times B_N$ 的大块，每个 Block 负责计算一块 $C_{\text{tile}}$。沿 $K$ 维以步长 $B_K$ 迭代，每次把 $A[B_M, B_K]$ 和 $B[B_K, B_N]$ 从 Global Memory 搬入 **Shared Memory（SMEM）**，实现 Block 内线程的数据复用。
2. **Warp Tiling（线程束级）**：将 SMEM 中的 $B_M \times B_N$ 再切分为 $W_M \times W_N$ 分配给各个 Warp，减少 Warp 间同步，并为对齐 Tensor Core 指令（如 `mma` / `wgmma` / `umma`）形状做准备。
3. **Thread / Register Tiling（线程/寄存器级）**：每个线程在寄存器中维护 $T_M \times T_N$ 的累加器小块，沿 $B_K$ 方向做外积累加（Outer Product）。单次从 SMEM 读入 $T_M + T_N$ 个元素即可完成 $T_M \times T_N$ 次乘加，大幅压低 SMEM 带宽压力。
4. **软件流水线（Software Pipelining / Double Buffering）**：在 SMEM 中开辟多级 Buffer，利用 `cp.async` 或 TMA 在计算当前 $K$ 块的同时异步预取下一块，掩盖 Global Memory 访问延迟。

可运行的分块 GEMM 代码（shared memory 加寄存器分块）和 RTX 5090 实测见 9.6。

###### 2. 不能整除的矩阵怎么处理？

工程上主要有四种处理方式，核心是在**正确性**与**向量化/Tensor Core 对齐性能**之间做平衡：

1. **线程级边界判断（Predication / Guard）**：访存和写回前判断 `row < M && col < N`（以及 $K$ 维尾巴 `k + idx < K`），越界写 0 到 SMEM，避免非法访存。缺点是引入分支和破坏向量化加载（如 `float4`）。
2. **硬件异步拷贝自动零填充（TMA OOB Fill / `cp.async` Zfill）**：Hopper/Blackwell 的 TMA 或 Ampere 的 `cp.async` 支持硬件级越界检测与自动补零（Zero-Fill），既保证边界安全，又不需要在主循环里写大量分支。
3. **Host / Kernel 侧 Padding（填充对齐）**：将 $M, N, K$ 向上补齐到分块大小（如 64 或 128）的倍数并填 0，使主体计算完全走无分支、全向量化的高速路径；缺点是额外占用显存并产生少量无效计算。
4. **主干 + 尾部拆分（Main-loop + Epilogue/Tail Tile）**：完全整除的内部 Tile 走无判断 Fast Path，仅对边缘残余 Tile 走带边界检查的慢速分支，或对 $K$ 维残余在最后单独处理。

###### 3. Bank Conflict 怎么处理？

Shared Memory 分为 32 个 Bank，每个 4 字节；同一 Warp 在同一拍访问**同一 Bank 的不同地址**时访存被串行化（访问同一地址是广播，不算冲突）。Bank 的组织、冲突判定和统计代码详见 2.4 二面，向量访存的分析口径见 2.6 详解四。三种解决方法：

1. **Padding**：二维数组每行多加几个元素（如 `__shared__ float tile[32][33]`），错开同列不同行的 Bank。简单，但浪费少量容量，且行首不再 16 字节对齐，不便向量化。
2. **Swizzle**：按行号对列索引做异或（如 `col ^ (row & mask)`），不浪费容量就能把冲突打散，同时保持 `ldmatrix` / 向量化读写的连续性。CUTLASS、FlashAttention 都用这种方法；完整的转置示例见 2.5 手撕。
3. **调整访存粒度与线程映射**：用 128-bit 向量访存（`float4` / `ldmatrix`），或在写入 SMEM 时就按后续读取的方向排布（例如 B 矩阵转置后存放），让读取沿连续地址推进。

---

##### 二、量化与注意力算子（4–7）

###### 4. 怎么做量化？

量化是将高精度浮点（FP32/BF16/FP16）映射到低比特表示（INT8/FP8/INT4/NVFP4），核心步骤如下：

1. **确定映射公式**：
   - **对称量化**：$x_q = \text{clamp}(\text{round}(x / s), -Q_{\max}, Q_{\max})$，反量化 $\hat{x} = s \cdot x_q$，适合权重。
   - **非对称量化**：引入零点 $z$，$x_q = \text{clamp}(\text{round}(x / s) + z, Q_{\min}, Q_{\max})$，适合激活（如 ReLU 后非负分布）。
2. **选择量化粒度**：权重通常按**逐通道（Per-Channel）**或**分组（Group-wise，如 group = 64 / 128）**量化；激活常按**逐张量（Per-Tensor）**或**逐 Token（Per-Token）**动态量化。为什么权重按通道、激活按 token，见 1.5 第 8 题。
3. **校准（PTQ）或微调（QAT）**：
   - **PTQ（训练后量化）**：用少量代表性校准集前向跑一遍，用 MinMax、Percentile 或 KL 散度（Entropy）确定 scale；离群值严重时用 SmoothQuant（把激活的量化难度迁移到权重）或 AWQ / GPTQ（按激活幅值或二阶信息保护关键权重通道），原理见 4.4 Q8。
   - **QAT（量化感知训练）**：训练或微调时插入伪量化节点（FakeQuant + STE 直通估计器），让权重适应量化噪声。

**对称量化公式逐步拆解**（以 INT8、$Q_{\max} = 127$ 为例）：

1. **缩放 $x / s$**：$s$ 是"整数 1 对应多少真实值"。若这组数据最大绝对值为 1.0，则 $s = 1.0 / 127 \approx 0.00787$；$x = 0.372$ 时 $x / s \approx 47.24$。
2. **取整**：round(47.24) = 47，这一步引入舍入误差。
3. **截断**：超出 [−127, 127] 的离群值被卡在边界（INT4 时 $Q_{\max} = 7$），防止溢出翻转符号。
4. **反量化**：$\hat{x} = s \cdot x_q = 0.00787 \times 47 \approx 0.370$，与原值相差的就是量化误差。

###### 5. 怎么做混合精度量化？

核心是**在算力 / 带宽收益与敏感层精度之间折中**。敏感度扫描和回退流程详见 1.1 Q4，这里补充两点：

1. **哪些层通常保留高精度**：首尾层、检测头、Attention Softmax 相关投影、MoE Router 等数值范围剧烈或直接决定输出分布的层保留 FP16 / BF16；计算量大且鲁棒的主干 Linear / Conv 用 W8A8 或 W4A16。
2. **通道级混合精度（LLM.int8()）**：激活中超过阈值的少数离群通道单独拆出来走 FP16 矩阵乘，其余 99% 以上的通道走 INT8，最后两部分结果相加。

###### 6. 了解 FlashAttention 吗？

了解。传统标准 Attention 需要先算 $S = QK^T \in \mathbb{R}^{N \times N}$，写回 HBM，再读出算 $P = \text{Softmax}(S)$ 写回 HBM，最后算 $O = PV$。这带来了 **$O(N^2)$ 的显存占用**与大量 **HBM 读写开销（Memory-bound）**。

FlashAttention 的核心创新有两点：

1. **分块计算（Tiling）**：将 $Q, K, V$ 切分成小块载入片上高速 SRAM，在片上直接完成局部的 $QK^T$、局部 Softmax 与乘 $V$ 累加，**全程不在 HBM 中物化完整的 $N \times N$ 注意力矩阵**，显存复杂度降为 $O(N)$。
2. **在线 Softmax（Online Softmax）**：常规 Softmax 需要先遍历整行求全局最大值 $m$ 和指数和 $l$。Online Softmax 维护滚动最大值 $m^{(j)}$ 和滚动归一化分母 $l^{(j)}$，每读入一块新的 $K_j, V_j$，就用 $e^{m_{\text{old}} - m_{\text{new}}}$ 对历史累计结果做重缩放（Rescale），遍历完所有 $K, V$ 块后一次性除以最终的 $l$ 即可得到精确结果（FlashAttention-2 进一步把除法推迟到循环结束，并优化了 Warp 分工减少 SMEM 同步）。

延伸阅读：公式推导、反向重计算和 HBM 访存复杂度见 4.4 Q1；FA1–FA4 的演进见 2.4 四；FA3 为什么能让 GEMM 与 Softmax 重叠见 2.5 四；多个分块结果的 LSE 合并见 2.2 详解 3。

###### 7. 手撕 FlashAttention（核心 Online Softmax 伪代码/C++ 骨架）

面试手写通常考察对双层循环顺序（外层 $Q$ 块、内层 $K/V$ 块）以及 **Online Softmax 重缩放公式**的准确掌握：

```cpp
// 单个 Query 行（或 Q_tile 中的一行）的 Online Softmax + PV 累加逻辑
// Q_i: [d], K_blocks / V_blocks: 分块大小为 Bc，每块 [Bc, d]
void flash_attention_row(
    const float* Q_i, const float* K, const float* V, float* O_i,
    int N, int d, int Bc, float scale) {

    float m_prev = -INFINITY; // 历史最大值
    float l_prev = 0.0f;      // 历史指数和
    // O_acc 初始化为 0（存放在寄存器中，长度 d）
    float O_acc[128] = {0.0f};  // 示意：假设 d <= 128；下面的 S_ij / P_ij 假设 Bc <= 64

    for (int j = 0; j < N; j += Bc) {
        int cur_Bc = min(Bc, N - j);
        float S_ij[64]; // 局部注意力分数，存在寄存器或 SMEM
        float m_curr = -INFINITY;

        // 1. 计算局部 S_ij = (Q_i @ K_j^T) * scale，并找当前块最大值
        for (int c = 0; c < cur_Bc; ++c) {
            float dot = 0.0f;
            for (int k = 0; k < d; ++k) {
                dot += Q_i[k] * K[(j + c) * d + k];
            }
            S_ij[c] = dot * scale;
            m_curr = fmaxf(m_curr, S_ij[c]);
        }

        // 2. 更新全局最大值与重缩放因子
        float m_new = fmaxf(m_prev, m_curr);
        float alpha = expf(m_prev - m_new); // 历史项衰减系数

        // 3. 计算当前块局部指数和，并更新 l_new
        float l_curr = 0.0f;
        float P_ij[64];
        for (int c = 0; c < cur_Bc; ++c) {
            P_ij[c] = expf(S_ij[c] - m_new);
            l_curr += P_ij[c];
        }
        float l_new = alpha * l_prev + l_curr;

        // 4. 重缩放历史累加输出 O_acc，并加上当前块的 P_ij @ V_j（暂不除 l_new）
        for (int k = 0; k < d; ++k) {
            float pv = 0.0f;
            for (int c = 0; c < cur_Bc; ++c) {
                pv += P_ij[c] * V[(j + c) * d + k];
            }
            O_acc[k] = alpha * O_acc[k] + pv;
        }

        m_prev = m_new;
        l_prev = l_new;
    }

    // 5. 循环全部结束后统一归一化写回 HBM
    for (int k = 0; k < d; ++k) {
        O_i[k] = O_acc[k] / l_prev;
    }
}

```

---

##### 三、现代 C++ 与底层编译分析（8–12）

更多 C++ 基础（类与对象、多态与继承、编译链接、异常、STL、类型推导与完美转发、并发，以及五道手写题）见 10.2。

###### 8. 内联（`inline`）和宏定义（`#define`）的区别

- **处理阶段不同**：宏在**预处理阶段**做纯文本替换；`inline` 函数在**编译阶段**由编译器按代价模型决定是否展开到调用点（`inline` 关键字只是建议）。
- **类型与语法检查**：宏不做类型检查，容易因缺少括号或参数副作用（如 `MAX(a++, b++)`）引发隐蔽 bug；`inline` 是真正的函数，有完整的类型检查、作用域规则和返回值校验。
- **可调试性与链接属性**：宏展开后难以单步跟踪；`inline` 函数在 Debug 模式下通常保留调用，便于调试。C++ 中 `inline` 还有特殊的链接属性：可以在头文件中定义并被多个翻译单元包含，不会报重复定义。

###### 9. 左值引用（`&`）和右值引用（`&&`）

- **左值与右值**：左值（lvalue）有持久地址和名字（如变量、解引用的指针）；右值（rvalue）是即将销毁的临时对象或字面量（如表达式结果 `a + b`、按值返回的临时量）。
- **绑定规则**：非常量左值引用 `T&` 只能绑定左值；`const T&` 左值右值都能绑定（并延长临时对象的生命周期）；右值引用 `T&&` 专门绑定右值，用于接管临时对象的资源。
- **移动语义**：移动构造 / 移动赋值（`T(T&&)`）直接"窃取"即将销毁对象的堆内存或文件句柄，避免深拷贝。`std::move` 只是把左值强转为右值引用（`static_cast<T&&>`），本身不搬运数据。
- **完美转发**：模板中的万能引用（`T&&`，`T` 为推导类型时）配合 `std::forward<T>(arg)`，把实参原本的左值 / 右值属性原样传给内层函数。

###### 10. 智能指针

C++11 的智能指针用 RAII 自动管理动态内存，防止泄漏和悬空指针：

- **`std::unique_ptr`**：**独占所有权**，不可拷贝，只能 `std::move` 转移；与裸指针同大小、几乎零开销，默认优先使用。
- **`std::shared_ptr`**：**共享所有权**，控制块里有线程安全的引用计数，最后一个 `shared_ptr` 析构时释放资源。要避免两个对象互相持有 `shared_ptr` 造成**循环引用**；推荐用 `std::make_shared`，把对象和控制块放在一次分配里。
- **`std::weak_ptr`**：**弱引用**，不增加强引用计数，用来打破循环引用或做缓存观察；访问前用 `lock()` 提升为临时的 `shared_ptr`，确认对象仍然存活。

###### 11. 可变参数模板（Variadic Templates）

允许模板接受**任意数量、任意类型**的参数（C++11），是 `std::tuple`、`std::make_shared`、日志或 kernel 启动器包装的基础：

- **基本语法**：模板参数包 `typename... Args`、函数参数包 `Args&&... args`，`sizeof...(Args)` 取参数个数。
- **参数包展开**：
  1. **递归展开（C++11 / 14）**：写一个终止重载，再写拆成 `head, tail...` 的递归版本。
  2. **折叠表达式（C++17）**：一行完成归约，如 `(std::cout << ... << args)`、`(args + ...)`。
  3. **`if constexpr`（C++17）**：配合 `sizeof...(Args) > 0` 在编译期裁掉终止分支，不必写多个重载。

###### 12. 怎么看编译产物？

按编译阶段分层查看（GCC / Clang 与 NVCC 都适用）：

1. **汇编与中间 IR**（看指令生成、向量化与内联效果）：
   - C / C++ 汇编：`g++ -O3 -S main.cpp -o main.s`，加 `-fverbose-asm` 附带源码变量注释。
   - LLVM IR：`clang++ -O3 -S -emit-llvm main.cpp -o main.ll`，看循环展开、SIMD 向量化与死代码消除。
   - CUDA：`nvcc -ptx kernel.cu` 看 PTX；`cuobjdump -sass` 或 `nvdisasm` 看真正执行的 SASS，确认是否有 `LDG.E.128` 向量加载、`HMMA` / `WGMMA` / `UTCMMA` 张量指令，以及有没有 `LDL` / `STL`（寄存器溢出）。
2. **目标文件与符号表**（排查链接错误、ABI 冲突）：
   - `nm -C a.out` 或 `objdump -t a.out`：看符号类型（未定义 `U`、代码段 `T`、数据段 `D`），`-C` 还原 C++ 名字修饰。
   - `readelf -h / -S / -d a.out`：看 ELF 头、各段（`.text`、`.rodata`、`.bss`）大小和动态库依赖。
3. **反汇编与动态依赖**（定位线上崩溃、库加载问题）：
   - `objdump -d -C a.out`、`addr2line -e a.out <addr>`：把崩溃栈里的地址映射回源码行号。
   - `ldd a.out`：查看运行时链接的 `.so` 路径和缺失项。

#### 补充：矩阵乘 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$ 的计算量（FLOPs）怎么算？

结论：总浮点运算次数约为 $2MNK$ FLOPs（即 $MNK$ 次乘加 MACs）。

推导过程：

1. 看输出矩阵 $C$ 有多少个元素：$C$ 是 $M$ 行 $N$ 列，共有 $M \times N$ 个结果元素。
2. 看算出 1 个元素需要多少次计算：根据矩阵乘法定义，输出元素 $C_{i,j}$ 是 $A$ 的第 $i$ 行（长度 $K$）与 $B$ 的第 $j$ 列（长度 $K$）做点积：

$$C_{i,j} = \sum_{k=1}^{K} A_{i,k} \cdot B_{k,j}$$

   - 这里需要做 $K$ 次乘法；
   - 再把这 $K$ 个乘积加起来，严格来说需要 $K - 1$ 次加法（通常工程上近似记为 $K$ 次加法）。
   - 一次乘法 + 一次加法合称 1 次 MAC（乘累加），算作 2 次浮点运算（2 FLOPs）。
3. 乘起来得到总量：

$$\text{总运算量} = (M \times N) \times 2K = 2MNK \text{ FLOPs}$$

计算密度（Arithmetic Intensity）的顺带推论：

- 三个矩阵的总元素个数为 $MK + KN + MN$。
- 当 $M, N, K$ 都很大时，计算量 $2MNK$ 是三次方级别，而数据搬运量是平方级别——所以大矩阵乘通常是算力受限（Compute-bound），而当 $M=1$（如大模型 Decode 阶段的矩阵向量乘）时，计算量退化为 $2NK$，和权重读取量 $NK$ 同阶，就变成了显存带宽受限（Memory-bound）。GEMV 怎么写见 2.3 详解 4；整个 Transformer 的计算量手推见 2.6 详解六。

## 第 2 章 GPU 架构与算子优化

### 2.1 地平线算子开发面试

> 原稿署名：小红书「炒饭达人彪彪」。题中"现司"指候选人当前公司的自研芯片。

#### 面试题

1. 自我介绍
2. 现司算子开发和寒武纪算子开发的差异(内存模型&编程模型)
3. 现司芯片架构和其他竞品的差异(着重回答和Nvidia相比)
4. 现司芯片的PE是什么？数量多少？为什么如此设计？
5. 这32个PE，线程如何分配？数据读写是是有local memory，还是DRAM？
6. 每个PE计算负载是多少？
7. 提到的现司的local memory大小是多少？那如果是较大的权重数据，如何更高效的使用该local memory呢？
8. 当前芯片主要业务场景是哪些？适配/优化过哪些模型？
9. 了解kv 缓存吗？现司的产品，执行大模型时，KV Cache数据流向是怎样呢？
10. 你们部署的这几个模型采用的是什么样的精度？权重是4比特，那特征图呢？
11. 量化的模型，是动态的还是静态的？
12. 反量化从四比特到BF16，是用什么方式做的?
13. 了解算子实现时查表法吗？查表用的表存储在哪里，存储位置的不同会对推理效率产生什么影响?
14. 现司芯片算力是多少？那BF16的算力呢？每个PE可以分配多少算力呢？
15. 了解脉动MAC阵列吗？现司算力的MAC阵列是成累加指令，是乘然后加累加的形式?
16. 一条计算指令，现司是gemm的指令还是GMV?
17. 你开发的MatMul算子，典型的shape，dtype，layout都是什么？
18. 硬件上一条支持的GMM指令的典型尺寸，现司是如何设定的?
19. 计算两个输入操作数的贮存方式是Input stationary?
20. 矩阵乘法有哪些优化方法？分块计算是拆分的K吗？K是累加的吗?如果shape过大，那其他的维度如何处理呢？
21. 做过模型或者算子的benchmark吗？计算过理论效率吗？做benchmark测试对比时的基底是什么?

- **代码题**：阅读给定代码并定位缺陷。

  **检查清单**（算子代码常见缺陷，按顺序过一遍）：
  1. **越界**：尾块是否判断 `idx < n`；向量化读写时 `n` 不是 4 / 8 的倍数怎么办；地址是否对齐。
  2. **整数溢出**：大张量的索引用 `int` 相乘会溢出，应转成 64 位再乘。
  3. **同步**：`__syncthreads()` 放在分支里（部分线程到不了，导致死锁或未定义行为）；shared memory 写完到读之前缺少屏障；多级缓冲复用 stage 前没有等待上一轮消费完。
  4. **竞态**：多个线程写同一地址却没有用原子操作或归约。
  5. **精度**：低精度累加（应 FP32 累加）；softmax 没减最大值；混用 `float` / `half` 时的隐式转换。
  6. **性能**：未合并访存、bank conflict、分支发散、寄存器溢出。
  7. **资源与错误处理**：kernel launch 后不检查错误；内存泄漏；stream 与 event 的使用顺序错误。

#### 参考答案（以 NVIDIA GPU 为例）

> 原题问的是候选人所在公司的自研芯片。以下统一映射到 NVIDIA GPU（Hopper / Blackwell）语境作答，便于理解概念；实际面试时应换成自己真正用过的芯片及其参数。

##### 一、编程/内存模型与架构对比（2–7 题）

###### 2. NVIDIA 算子开发 vs. 寒武纪（MLU）算子开发的差异（内存模型 & 编程模型）

- 编程模型：
  - NVIDIA（CUDA / CuTe / Triton）：以 SIMT（单指令多线程） 为核心，线程组织为 Grid -> Block -> Warp (32 threads)，同时提供 wgmma（Hopper，Warp Group 级）和 tcgen05.mma（Blackwell 数据中心卡，单线程发起、累加器在 TMEM）等张量级原语，以及 Triton 的 Block/Tile 级编程抽象。
  - 寒武纪（Bang / CNNL / Triton-MLU 等）：更偏重多核任务并行 + 向量/张量指令块级计算，常见按 Core / Cluster 划分任务，在核内显式组织片上缓存搬运与向量/矩阵计算指令，整体更贴近“主机下发任务 -> 多核并行执行块级计算”的 DSA 编程范式。
- 内存模型：
  - NVIDIA：采用硬件管理的隐式 Cache 层次 + 显式 Shared Memory（SMEM）/ 寄存器 / Blackwell TMEM。Global Memory（HBM/GDDR）经由 L2 Cache 和 SM 内的 L1/Tex/Shared Memory 统一编址，支持 cp.async 和 TMA 硬件异步搬运，L1/SMEM 命中由硬件自动或半自动管理。
  - 寒武纪：更强调显式片上存储（如 NRAM / WRAM / SRAM 等 Scratchpad）与片外 DDR/HBM 之间的显式搬运与管理，数据常需显式拷贝到片上高速缓冲后再喂给计算单元，访存路径和生命周期由软件/编译器更直接掌控。

###### 3. NVIDIA 芯片架构与其他竞品的差异

相比专用 AI 芯片/DSA（如 TPU、寒武纪 MLU、各类推理卡）：

- 通用性与生态：NVIDIA 以 SIMT 通用计算核 + Tensor Core + 成熟 CUDA/PTX/SASS/Nsight 生态取胜，对动态 Shape、稀疏/非规则计算、自定义融合 Kernel 和训练+推理全栈支持最完整。
- 存储与调度机制：NVIDIA 拥有庞大的硬件 Cache（L2 + L1/SMEM）与多级异步流水（TMA、mbarrier、wgmma/umma），在多并发、变长输入下能靠硬件调度维持高利用率；部分 DSA 则倾向用更规整的脉动/矩阵阵列与显式片上缓冲，在特定固定 Shape 和低功耗/特定精度下追求更高能效比。

###### 4. NVIDIA 芯片的 PE 是什么？数量多少？为什么如此设计？

- 什么是 PE：在 NVIDIA GPU 语境下，若把基本计算单元对应到 CUDA Core（FP32/INT32 标量/ALU 单元） 或 Tensor Core 矩阵计算单元，它们就是执行算术乘加与矩阵运算的基本 PE。
- 数量多少：没有固定的“32 个 PE”——不同 GPU 型号规模差异巨大（例如消费级 RTX 5090 拥有数万个 CUDA Core 与数百个第 5 代 Tensor Core；数据中心 Blackwell/Hopper 同样按 SM 阵列规模配置大量 CUDA Core 与 Tensor Core）。如果题目里提到“32”，更常见的是指一个 Warp 的 32 个线程，或是特定实验/模拟架构里的子单元数量。
- 为什么如此设计：高并发 SIMT 阵列配合专用 Tensor Core，是为了用海量并行线程掩盖访存延迟，同时把高密度的矩阵乘加交给专用张量硬件以获得远高于通用标量 ALU 的吞吐与能效。

###### 5. 多计算单元如何分配线程？数据读写走 Local Memory 还是 DRAM？

- 线程/任务分配：Host 启动 Kernel 时指定 Grid 和 Block 维度，GPU 调度器将 Thread Block 分配到各个 SM（Streaming Multiprocessor），SM 再按 Warp（32 线程） 调度执行；张量计算则由 Warp 或 Warp Group 协作调用 Tensor Core。
- Local Memory vs. DRAM：
  - DRAM（HBM / GDDR）：即 Global Memory，容量大但延迟高、带宽相对片上存储小，存放输入/输出张量、模型权重与 KV Cache。
  - Local Memory：在 CUDA 术语中，Local Memory 并不是独立的高速片上 SRAM，而是位于片外 Global Memory（DRAM）中的线程私有空间（用于寄存器溢出 Register Spill、动态索引大数组等），一旦落入 Local Memory 往往意味着访存变慢。
  - 真正的高速片上存储是 寄存器（Register File）、Shared Memory（SMEM） 以及 Blackwell 的 Tensor Memory（TMEM）。

###### 6. 每个计算单元的计算负载是多少？

- 每个 CUDA Core 或 Tensor Core 承担多少计算负载，取决于 Tile 分块大小、Batch Size、序列长度/通道数以及 Grid 映射方式。
- 在 GEMM 中，若将输出矩阵拆成 Block Tile 与 Warp/Thread Tile，每个线程通常负责累加一小块寄存器片段（如 $T_M \times T_N$）并沿 $K$ 维循环乘加；负载是否均衡取决于 总 Tile 数能否铺满所有 SM 以及尾块（Tail Tile）是否导致尾部空闲。

###### 7. 片上高速存储大小是多少？大权重如何更高效使用片上存储？

- 片上存储容量：NVIDIA GPU 按 SM 配置 Shared Memory（通常每 SM 可配置至上百 KB 级，具体视架构与 SMEM/L1 划分而定）、L1/L2 Cache 以及 Blackwell 新增的 TMEM，远小于动辄数十 GB 的显存（HBM/GDDR）。
- 大权重高效利用片上存储的方法：
  1. 分块驻留（Tiling）：按片上 SMEM/TMEM 容量切分权重矩阵块，每次只搬运当前迭代需要的权重 Tile。
  2. Double Buffering / 多级流水：用 cp.async 或 TMA 在算当前权重块的同时预取下一块权重，隐藏 DRAM 读延迟。
  3. 算子融合与激活复用：让同一块权重尽量服务于更大的 Batch/Token 块（提升计算访存比），或在片上直接完成反量化/激活后写出，减少中间结果落盘。

##### 二、业务场景、KV Cache、量化与查表法（8–13 题）

###### 8. 主要业务场景与适配/优化过的模型

- 在 NVIDIA 平台上，典型场景涵盖 LLM / VLM 大模型推理与训练、多模态理解与生成、推荐/检索、视觉感知与自动驾驶/具身智能。
- 常见适配与优化的模型包括 Llama / Qwen / DeepSeek 等 Transformer 与 MoE 架构、扩散模型/视觉模型，优化手段通常围绕 FlashAttention、低比特 GEMM（FP8 / NVFP4 / INT4）、KV Cache 分页与前缀复用、Continuous Batching、Speculative Decoding 以及 Tensor / Expert / Pipeline 并行展开。

###### 9. KV Cache 与 NVIDIA GPU 执行大模型时的数据流向

- KV Cache 作用：自回归解码时缓存历史 Token 的 Key 和 Value 张量，避免每步重复计算前面所有 Token 的注意力投影。
- NVIDIA 推理引擎（如 vLLM / SGLang / TensorRT-LLM）中的数据流向：
  1. Prefill 阶段：输入 Prompt 经 Embedding 与 QKV 投影后，计算出的 $K, V$ 按 Paged KV Block（分页块） 写入显存（HBM）中的 KV Cache 池，同时产出首个 Token。
  2. Decode 阶段：每生成一个新 Token，仅计算当前单步的 $Q, K, V$；新 $K, V$ 追加写入对应 KV Block，Attention Kernel 从 HBM 分块读取历史 KV Block 与当前 $Q$ 完成计算，并将更新后的状态交由下一层继续执行。

###### 10. 部署模型的精度组合（权重 4-bit，特征图/激活呢？）

- 当权重采用 4-bit（如 INT4 / W4A16 / NVFP4 / MXFP4）时，特征图（激活值）通常根据硬件支持与精度敏感度选择：
  - W4A16 / W4ABF16：权重 4-bit 存与搬运，激活保持 FP16 或 BF16（在 Decode 等访存受限场景下既能压低权重显存与带宽，又能保住激活精度）。
  - NVFP4 / MXFP4（Blackwell 等低比特路线）：权重与激活均可采用 FP4 配合微缩放因子（Micro-scaling / Block Scale）参与低比特张量计算，敏感层或残差/Norm 路径仍保留 BF16/FP16。各格式的 block 大小与 scale 格式对比见 3.7。

###### 11. 量化的模型是动态的还是静态的？

- 权重：绝大多数离线部署场景下属于静态量化（缩放因子 scale 及可选 zero-point 在量化/校准阶段提前算好并固化）。
- 激活（特征图）：既有静态量化（通过校准集统计激活分布，固定 scale，推理时无需额外统计整张量极值），也有动态量化（如按 Token 或按 Group 在运行时实时计算最大值与 scale，对长尾/突发激活分布更鲁棒，但增加在线统计与量化 Kernel 开销）。Blackwell 上的 MXFP4 / NVFP4 激活通常是动态的块级量化：每 16 或 32 个元素在线算一个 scale，由 Tensor Core 在 MMA 内部应用。

###### 12. 反量化从 4-bit 到 BF16 用什么方式做？

- 核心步骤：从内存中读取打包在一起的 4-bit 数值（例如一个 32-bit 寄存器解包出 8 个 4-bit 元素）-> 转换为整型或浮点中间值 -> 乘以对应的 scale（若有零点则先减 zero-point）-> 转为 BF16。
- 工程实现方式：通常不单独写一个独立反量化 Kernel 把完整 BF16 权重写回 HBM，而是在 GEMM / MatMul Kernel 内部做 Fused Dequantization（算子融合反量化）：权重分块读入片上后，在寄存器或计算流水线中边解包/反量化边送入矩阵乘累加，直接输出 BF16/FP32 结果，避免二次访存。

###### 13. 查表法（LUT）及存储位置对推理效率的影响

- 用途：用预计算好的查找表替代复杂超越函数或非线性映射（如 exp、sigmoid、tanh、特定激活函数或量化映射表）。
- 存储位置与影响：
  - 寄存器 / Shared Memory（片上 SRAM）：延迟极低、带宽高，适合小表；但容量有限，表过大挤占 SMEM/寄存器会降低 Occupancy。
  - L2 Cache / Global Memory（DRAM）：容量大、可放大表，但访问延迟高、会占用显存带宽并可能产生 Cache Miss；在 GPU 上，若查表导致线程束访存不合并或频繁 Miss，往往不如直接用硬件指令算近似函数快。

##### 三、算力、MAC/GEMM 指令、MatMul 优化与 Benchmark（14–21 题）

###### 14. NVIDIA 芯片算力、BF16 算力与单单元算力分配

- 算力计算公式：峰值算力（TFLOPS / TOPS）约等于 SM 数量 × 每 SM 对应计算单元吞吐（每周期 FLOPs/OPs） × 时钟频率。
- BF16 算力：由 Tensor Core 的 BF16 矩阵乘吞吐决定，通常高于 FP32 CUDA Core 标量算力，但低于 FP8 / FP4 等更低精度的峰值吞吐（具体数值随具体 GPU 型号与 Boost/TDP 功耗墙而定）。
- 单单元算力分配：硬件本身按 SM 调度 Block，每个计算单元的理论算力是均匀的，但实际分到的有效算力取决于 Kernel 是否用到 Tensor Core、指令发射利用率、是否存在访存/同步停顿以及动态降频。

###### 15. 脉动 MAC 阵列与乘加指令形态

- 脉动阵列（Systolic Array）：一种由二维网格排列的乘累加（MAC）单元组成的阵列，数据按时钟节拍在相邻单元间规则流动并复用，减少对共享存储的重复读写。
- NVIDIA 现状：NVIDIA GPU 的核心并非传统意义上完全静态的纯脉动阵列，而是 SIMT 线程阵列 + 高度流水化的 Tensor Core 矩阵计算引擎；其矩阵乘指令本质上执行的是乘累加（MMA：D = A * B + C），输入操作数相乘后累加到更高精度累加器（如 FP32 或 INT32）中以保证数值精度。

###### 16. 一条计算指令是 GEMM 还是 GEMV？

- 在 NVIDIA Tensor Core 指令集（如 mma.sync、wgmma.mma_async、umma）中，底层硬件指令是固定分块形状的矩阵乘累加（GEMM Tile 指令），而不是单独为 M=1 设计的独立 GEMV 硬件指令。
- 当推理处于 Decode 阶段（M=1 或很小 Batch） 时，虽然逻辑上是 GEMV/瘦矩阵乘，但仍会映射到 GEMM/向量化 Kernel 上执行，此时算力利用率低、主要受制于读取权重的 HBM 带宽。GEMV kernel 的写法见 2.3 详解 4。

###### 17. MatMul 算子的典型 Shape、Dtype 与 Layout

- Shape：
  - 训练或 Prefill 阶段：较大的 M（Batch × SeqLen）、K、N（如 [2048, 4096] x [4096, 4096] 或 MoE 专家层分块维度）；
  - Decode 阶段：M 较小（如 1 ~ 64），K 和 N 为模型隐藏维度或 FFN 中间维度。
- Dtype：常见 FP16、BF16、FP8（E4M3/E5M2）、INT8，以及 Blackwell 上的 NVFP4/MXFP4，累加器通常用 FP32 或 INT32。
- Layout：常见 Row-Major（行主序） 或 Col-Major（列主序）（如 TN / NN / NT 组合），并在 Shared Memory / TMEM 中配合 Swizzle（交错布局） 消除 Bank Conflict 并适配 Tensor Core 访存模式。

###### 18. 硬件上矩阵乘指令的典型尺寸如何设定？

- NVIDIA Tensor Core 指令支持的 Tile 尺寸（如 M x N x K）是由硬件电路与操作数/累加器位宽共同决定的固定或离散组合（例如不同精度与架构下常见的 16x8x16、64xN x16 或更大的 Warp Group / Tensor Memory Tile）。
- 设定原则是在单周期计算吞吐、寄存器/TMEM 容量、指令编码位宽与数据搬运对齐之间取得平衡。

###### 19. 计算两个输入操作数的存储方式是 Input Stationary 吗？

- 不是单一的 Input Stationary。在 NVIDIA GPU 的执行模型中：
  - 权重和激活分块通常先从 Global Memory 搬运到 Shared Memory（以及 Blackwell 的 TMEM），再送入 Tensor Core 寄存器/执行单元完成乘累加；
  - 累加器结果在 $K$ 维循环过程中持续驻留在累加器（寄存器或 TMEM）中（更接近 Output Stationary 的累加语义），同时 $A$ 和 $B$ 的分块按流水阶段在 SMEM/TMEM 中轮换预取。

###### 20. 矩阵乘法有哪些优化方法？多维分块如何处理？

- 常见优化方法（多级分块与流水的细节见 1.6 Q1）：
  1. 多级分块（Block / Warp / Thread / Tensor Core）提高片上数据复用；
  2. 异步流水与双缓冲（cp.async / TMA + mbarrier / Warp Specialization）掩盖访存延迟；
  3. SMEM Swizzle 与 128-bit 向量化访存，消除 Bank Conflict 并吃满带宽；
  4. Epilogue 融合（Bias / 激活 / 量化 / 写回），减少中间结果写回；
  5. Split-K / Stream-K：M、N 较小、Tile 数不足以铺满所有 SM 时，把 K 维拆给多个 SM 并行再归约。
- **分块不只拆 K**：K 是归约维，每次迭代累加部分和；M、N 是输出维。shape 很大时三个维度同时分块：外层遍历 M、N 的输出 Tile（Tile 多则分给更多 SM 并行），内层沿 K 累加（K 很大时循环次数增加，或做 Split-K）。

###### 21. Benchmark、理论效率与对比基底

- 理论效率（如 MFU / Compute Utilization）：
  - 计算公式通常为：实际达到的有效算力（FLOPs / 实际耗时） / 硬件理论峰值算力（对应精度与时钟状态）。
  - 需注意区分算法有效 FLOPs与含 Padding/无效计算的 FLOPs，以及当前 GPU 是否因功耗/温度触发降频。
- Benchmark 对比基底：
  - 对比时必须固定相同硬件与时钟模式、相同模型/算子输入 Shape 与 Batch/序列长度、相同精度口径；
  - 常见对比基底包括：原生/未融合算子实现、主流框架或算子库基线（如 PyTorch / cuBLAS / FlashAttention / CUTLASS 基线），或者同一优化项开启前后的对照版本（如“无融合/无 Swizzle/无流水” vs. “优化后版本”）。

### 2.2 Kimi AI Infra 一面

#### 速记

| 问题 | 速记要点 |
|---|---|
| DeepEP normal / low-latency 模式区别 | Normal：训练 / Prefill，吞吐优先，跨节点按 rank 去重转发；Low-latency：Decode，延迟优先，不做 D2H 同步 |
| Ulysses SP 与 Ring Attention 区别 | Ulysses：All-to-All 重排 sequence / head；Ring：沿环传 KV，可以通信计算 overlap |
| DCP 怎么做 | KV 按 sequence 分片；通信 Q，各 rank 算 partial attention，最后 merge O / LSE |
| Online Softmax / LSE merge 怎么做 | running max + rescale + 加权合并 |
| Ampere → Hopper → Blackwell 有什么变化 | cp.async / MMA → TMA / WGMMA → TCGEN05 / Tensor Memory；越来越强调异步编程和显式 software pipeline |
| Tensor Memory 怎么做 pipeline，num_stages 怎么选 | double buffer；结合计算 / 访存比例和片上资源约束 |
| register / shared memory 怎么影响 occupancy；Persistent Kernel 怎么隐藏 latency | 影响 resident CTA / warp 数；Persistent Kernel 更依赖 kernel 内的 software pipeline |
| Grouped GEMM：contiguous / masked 区别，tile 怎么调度 | 动态 M / padding；tile scheduling；swizzle / L2 reuse |
| MXFP8 与 block-wise FP8 区别 | 量化粒度、scale 开销，以及 scale 与 MMA 的 overlap |
| TMA 与 cp.async 怎么选 | TMA 适合规则 tensor tile；cp.async 更灵活 |

#### 详解

##### 1. DeepEP Normal vs. Low-Latency 模式

DeepEP 是面向 MoE Expert Parallel 的 All-to-All 通信库：dispatch 把 token 发到专家所在的 rank，combine 把专家输出收回原 rank。两种模式的取舍如下：

| 维度 | Normal 模式 | Low-Latency 模式 |
|---|---|---|
| 典型场景 | 训练、推理 Prefill（token 多、batch 大） | 推理 Decode（token 少，对 TPOT 尾延迟敏感） |
| 优化目标 | 吞吐与链路带宽利用率 | 单次 dispatch / combine 的延迟 |
| 链路使用 | 节点内走 NVLink、节点间走 RDMA，做非对称带宽转发 | 纯 RDMA（IBGDA，由 GPU 直接发起网络请求） |
| 去重 | 一个 token 选中同一目标节点上的多个专家时，跨节点只发送一次，到达后再经 NVLink 分发给各 rank | 不做复杂去重与重排，按专家直接写入预分配的接收缓冲 |
| CPU 同步 | 先在 GPU 上统计每个 rank 要接收的 token 数，再拷回 CPU（D2H）分配接收张量，因此有 CPU-GPU 同步，不兼容 CUDA Graph | 按最大 token 数预分配固定大小的缓冲，没有 D2H 同步，兼容 CUDA Graph |
| 计算通信重叠 | 通信 kernel 占用部分 SM，SM 数可配置 | 基于 hook 的重叠：先发出请求，之后再调用 hook 等待接收，期间不占用 SM，可与其他计算（如另一个 micro-batch）重叠 |
| 输出布局 | 紧凑排列的 token，配合 contiguous grouped GEMM | 按专家排列的 `[num_local_experts, max_tokens, hidden]`，配合 masked grouped GEMM |

##### 2. Ulysses SP、Ring Attention 与 DCP

长上下文并行中，三者切分维度与通信原语各有侧重：

- Ulysses Sequence Parallel（SP）：在序列维度切分输入，在 Attention 计算前通过 All-to-All 从“按 Sequence 切分、Head 完整”转换为“按 Head 切分、Sequence 完整”，算完 Attention 后再通过 All-to-All 切回 Sequence 并行。优势是单次 Attention 内部无需多轮环状迭代；局限是 All-to-All 要求注意力头数能被并行度整除，且跨节点通信对带宽较敏感。
- Ring Attention：各 Rank 持有各自序列分片的 $Q, K, V$，沿环状拓扑传递 $K, V$ 块，边接收远端 $K, V$ 边计算当前块的局部 Attention，并与历史结果做在线合并。优势是不受 Head 数整除限制、支持超长序列，且可将环传与计算重叠；局限是多轮迭代在短块或高延迟互联下存在流水气泡与通信尾效。
- DCP（Context Parallel / Distributed Context Parallel，如 KV 分片 + 传 $Q$ 路线）：
  - 做法：将 KV Cache 按 sequence 维度分片驻留在各 Rank；需要计算注意力时，在各 Rank 间传递 $Q$（或按需拉取/轮转 $Q$ 分片），每个 Rank 用本地持有的 KV 分片对传来的 $Q$ 算 partial attention（输出局部 $O$ 与局部 log-sum-exp LSE），最后在对应 Rank 上对各分片的 (O, LSE) 做合并。

Ring 与 All-Gather 两种 CP 的对比，以及 DCP 的收益归因、开销取舍和精度验证见 3.9 第 6–12 题。

##### 3. Online Softmax / LSE Merge

当注意力被拆成多个分块（如 Ring Attention、FlashAttention 分块或按 KV 分片算 partial attention）时，不能直接把各块未经归一化的分子或分母相加，必须对齐指数基准：

- 核心状态量：对某一行 Query，块 $k$ 算出的局部最大值为 $m_k$，局部归一化指数和为 $l_k = \sum_j \exp(s_{kj} - m_k)$（等价于 $\text{LSE}_k = m_k + \log l_k$），局部未除分母的加权输出累加器为 $\tilde{O}_k = \sum_j \exp(s_{kj} - m_k) v_j$（或归一化后的 $O_k$）。
- 合并步骤（Running Max + Rescale + 加权合并）：
  1. 更新全局最大值：$m_{\text{new}} = \max(m_{\text{acc}}, m_k)$。
  2. 计算历史状态与当前块的衰减缩放因子：$\alpha_{\text{acc}} = \exp(m_{\text{acc}} - m_{\text{new}})$，$\alpha_k = \exp(m_k - m_{\text{new}})$。
  3. 合并分母与分子：

$$l_{\text{new}} = \alpha_{\text{acc}} l_{\text{acc}} + \alpha_k l_k$$
$$\tilde{O}_{\text{new}} = \alpha_{\text{acc}} \tilde{O}_{\text{acc}} + \alpha_k \tilde{O}_k$$

若各块给出的是已归一化的局部输出 $O_k$ 和 $\text{LSE}_k = m_k + \log l_k$，可以直接用 LSE 合并：

$$\text{LSE}_{\text{new}} = \log\left(e^{\text{LSE}_{\text{acc}}} + e^{\text{LSE}_k}\right) = M + \log\left(e^{\text{LSE}_{\text{acc}} - M} + e^{\text{LSE}_k - M}\right),\quad M = \max(\text{LSE}_{\text{acc}}, \text{LSE}_k)$$

$$O_{\text{new}} = e^{\text{LSE}_{\text{acc}} - \text{LSE}_{\text{new}}}\, O_{\text{acc}} + e^{\text{LSE}_k - \text{LSE}_{\text{new}}}\, O_k$$

两个权重之和恰好为 1。Ring Attention、DCP、FlashDecoding（split-KV）的最终合并用的都是这个公式。

##### 4. Ampere → Hopper → Blackwell 演进

一句话：数据搬运、张量计算和同步逐代从线程手里卸载到专用硬件。

- Ampere（sm_80）：cp.async 异步拷贝到 Shared Memory，mma.sync 矩阵乘，线程级控制与同步仍较重。
- Hopper（sm_90）：TMA 硬件搬运、WGMMA（Warp Group 发射，操作数可直接读 SMEM）、mbarrier 驱动的 Producer-Consumer 流水。
- Blackwell 数据中心卡（sm_100）：tcgen05 指令与 Tensor Memory（TMEM），累加器离开寄存器文件。消费级 Blackwell（sm_120，RTX 50 系）没有 TMEM 和 tcgen05，仍用扩展的 mma.sync。

硬件越异步，越要靠显式的 software pipeline（多级缓冲、Warp 角色分工、屏障同步）才能吃满峰值。逐项对比表见 3.5 一，Hopper / Blackwell 各自的新特性清单见 2.4 三。

##### 5. Tensor Memory Pipeline 与 num_stages 选择

在 Blackwell 等具备 TMEM 的架构上做 Pipeline，本质是让访存/搬运阶段、数据准备/缩放阶段与矩阵计算阶段在时间上重叠：

- 常见做法：采用 Double Buffer 或多级环形缓冲（num_stages >= 2），配合异步屏障（mbarrier）协调 Producer（负责搬运/准备数据）与 Consumer（负责发射矩阵乘指令）的读写边界，防止覆盖仍在被计算的缓冲槽位。
- num_stages 怎么选：
  1. 访存延迟与计算耗时比：当 Global/SMEM 搬运延迟相对单 Stage 计算较长时，需要更大的 num_stages 来隐藏延迟；若计算本身很重、已能覆盖搬运，过多 Stage 收益递减。
  2. 片上资源硬约束：TMEM 容量、Shared Memory 容量与寄存器文件是硬上限。num_stages 增大意味着多份 Tile 缓冲同时驻留，若导致 SMEM/TMEM 超限或迫使降低并发 CTA/Occupancy，反而会拖慢性能，因此通常在“能隐藏延迟”与“不挤爆片上容量/Occupancy”之间取折中值（常见 2～4 级视 Tile 大小而定）。

##### 6. Register / Shared Memory 与 Occupancy、Persistent Kernel

- 对 Occupancy 的影响：每个 SM 的寄存器和 Shared Memory 总量固定，单个 CTA 用得越多，能同时驻留的 CTA / Warp 就越少，Occupancy 下降；遇到访存或指令停顿时可切换的就绪 Warp 变少，延迟隐藏能力减弱。理论与实际 Occupancy 的区别、Occupancy 与性能的关系见 2.6 详解三。
- Persistent Kernel 如何隐藏延迟：Persistent Kernel 让少量常驻 CTA 在启动后通过循环持续拉取多个 Tile 任务，避免反复 Grid 启动/销毁开销，并保持片上状态复用。由于常驻 CTA 数量受限、未必靠“海量冗余 Warp 轮转”来掩盖全部延迟，它更依赖 Kernel 内部的显式 software pipeline（多级缓冲预取、计算与访存重叠、细粒度屏障同步）来持续喂饱计算单元。

##### 7. Grouped GEMM：Contiguous vs. Masked 与 Tile 调度

Grouped GEMM 用于同时计算多组大小不一的矩阵乘（典型如 MoE 中不同 Expert 分配到的 Token 数不同）：

- Contiguous vs. Masked：
  - Contiguous（紧凑拼接）：将各组有效 Token 紧密拼接在一起，按组偏移（offsets/cu_seqlens）索引各自矩阵块。优点是无 Padding 废算、内存紧凑；缺点是组边界处 Tile 可能跨组或出现非对齐尾块，需要处理组边界映射。
  - Masked（掩码/定长填充）：将每组对齐到固定上限或带 Mask 标记（如每个 Expert 预留最大容量，用 mask 或有效长度控制）。优点是寻址规整、便于静态/统一调度；缺点是当各组负载不均时，存在 Padding 带来的无效计算与访存浪费。
- Tile 调度与访存优化：
  - 动态 M / Padding 处理：针对变长或非对齐 $M$，需做好边界掩码/尾块处理，避免越界或算力空转。
  - Tile Scheduling：将所有组的输出 Tile 展平为统一任务池，按动态负载均衡或 Persistent 方式分配给 SM，缓解长尾组带来的负载不均。
  - Swizzle 与 L2 Reuse：通过 Tile 顺序重排（如 zigzag / group swizzle）让相邻调度的 Tile 共享同一块权重或激活输入，提高 L2 Cache 命中率，同时在 SMEM 侧用 Swizzle 规避 Bank Conflict。

##### 8. MXFP8 vs. Block-wise FP8

两者都是"FP8 数据 + 分块 scale"，差别在粒度、scale 格式，以及 scale 在哪里乘：

| | Block-wise FP8（DeepSeek-V3 式） | MXFP8（OCP Microscaling） |
|---|---|---|
| 粒度 | 激活 1×128，权重 128×128 | 每 32 个元素一组 |
| scale 格式 | FP32 | E8M0（只能是 2 的整数次幂） |
| scale 在哪里乘 | Hopper 的 FP8 MMA 不支持块缩放：沿 K 每 128 个元素把部分和提升到 CUDA Core 上乘 scale，再以 FP32 累加 | Blackwell 的 tcgen05 block-scaled MMA 在 Tensor Core 内部直接应用，不占 CUDA Core |
| 开销 | scale 少，但 CUDA Core 上的提升与累加要和 MMA 争发射槽 | scale 多，要按硬件布局摆好并随数据一起搬运 |

**Overlap 怎么做**：block-wise FP8 要把"CUDA Core 乘 scale"与下一段 K 的 MMA 交错执行（如两个 warpgroup ping-pong），否则 Tensor Core 会等；MXFP8 要把 scale 的搬运（SMEM → TMEM）纳入流水，与主数据一起预取。NVFP4、MXFP4 等格式的完整对比见 3.7。

##### 9. TMA vs. cp.async 怎么选

规则的多维 tile（GEMM、Conv、规则的 Attention 分块）选 TMA，省线程指令和寄存器；Gather / Scatter、变长或间接索引这类 TMA 描述不了的访存选 cp.async。两者的机制差异和选择依据详见 2.6 详解一。

### 2.3 摩尔线程 AI Infra 一面

#### 速记

| 问题 | 速记要点 |
|---|---|
| 异步 H2D 为什么一般需要 pinned memory，pageable memory 有什么问题 | pinned memory 的物理页常驻，不会被 swap / page out，DMA 可以安全访问；pageable memory 通常需要驱动额外 staging / pinning，异步性和带宽都会受影响 |
| memory-bound kernel 怎么判断是否还有优化空间、值不值得继续优化 | ① 看 memory throughput / roofline，离硬件带宽上限还有多远；② 看 register、occupancy、active warps，是否有足够并发隐藏访存延迟；③ 用 Amdahl 定律看该 kernel 在端到端耗时中的占比 |
| Hopper / Blackwell 上为什么只靠普通 LDG 很难打满带宽 | 需要足够多的 outstanding memory requests（memory-level parallelism）；可以增加 ILP、增加 stage，或通过 TMA + pipeline 持续发起异步搬运 |
| GEMV：A[M,N] × B[N,1] 怎么写高性能 CUDA kernel | 本质是每一行与向量 B 做 dot / reduction；A 合理 tiling，保证合并访存；B 有复用，可以利用 cache，不一定要手动搬进 shared memory；warp / block 内做归约 |
| 什么数据适合放 shared memory | 核心看是否存在 reuse；没有 reuse 时，shared memory 反而多一次数据搬运 |

#### 详解

##### 1. 为什么异步 H2D 一般需要 Pinned Memory？Pageable Memory 有什么问题？

GPU 的 DMA（Direct Memory Access）引擎直接按物理地址在主机内存与显存之间搬运数据，跳过 CPU 逐字节参与。

- Pageable Memory（可分页内存，如普通 malloc / new）的问题：
  1. 操作系统虚拟内存管理随时可能将物理页换出（Swap / Page Out）到磁盘，或重新映射物理页帧。如果 DMA 直接读取正在换出的虚拟地址，会读到脏数据或触发硬件访存错误。
  2. 因此，当对 Pageable Memory 发起 cudaMemcpyAsync 时，CUDA 驱动无法直接让硬件 DMA 读这块内存——它必须在内部先申请一块临时的 Pinned Staging Buffer，由 CPU 把用户缓冲区的数据拷贝到该 Staging Buffer，再通知 GPU DMA 从 Staging Buffer 搬往显存。
  3. 这导致两个后果：丢失异步性（驱动必须等 CPU 完成前台拷贝才能安全返回或按序推进），且多了一次主机侧内存拷贝，有效 PCIe 带宽显著下降。
- Pinned Memory（页锁定内存，如 cudaMallocHost / cudaHostAlloc）的优势：
  - 物理页帧被操作系统锁定在物理 RAM 中，不会被换出或移动，虚拟地址到物理地址的映射固定不变。
  - GPU DMA 引擎可以直接安全地发起 PCIe 事务读取该物理内存，实现真正的零中间拷贝、高带宽、与计算流重叠的异步传输。
  - 代价补充：过度分配 Pinned Memory 会减少操作系统可用于分页的物理内存，可能拖慢主机整体性能甚至引发系统 OOM。

##### 2. Memory-bound Kernel 怎么判断是否还有优化空间、值不值得继续优化？

评估是否继续调优一个访存受限（Memory-bound）算子，按“理论上限差距 → 微架构瓶颈归因 → 端到端 ROI（投入产出比）”三步决策：

1. 看硬件带宽上限（Nsight Compute / Roofline 分析）：
   - 对比实测 DRAM / HBM 吞吐（dram__throughput.avg.pct_of_peak_sustained_elapsed）与理论峰值带宽。
   - 如果带宽利用率已达到硬件理论上限的 80%–90% 以上（受限于 ECC、刷新周期、总线仲裁等物理开销，实测很难逼近 100%），说明已接近物理极限，单纯指令级调优空间极小，只能从算法/融合层面减少总访存字节数（如算子融合、低比特量化）。
2. 看并发与延迟隐藏能力（若带宽远未打满）：
   - 访存合并度（Coalescing）与 Cache 命中率：检查是否存在跨步访存、未对齐加载或无效的 Sector 读取（只用了 32B 缓存行中的几个字节）。
   - Occupancy / Active Warps / Register 占用：检查单个 Block 是否因寄存器或 Shared Memory 过多导致驻留 Warp 太少，没有足够的并发线程束在访存停顿时切换隐藏延迟。
   - Stall 原因（Warp Stall Sampling）：区分是 Long Scoreboard（真正等显存数据返回，说明在途请求不足）还是同步屏障/指令发射受限。
3. 结合 Amdahl’s Law 评估端到端收益：
   - 查看该 Kernel 在整体模型前向/单步 Decode 中的耗时占比。
   - 例如某算子在端到端只占 2% 的时间，即便花一周把它加速一倍，整体端到端也只快 1%；而占 35% 的核心算子哪怕优化 20%，就能带来 7% 的端到端收益。工程上优先把时间投入到占比高且距离硬件上限远的算子上。

##### 3. 为什么 Hopper / Blackwell 上只靠普通 LDG 很难打满带宽？

随着 Hopper / Blackwell 的 HBM3 / HBM3e 带宽飙升（数 TB/s 级别），而 DRAM 访问延迟的物理绝对时间并未等比例下降，根据 Little's Law（利特尔法则）：

$$\text{所需在途字节数（In-flight Bytes）} = \text{峰值带宽} \times \text{访存延迟}$$

系统必须同时维持海量未完成的访存请求（Outstanding Memory Requests / MLP，内存级并行）才能填满总线流水线。只靠传统线程执行普通 LDG 指令会遇到三重瓶颈：

1. 单线程在途请求受限与指令发射开销：每个线程发射一条 LDG 需要占用通用寄存器做目标存储、执行地址计算指令；当依赖该寄存器的后续指令触发记分牌（Scoreboard）阻塞时，该 Warp 就会停顿，无法继续向后发射新的访存请求。
2. 指令吞吐与寄存器压力的矛盾：若靠提高线程数（Occupancy）硬凑在途请求，会导致每线程可用寄存器变少；若靠单线程展开循环增加 ILP（指令级并行）发射多条 LDG，又会迅速耗尽寄存器文件（Register File），迫使 Occupancy 下降，两头受限。
3. TMA + Software Pipeline 的破局方式：
   - TMA（Tensor Memory Accelerator） 由专用硬件地址生成与搬运引擎以大块多维 Tile 为单位异步搬运数据，一条指令就能代表成千上万字节的连续/交错搬运请求，不经过线程寄存器中转，极大解放了寄存器和发射槽位。
   - 配合多级 Software Pipeline（Multi-stage Buffer + mbarrier），生产者 Warp 可以持续提前发射多轮异步搬运，在片上维持充足的在途数据流，从而稳稳打满 HBM 带宽。

##### 4. GEMV：$A[M, N] \times B[N, 1]$ 怎么写一个高性能 CUDA Kernel？

GEMV（矩阵向量乘）是典型的 Memory-bound 算子（计算访存比极低，约 2 FLOPs / 元素），优化核心不是拼 Tensor Core 算力，而是把读取矩阵 $A$ 的 HBM 带宽吃到极致。

**核心设计要点**

1. 数据布局与线程映射（保证 Coalesced Access）：
   - 矩阵 $A$ 必须采用 Row-Major（行主序） 存储，这样同一行内沿 $N$ 维相邻的元素在显存中地址连续。
   - 切忌让“一个线程算一整行”（会导致相邻线程跨行读取，彻底破坏合并访存）。正确做法是让一个 Warp（32 线程）甚至一整个 Thread Block 协作处理一行（或连续几行），相邻线程按 float4 / half2 / nv_bfloat162 向量化读取同一行中连续的 $N$ 维元素，实现 100% 合并访存。
2. 向量 $B$ 的复用策略（利用 L1 / L2 Cache）：
   - 矩阵 $A$ 的每一行都要乘以同一个向量 $B$，因此 $B$ 具有极高的跨行复用性。
   - 由于 $B$ 的体积通常只有几 KB 到几十 KB，只要向量化读取，$B$ 会自然驻留在 L1 / L2 Cache（或只读数据缓存 __ldg 路径）中，命中率极高；通常不需要专门消耗大量代码和同步屏障把 $B$ 手动搬进 Shared Memory（除非 $N$ 极小且多个小行组在单 Block 内极高频率复用）。
3. 分层归约（Warp Shuffle + Block Reduction）：
   - 每个线程先在寄存器中沿 $N$ 维步长循环累加局部点积（提高 ILP）；
   - 循环结束后，先用无同步的 __shfl_down_sync 进行 Warp 内规约；
   - 若是整个 Block 协作算一行，再将各 Warp 的局部和写入极小的 Shared Memory，由第一个 Warp 做二次 Shuffle 汇总并写回输出 $C[m]$。
4. 应对小 $M$ 场景（Split-K / Multi-row per Block）：
   - 当 $M$ 远小于 GPU 的 SM 数量时，若“1 个 Block 算 1 行”会导致大量 SM 闲置。此时应让多个 Block 沿 $N$ 维切分同一行（Split-N/Split-K），最后通过 atomicAdd 或轻量第二阶段 Kernel 汇总；反之若 $M$ 很大，则一个 Warp 算一行（一个 Block 放 4~8 个 Warp 算多行），减少 Block 内跨 Warp 同步开销。

**参考实现（每个 warp 处理一行）**：

```cuda
// 要求 N % 4 == 0 且 A、x 按 16 字节对齐；否则需补一段标量尾处理
__global__ void gemv_warp_per_row(const float* __restrict__ A,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int M, int N) {
    int row  = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // 每个 warp 一行
    int lane = threadIdx.x % 32;
    if (row >= M) return;                                     // 整个 warp 一起退出

    const float4* a4 = reinterpret_cast<const float4*>(A + (size_t)row * N);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.f;
    for (int i = lane; i < N / 4; i += 32) {      // 相邻 lane 读相邻 16 字节：合并 + 向量化
        float4 a = a4[i], b = __ldg(&x4[i]);       // x 走只读缓存，被所有行复用
        sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1)         // warp 内树形归约，不需要 shared memory
        sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) y[row] = sum;
}
// 启动：block = 256 线程（一个 block 处理 8 行），grid = ceil(M / 8)
```

通用的 warp / block 归约写法和整个数组的归约见 9.1–9.2。

##### 5. 什么数据适合放 Shared Memory？

判断数据是否值得放进 Shared Memory（SMEM），核心标准是 数据复用率（Data Reuse）与访存模式改善是否能覆盖额外的搬运与同步成本：

**适合放 Shared Memory 的数据**

1. 高复用率的矩阵/卷积分块（Tile Reuse）：例如 GEMM 中的 $A_{\text{tile}}$ 和 $B_{\text{tile}}$、FlashAttention 中的 $K_j, V_j$ 分块，搬入一次后会被 Block 内的多个 Warp / 线程反复读取数十甚至上百次，复用收益远超搬运开销。
2. 跨线程协作交换与归约数据（Inter-thread Communication）：Block 内跨 Warp 归约的中间和、前缀和（Scan）、直方图统计、局部排序等无法仅靠单 Warp Shuffle 完成的线程间通信数据。
3. 非合并访存重排（Transpose / Gather-Scatter Staging）：例如矩阵转置或特定 Layout 转换时，先以合并方式从 Global Memory 读入 SMEM（配合 Swizzle 避开 Bank Conflict），再按新方向从 SMEM 读出并合并写回 Global Memory。
4. 异步张量引擎的法定中转站：使用 Hopper TMA 或 cp.async 流水预取时，SMEM 作为片上多级环形缓冲区承接异步数据流。

**不适合放 Shared Memory 的数据**

1. 流式一次性数据（No Reuse）：只读一次就丢弃的逐元素算子（Element-wise Add / ReLU / Cast）输入，搬进 SMEM 不仅多花一趟 Global -> SMEM -> Register 的指令和带宽，还会挤占 SMEM 容量导致 Occupancy 下降。
2. 天然命中 L1/L2 Cache 的只读小向量：如上文 GEMV 中的向量 $B$，硬件 L1/L2 Cache 已能自动高效缓存，手动管理 SMEM 反而引入 __syncthreads() 同步停顿。
3. 单 Warp 内即可完成的点对点交换：直接用寄存器级的 __shfl_*_sync 指令即可完成，速度更快且零 SMEM 消耗。

### 2.4 阿里云 AI Infra 一面与二面

#### 面试题

**一面（电话面）**：端到端测试发现 MFU 较低，该怎么优化？原作者思路：用 torch profiler、nsys 看系统中有没有气泡（CPU 同步、并行通信能否被掩盖）；用 ncu 分析热点算子。

**二面**：

1. Shared Memory 的 bank 是怎么组织的？什么情况下会有 bank conflict？怎么解决（Padding / Swizzle / XOR Swizzle）？
2. 手撕：给定 32 个线程的访存方式，统计 bank conflict 次数。用简单的 C++ 就能实现，算法不难，主要考会不会写代码。
3. Hopper 相比 Ampere 有哪些变化？（TMA、WGMMA、Warp Specialization、Cluster / Multicast）
4. Blackwell 相比 Hopper 有哪些变化？（Tensor Memory、TCGEN05、2-SM MMA、MXFP8 / MXFP4）
5. FlashAttention 1～4 有没有了解？FA4 为什么要优化 Softmax / Exp？
6. B300 相比 B200 改变了什么？（原作者答：增加了 SFU 硬件单元的数量）
7. FA4 的延迟更新 Max、Exp 近似大概是怎么做的？

#### 参考答案

##### 一、一面：端到端 MFU 偏低怎么排查与优化？

MFU = 模型有效 FLOPs / (耗时 × 硬件峰值)。MFU 偏低，就是**有效计算时间占墙上时间的比例不够高**。排查按"时间线看空档 → 算子级看瓶颈 → 算法与并行层减少浪费"推进：

1. **端到端时间线（PyTorch Profiler + Nsight Systems）**：
   - **Host 侧气泡**：Python 调度开销、Host-Device 同步（`.item()`、打印 / 校验、动态 shape 重编译或重分配）让 GPU stream 断流。
   - **通信是否被掩盖**：AllReduce / AllGather / ReduceScatter / All-to-All 是否暴露在关键路径上；能否通过切 micro-batch、通信计算重叠或调整并行拓扑（TP / PP / EP / CP）压低暴露时间。
2. **单算子归因（Nsight Compute）**：挑耗时占比最高的算子，用 Roofline 判断是 compute-bound 还是 memory-bound（方法见 2.3 详解 2），再查是否漏用 Tensor Core、访存不合并、Occupancy 过低、小 shape 尾块，以及可融合的碎算子（Norm、激活、RoPE、量化 / 反量化）。
3. **算法层减少浪费**：大量 padding、不必要的重计算、低效的 Attention / GEMM 实现都会拉低 MFU；在保证精度和 SLO 的前提下，用算子融合、合适的量化精度和更好的分块 / 流水来消除。

训练任务里"GPU 利用率周期性偏低"的逐项排查表见 7.6。

---

##### 二、二面：Shared Memory Bank 组织、冲突与手撕统计

###### 1. Bank 组织与 Conflict 触发条件

本节是 Bank Conflict 的主讲位置。

- **组织方式**：Shared Memory 分为 **32 个 Bank**，每个 Bank 宽 **4 字节**。以 4 字节为单位的字索引 `word_idx = byte_addr / 4` 映射到 `bank_id = word_idx % 32`，即连续的 32 个字依次落在 Bank 0～31，每拍总带宽 128 字节。
- **触发条件**：**同一个 Warp 在同一拍**，有多个线程访问**同一个 Bank 的不同字地址**。
  - 多个线程访问同一 Bank 的**同一个地址**是广播（Broadcast），不算冲突。
  - 某个 Bank 被 $k$ 个不同地址访问时要串行 $k$ 次，即 $k$-way conflict；整条指令的耗时由冲突最严重的 Bank 决定。
  - 64 / 128 位的向量访存会按 phase 分批处理，判定口径见 2.6 详解四。

###### 2. 常见解决方法

- **Padding**：二维数组每行多补几个元素（如 `[rows][cols + pad]`），错开同列不同行的 Bank。简单，但占额外容量，且行首可能不再 16 字节对齐。
- **Swizzle / XOR Swizzle**：对坐标做位异或（如 `swizzled_col = col ^ ((row >> shift) & mask)`），不占额外容量就能把冲突打散，同时保持 `float4` / `ldmatrix` 的连续性。转置的完整写法和"为什么无冲突"的证明见 2.5 手撕。

###### 3. 手撕：统计 32 个线程访存的 Bank Conflict 次数

输入是 32 个线程各自访问的 4 字节字地址 `word_addrs[32]`，按 `bank = word_addr % 32` 分组，统计每个 Bank 收到多少个**不同**的字地址。下面按"每个 Bank 多出的串行次数之和"计数；也有面试官要的是"最大冲突度"（取各 Bank 不同地址数的最大值），写之前先和面试官对齐口径：

```cpp
#include <array>
#include <cstdint>
#include <unordered_set>

// 统计一个 Warp (32 线程) 单次访存的 bank conflict 次数
// word_addrs[i] 表示第 i 个线程访问的 4 字节字地址 (byte_addr / 4)
int count_bank_conflicts(const std::array<uint32_t, 32>& word_addrs) {
    std::array<std::unordered_set<uint32_t>, 32> bank_words;

    for (uint32_t w : word_addrs) {
        uint32_t bank = w % 32;
        bank_words[bank].insert(w);
    }

    int conflicts = 0;
    for (int b = 0; b < 32; ++b) {
        size_t unique_cnt = bank_words[b].size();
        // 0 个访问无冲突；1 个唯一字地址（单线程或同地址广播）无冲突；
        // >1 个不同字地址打在同一 bank，需额外串行 (unique_cnt - 1) 次
        if (unique_cnt > 1) {
            conflicts += static_cast<int>(unique_cnt - 1);
        }
    }
    return conflicts;
}

```

**补充**：若考的是 128-bit 向量访存（`float4`），一个线程占连续 4 个 Bank（从 `b` 到 `(b + 3) % 32`）。硬件会把 warp 分成 4 个 phase、每个 phase 8 个线程处理，所以应按 phase 分组，每组内把每个线程拆成它占用的 4 个 `word_addr`，再套用上面的逻辑。

---

##### 三、Ampere → Hopper → Blackwell 与 B300 vs. B200

三代的逐项对比表见 3.5 一，这里按题目给出两份清单。

###### 1. Hopper 相比 Ampere 的核心变化

- **TMA（Tensor Memory Accelerator）**：硬件搬运引擎，异步搬运多维 Tile 并支持 Swizzle，省掉线程的地址计算和寄存器开销。
- **WGMMA（Warpgroup MMA）**：4 个 Warp（128 线程）组成的 Warpgroup 协同发射矩阵乘，操作数可直接来自 Shared Memory。
- **Warp Specialization**：CTA 内的 Warp 分成 Producer（搬运）与 Consumer（计算），配合 `mbarrier` 构建更深的流水。
- **Cluster / Multicast**：Thread Block Cluster 内可以访问彼此的 Shared Memory（DSMEM），TMA 可以一次加载组播给多个 CTA，减少重复读 HBM。
- **FP8 Tensor Core**：原生支持 E4M3 / E5M2。

###### 2. Blackwell 相比 Hopper 的核心变化（数据中心卡 sm_100）

- **Tensor Memory（TMEM）**：每个 SM 新增的专用累加存储，MMA 的累加器放在这里，不再占寄存器文件。
- **tcgen05 指令（常称 UMMA）**：第五代 Tensor Core 指令，由**单个线程**发起，操作数用 SMEM 描述符给出，结果写入 TMEM，用 `tcgen05.commit` + mbarrier 等待完成。为什么不再需要整个 Warp Group 见 3.5 一。
- **2-SM MMA**：一对 SM（CTA pair）协作计算一个更大的 Tile，操作数分摊在两个 SM 的 Shared Memory 里，降低每个 SM 的容量和带宽压力。
- **MXFP8 / MXFP6 / MXFP4 / NVFP4**：原生支持块缩放格式，scale 在 Tensor Core 内部应用（格式对比见 3.7）。

注意消费级 Blackwell（sm_120，RTX 50 系）没有 TMEM 和 tcgen05，这些特性只在数据中心卡上有。

###### 3. B300 相比 B200 的变化

B300（Blackwell Ultra）相比 B200 的主要变化：

- **Attention 相关的 SFU 吞吐翻倍**：`exp` 等超越函数（MUFU.EX2）的吞吐约为 B200 的 2 倍，直接缓解 Softmax 的 `exp` 瓶颈，与下文 FA4 的动机一致。
- **NVFP4 稠密算力约提升 1.5 倍**。
- **显存**：HBM3e 容量提升到 288 GB。
- **取舍**：FP64 等对 AI 推理不重要的算力被大幅削减，面积让给低精度计算和 SFU。

**为什么 SFU 数量很重要**：Attention 的 `exp`、RMSNorm 的 `rsqrt`、激活函数里的超越运算都走 SFU。Tensor Core 算力一代代翻倍，而 SFU 没有同步增长，Softmax 这类非矩阵运算就成了新的瓶颈；增加 SFU 直接抬高了这部分的上限。

---

##### 四、FlashAttention 1～4 与 FA4 的 Softmax / Exp 优化

###### 1. FlashAttention 1～4 演进脉络

原理和手写代码见 1.6 Q6–Q7，推导与反向见 4.4 Q1。这里只讲演进：

- **FA1**：分块（Tiling）+ Online Softmax，不在 HBM 中物化 $N \times N$ 的注意力矩阵，额外显存从 $O(N^2)$ 降到 $O(N)$。
- **FA2**：外层循环改为遍历 Q 块（各 CTA 独立处理不同的 Q 块，并行度更高）；把除以 $l$ 推迟到最后，减少非矩阵乘 FLOPs；Warp 间按 Q 切分，减少 SMEM 同步。
- **FA3（Hopper）**：TMA、WGMMA 与 Warp Specialization 实现异步加载，GEMM 与 Softmax 流水重叠（详见 2.5 四）；支持 FP8 Attention（块级量化，加上 incoherent processing：用 Hadamard 随机正交变换打散离群值）。
- **FA4（Blackwell）**：基于 tcgen05 / TMEM，重点压低 Softmax 中 `exp` 和 rescale 的开销，让非矩阵计算不再拖慢 Tensor Core（见下文 2、3）。

###### 2. FA4 为什么要优化 Softmax / Exp？

随着 Tensor Core 矩阵乘算力呈指数级增长（尤其在 Blackwell 上），Attention 里占 FLOPs 比例很小但依赖 SFU 和指数运算的 **Softmax / `exp` 逐步暴露为瓶颈**。若 Softmax 每次迭代都严格同步更新全局最大值并逐元素调用高精度 `exp`，会导致张量核等待 SFU 或出现流水气泡，拉低整体算力利用率。

###### 3. FA4 延迟更新 Max 与 Exp 近似的大致思路

- **Exp 近似：把一部分 exp 从 SFU 挪到 FMA 单元**。SFU（MUFU.EX2）每个 SM 每周期的吞吐远低于 FMA。FA4 对一部分元素改用软件实现的 $2^x$：拆成整数部分和小数部分，$2^x = 2^{\lfloor x \rfloor} \cdot 2^{x - \lfloor x \rfloor}$，小数部分用低阶（约三次）多项式在 FMA 单元上近似，整数部分直接加到浮点数的指数位上。SFU 与 FMA 两条流水同时算 exp，总吞吐提高；在 BF16 输出精度下，多项式误差可以忽略。
- **延迟更新 Max（条件 rescale）**：传统 online softmax 每处理一个新块，只要行最大值变大，就要用 $e^{m_{\text{old}} - m_{\text{new}}}$ 重缩放整个输出累加器 $O$。FA4 只在最大值的增长超过阈值（如 $\log_2 256 = 8$）时才真正 rescale，否则继续沿用旧的最大值作为指数基准。分子 $O$ 与分母 $l$ 用的是同一个基准，最后相除时基准会抵消，结果仍然精确；阈值只是保证 $e^{s - m}$ 不会溢出。这样跳过了绝大多数 rescale，而且 rescale 交给专门的 correction warpgroup 执行，不阻塞 MMA 流水。

### 2.5 平头哥性能分析一面

#### 速记

| 问题 | 速记要点 |
|---|---|
| MoE 的通信计算 overlap 怎么做 | shared expert 计算和 dispatch 重叠；down projection 沿输出 hidden 维切块，算一块、combine 一块；粒度太细会影响 GEMM 效率 |
| 通信 kernel 用了多少 warp | 要看 NCCL 的具体 kernel 和配置，不能直接给固定值；通信与计算会竞争 SM 和带宽，要看 overlap 后的整体耗时 |
| 没开 DP，为什么 EP 还需要传 token | 前面开了 CP，每张卡持有的 token 不同；token 选中的专家在远端，就需要 dispatch，与是否开 DP 无关 |
| FA3 为什么能把 GEMM 和 Softmax overlap | Hopper 的 WGMMA 是异步的，发起后可以继续做独立工作；配合 TMA、warp specialization，以及 warpgroup 间 / 组内流水，减少 Tensor Core 等待 |
| Elementwise 和 GEMM 的优化重点有什么不同 | Elementwise：合并访存、减少中间结果读写，是否用 shared memory 看复用和重排需求；GEMM：tiling 提高复用，pipeline 隐藏搬运延迟，让 Tensor Core 持续有数据可算 |
| 手撕 | shared memory 矩阵转置，用 swizzle 或 padding 避免 bank conflict |

#### 详解

##### 一、MoE 通信计算 Overlap 怎么做？

MoE 的主要集合通信开销来自 Dispatch（将 Token 分发到目标 Expert 所在 Rank） 和 Combine（将 Expert 输出聚合回原 Token 所在 Rank）。做 Overlap 的核心思路是：在不挤爆 SM 算力与互联带宽的前提下，让通信传输与独立/可拆分的计算在不同流或流水阶段并行推进。

- Shared Expert 与 Dispatch 重叠：Shared Expert 不依赖路由选择，所有 Token 都会经过它。因此可在发起 Routed Expert 的 Dispatch 通信的同时，让本地计算资源执行 Shared Expert 的前向计算，用计算时间掩盖部分 Dispatch 延迟。
- Down Projection 切块 + 分段 Combine：Expert 的 Down Projection 沿输出 hidden 维度切分成多个块（Chunk）。每算完一块 Down Projection，就立即触发该块的 Combine 通信，后续块的计算与前面块的通信流水重叠。
  - 切块粒度的权衡：切得过细会导致单块矩阵维度变小、GEMM 算力利用率（MFU）下降，且通信小包/启动次数增多；切得过粗则 Overlap 窗口变小，隐藏延迟的能力减弱。实际需在 GEMM 效率和通信掩盖度之间找折中。

##### 二、通信 Kernel 用了多少 Warp？以及资源竞争与评估

- Warp 数量不固定：通信 Kernel（如 NCCL 或自定义集合通信 Kernel）占用的 CTA 与 Warp 数量取决于具体通信原语与算法、消息大小、拓扑结构以及通道/线程配置，不能给出单一固定值。
- SM 与带宽竞争：通信 Kernel 同样占用 SM 资源（尤其在多流并发、Kernel 驱动通信或主机/设备侧协同调度时），同时还会争抢 HBM 读写带宽与卡间/节点间互联带宽（NVLink / PCIe / RDMA）。
- 评估标准：不能只看通信 Kernel 单独跑得快不快，也不能只看计算 Kernel 单独的耗时，必须以 Overlap 后整段区间（从起始到全部完成）的 Wall-clock 总耗时 作为最终判定依据。

##### 三、没开 DP，为什么 EP 还需要传 Token？

EP（Expert Parallelism，专家并行）是否需要传 Token，取决于“当前 Rank 持有的 Token”与“这些 Token 路由到的 Expert 所在 Rank”是否一致，与是否开启 DP（Data Parallelism）没有必然绑定关系。

- 开启了 CP（Context Parallelism）或序列切分时：即使没有开显式的 DP，每张卡上持有的也是不同的序列分片（不同的 Token 集合）。
- 路由跨卡命中：某个 Token 经 Router 选中的 Top-K Expert 若不在当前 Rank，而是在其他 Rank 上，就必须通过 Dispatch 把该 Token（及对应路由权重/元数据）发送到目标 Expert 所在的 Rank 计算，再通过 Combine 把结果传回。因此只要存在跨 Rank 的 Token-to-Expert 映射，就需要传 Token。

##### 四、FA3 为什么能把 GEMM 和 Softmax Overlap？

FlashAttention-3（FA3）针对 Hopper（sm_90）架构的特性，把矩阵乘（GEMM）与非矩阵乘的 Softmax 统计/缩放拆解并流水化：

- WGMMA 异步执行：Hopper 的 wgmma.mma_async 是异步矩阵乘指令，Warpgroup 发起指令后即可继续推进其他不依赖当前未完成结果的指令或同步逻辑，不会把整个线程死锁在单条乘加指令上。
- TMA + Warp Specialization + 流水调度：
  - TMA 负责硬件级异步搬运 $Q, K, V$ 分块，释放线程做地址算术与控制逻辑。
  - Warp Specialization 将不同 Warp/Warpgroup 划分为 Producer（搬运数据）与 Consumer（执行 WGMMA 与 Softmax 更新），配合 mbarrier 同步。
  - 通过 Warpgroup 间流水（Ping-Pong / 双 Warpgroup 交替算当前块与上一块的 Softmax/PV） 以及 Warpgroup 内部阶段重叠，让 Tensor Core 尽可能保持满载，减少等待 Softmax 统计与 exp 缩放的停顿。

##### 五、Elementwise 和 GEMM 的优化重点有什么不同？

两者的计算访存比处于两个极端，调优重心截然不同（用 NCU 分别看哪些指标见 6.12）：

| 维度 | Elementwise 算子 | GEMM 算子 |
|---|---|---|
| 瓶颈类型 | 典型 memory-bound（计算密度极低，以访存为主） | 大矩阵偏 compute-bound，小 M 偏 memory-bound |
| 核心优化重点 | 合并访存、向量化读写、通过算子融合减少中间结果读写 | 多级 tiling 提高数据复用、software pipeline 隐藏访存延迟、喂饱 Tensor Core |
| Shared Memory 使用 | 按需：有跨线程归约 / 重排，或需要转置来换取合并访存时才用；纯逐元素读写直接走寄存器 | 核心组件：承载分块 tile 的复用和异步预取缓冲，配合 swizzle 规避 bank conflict |

##### 六、手撕：Shared Memory 矩阵转置（XOR Swizzle 避免 Bank Conflict）

以 rows × cols 的 float 矩阵转置为例，Tile 为 32 × 32，每行 32 个 float 正好对应 32 个 Bank（Bank 的基础知识见 2.4 二面）。

如果直接用 `__shared__ float tile[32][32]`：

- **写入**：同一 Warp 的线程写同一行的相邻列 `tile[r][c]`，地址连续，落在 Bank 0～31，无冲突。
- **转置读出**：同一 Warp 的线程读同一列的不同行 `tile[c][r]`。元素 $(r, c)$ 的 bank 为 $(32r + c) \bmod 32 = c$，32 个线程全部落在同一个 Bank，是 32-way 冲突。

下面用 XOR Swizzle（物理列 = 逻辑列 ^ 行号）实现，不需要 Padding：

```cuda
#include <cuda_runtime.h>

constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;   // block = 32 x 8 = 256 线程，每个线程处理 4 个元素

// A: [rows, cols] 行主序  →  B: [cols, rows] 行主序
__global__ void transpose_swizzle(const float* __restrict__ A, float* __restrict__ B,
                                  int rows, int cols) {
    __shared__ float tile[TILE][TILE];          // 不加 padding，用 XOR swizzle 打散 bank
    int bx = blockIdx.x * TILE, by = blockIdx.y * TILE;
    int tx = threadIdx.x, ty = threadIdx.y;

    // 1) 按行合并读 A：逻辑位置 (r, c) 存到物理位置 tile[r][c ^ r]
    for (int k = 0; k < TILE; k += BLOCK_ROWS) {
        int r = ty + k, gr = by + r, gc = bx + tx;
        if (gr < rows && gc < cols)
            tile[r][tx ^ r] = A[(size_t)gr * cols + gc];
    }
    __syncthreads();

    // 2) 按行合并写 B：B[bx + c][by + tx] = A[by + tx][bx + c] = 逻辑位置 (tx, c)
    for (int k = 0; k < TILE; k += BLOCK_ROWS) {
        int c = ty + k, gr = bx + c, gc = by + tx;
        if (gr < cols && gc < rows)
            B[(size_t)gr * rows + gc] = tile[tx][c ^ tx];
    }
}

void launch_transpose(const float* dA, float* dB, int rows, int cols, cudaStream_t s = 0) {
    dim3 block(TILE, BLOCK_ROWS);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_swizzle<<<grid, block, 0, s>>>(dA, dB, rows, cols);
}
```

**为什么无冲突**：同一个 warp 的 32 个线程 `ty` 相同、`tx = 0..31`。写入访问 `tile[r][tx ^ r]`，读出访问 `tile[tx][c ^ tx]`，每行恰好 32 个 float，所以 bank 号分别是 `tx ^ r` 和 `c ^ tx`。对固定的 `r` 或 `c`，`f(tx) = tx ^ const` 是 {0..31} 上的双射，32 个线程正好落在 32 个不同的 bank。

**Padding 写法**：声明为 `tile[32][33]`，元素 `(r, c)` 的 bank 为 `(33r + c) % 32 = (r + c) % 32`，同一列不同行自然错开。代价是每行浪费 1 个 float，且行首地址不再 16 字节对齐，不便做向量化读写。

朴素写法、padding 写法的代码，以及三种写法在 RTX 5090 上的实测带宽对比见 9.5。

### 2.6 字节跳动 AI Infra 二面

#### 速记

| 问题 | 速记要点 |
|---|---|
| TMA 是什么，和 cp.async 有什么区别 | TMA 是 GMEM↔SMEM 异步批量搬运的硬件单元：descriptor 描述多维 tile，单线程发起，硬件处理地址、OOB 和 swizzle，配合 mbarrier 更好实现异步；cp.async 由多个线程发起，单条指令最多搬 16 字节，消费前需要协作同步 |
| mbarrier 怎样初始化、通知和等待 | 在 shared memory 中初始化 arrival count；TMA 用 expect_tx 指定字节数，完成时硬件 arrive；消费者按 phase / parity 等待，复用 stage 时要翻转 phase |
| stream 一定并发吗；occupancy 与性能的关系 | 提交到不同 stream 不等于一定并行，受依赖和资源限制，优先级也不保证即时抢占。occupancy 分理论和实际：理论值受寄存器、shared memory、线程数和 block 数限制，等于驻留 warp 数除以单个 SM 支持的最大驻留 warp 数；实际看 SM 利用率，主要受 tail effect 影响 |
| bank conflict 怎么分析 | shared memory 有 32 个 bank；一个 warp 中不同线程访问同一 bank 的不同地址，会让一次 wavefront 变成多次。连续的 64-bit 访问会分成多个 phase，只要能打满 bank 的 128B 带宽就不算冲突。判据：实际 wavefront 数是否等于理论最少值 |
| 大融合 kernel 为什么最后可能拆开 | 融合减少写回和 launch，但增加寄存器、同步与分支复杂度；拆开可以降低寄存器压力，也能让不同 stream 的独立工作并行 |
| Transformer 的计算量怎样手推，长序列瓶颈怎样变 | QKV、输出投影和 MLP 主要是 GEMM，单个线性投影的 FLOPs 约为 2 × B × S × C_in × C_out；Attention 的 QK 与 PV 各约 2·B·h·S²·d |
| 现场题 | N 个连续任务分给 M 张相同的卡，每张至少一个任务，最小化最大完成时间：二分最大完成时间 T，按累计耗时贪心分组，所需卡数不超过 M 即可行 |

#### 详解

##### 一、TMA 是什么？与 cp.async 有什么区别？

TMA（Tensor Memory Accelerator） 是 Hopper 及后续架构引入的硬件级张量数据搬运引擎，负责在 Global Memory（GMEM）与 Shared Memory（SMEM）之间异步批量搬运多维 Tile。

- 发起与控制方式：
  - TMA：通过 Tensor Map Descriptor 描述张量维度、步长、块大小、OOB（越界补零）与 Swizzle 模式，通常由单个线程（如选举出的 Leader 线程）发起搬运指令，地址计算与边界处理由硬件状态机完成，几乎不消耗通用寄存器与地址算术指令。
  - cp.async：由多个线程协作或各自计算地址并批量发射，单线程单条指令搬运字节数上限小（常见最大 16 字节 / float4），地址与越界边界主要由软件/线程侧控制。
- 同步与流水机制：
  - TMA：天然契合 mbarrier + transaction byte count（expect_tx），硬件在整块字节传输完成后自动记录到达字节数，实现轻量、解耦的 Producer-Consumer 异步流水。
  - cp.async：常见按 cp.async.commit_group 与 cp.async.wait_group 等分组/协作同步方式等待搬运完成，在深流水与多角色 Warp Specialization 下不如 TMA + mbarrier 灵活。
- 怎么选：
  - 选 TMA：规则的多维 Tile（标准 GEMM、Conv、规则的 Attention 分块），有明确的坐标、步长和 Swizzle 布局。地址计算交给硬件，省线程指令和寄存器，吞吐更高；还能配合 Cluster 做 Multicast。
  - 选 cp.async：不规则或间接寻址的访存（Gather / Scatter、变长或非对齐的索引、自定义稀疏格式），由线程自己算地址和拷贝粒度，灵活性更高，能表达 TMA 描述符描述不了的模式。

##### 二、mbarrier 怎样初始化、通知和等待？

mbarrier 是位于 Shared Memory 中的硬件异步屏障，核心通过 Arrival Count（到达计数）、Expected Transaction Bytes（期望传输字节数） 和 Phase / Parity（相位/奇偶位） 管理多轮循环复用：

1. 初始化（Initialization）：
   - 在 Shared Memory 中分配屏障变量，通常由单线程调用初始化原语设定 arrival count（表示需要多少次 arrive 事件才算本轮完成）。
   - 若用于 TMA 批量搬运，还会通过 expect_tx 声明本轮期望硬件传输的总字节数（例如某个 Tile 的字节大小）。
2. 通知（Arrive / Transaction Complete）：
   - 线程侧调用 arrive 表示完成本线程的到达计数；
   - TMA 搬运在字节全部写入 SMEM 后，由硬件自动向 mbarrier 累加完成字节数，当 arrival count 与期望字节数均满足 时，屏障本轮触发完成并推进状态。
3. 等待与 Phase 翻转（Wait & Phase Flip）：
   - 消费者（如计算 Warp / Warpgroup）传入当前期望的 phase（或 parity 位） 执行等待，直到该 phase 对应的搬运/到达事件全部完成。
   - 复用 Stage 必须翻转 Phase：Ring Buffer / Pipeline 槽位循环复用时，每次经过一个完整周期，phase（0 与 1 交替，或单调递增相位）会翻转，消费者必须用新的 phase 去等下一轮数据，否则会误判为上一轮已完成的状态。

##### 三、Stream 一定并发吗？Occupancy 与性能关系？

###### 1. Stream 并发并非必然

提交到不同 CUDA Stream 的 Kernel 不一定真正并行执行，主要受两类因素限制：

- 硬件资源与调度限制：SM 数量、寄存器/SMEM 容量、显存带宽、通信引擎通道有限；若前一个 Kernel 已经占满 SM 或吃满带宽，后一个 Stream 的 Kernel 只能排队或分时复用，无法同时跑满。
- 依赖与优先级语义：隐式/显式事件依赖、默认流（Legacy Default Stream）的同步语义会阻塞执行；Stream Priority 只是调度提示（Hint），并不保证对正在运行的 Kernel 做立即硬件抢占。Stream、Event 和 CUDA Graph 的基础见 8.5。

###### 2. Occupancy 与性能关系

- 理论 Occupancy vs. 实际执行：
  - 理论 Occupancy：受单 SM 最大线程数/Warp 数、单 SM 最大 Block 数、单 Block 寄存器用量、单 Block Shared Memory 用量四项硬约束取最小值；计算公式为：

$$\text{Theoretical Occupancy} = \frac{\text{单个 SM 驻留的 Warp 数}}{\text{该架构单个 SM 支持的最大驻留 Warp 数}}$$

  - 实际 SM 利用率与 Tail Effect：即便理论 Occupancy 很高，实际端到端利用率还取决于 Grid 规模与 Tail Effect（尾效应）——例如总 Block 数不是 SM 数的整数倍，最后一波只有少数 Block 挂在部分 SM 上空转，就会拉低实际 SM 占用与吞吐。
- 高 Occupancy 不等于最高性能：有时为了冲高 Occupancy 而压低单线程寄存器或缩小 Tile，反而会导致寄存器溢出、Tile 数据复用率下降或访存合并变差；现代高性能 Kernel 常在足够隐藏延迟的 Occupancy 与 更大的 Tile/寄存器复用 之间取平衡。

##### 四、Bank Conflict 怎么分析？

Bank 的组织和冲突条件见 2.4 二面。这里的重点是**判据**：比较一条 shared memory 指令"理论最少需要的 wavefront 数"和"实际发生的 wavefront 数"（Nsight Compute 里的 shared wavefronts），两者相等就没有冲突。

- **理论最少值怎么算**：Bank 每拍总共提供 128 字节。一个 warp 访问 32 × 4 = 128 字节时最少 1 个 wavefront；64 位访问共 256 字节，最少 2 个（按半个 warp 分 phase）；128 位访问共 512 字节，最少 4 个（按 8 个线程一组分 phase）。
- **常见误区**：64 / 128 位访存本来就要多个 phase，wavefront 数大于 1 不等于有冲突。只有实际值超过理论最少值，多出的部分才是 Bank Conflict 造成的，这时再用 Padding 或 Swizzle 打散。

##### 五、大融合 Kernel 为什么最后可能拆开？

融合省掉了中间结果的写回和多次 launch，但过度融合会带来寄存器压力（Occupancy 下降、甚至溢出）、同步与分支变复杂、丢失 stream 并行和通信重叠的机会，这时拆开反而更快。详见 1.1 Q3 第四部分。

回答时最好举一个实际例子：融合后用 Nsight Compute 看到寄存器数和 Occupancy 的变化、出现了 `LDL` / `STL`，拆开后端到端时间反而下降。

##### 六、Transformer 计算量手推与长序列瓶颈演变

假设 Batch Size 为 $B$，序列长度为 $S$，隐藏维度为 $D$（或 $C_{\text{in}}, C_{\text{out}}$），注意力头数为 $H$，单头维度为 $d$（通常 $D = H \times d$），MLP 中间维度常见 $D_{\text{ff}}$（如 $4D$ 或 SwiGLU 对应的 $8/3 D$ 乘以 3 个投影）：

###### 1. 计算量手推（FLOPs，按 1 次乘加 = 2 FLOPs 估算）

- 线性投影层（Q/K/V 投影、输出投影 $O_{\text{proj}}$、MLP 各 Linear）：单个矩阵乘 $(B \cdot S, C_{\text{in}}) \times (C_{\text{in}}, C_{\text{out}})$ 约为：

$$\text{FLOPs}_{\text{linear}} \approx 2 \times B \times S \times C_{\text{in}} \times C_{\text{out}}$$

（QKV 三路合计约 $2 B S D \cdot 3D = 6 B S D^2$，$O_{\text{proj}}$ 约 $2 B S D^2$，标准 2 层 MLP 约 $2 B S (D \cdot 4D + 4D \cdot D) = 16 B S D^2$。）

- Attention 核心矩阵乘（$QK^T$ 与 $PV$）：
  - $Q K^T$：每头 $(S, d) \times (d, S)$，共 $B \cdot H$ 个头，计算量约为 $2 \times B \times H \times S^2 \times d$；
  - $P V$：每头 $(S, S) \times (S, d)$，共 $B \cdot H$ 个头，计算量约为 $2 \times B \times H \times S^2 \times d$；
  - 两项合计约为：

$$\text{FLOPs}_{\text{attn}} \approx 2 B H S^2 d + 2 B H S^2 d = 4 B H S^2 d$$

（由于 $H \cdot d = D$，也可写为 $4 B S^2 D$；因果 mask 下有一半是无效计算，FlashAttention 会跳过被完全 mask 的块，实际约为 $2 B S^2 D$。）

###### 2. 长序列（$S$ 增大）时瓶颈如何变化？

- 计算量占比转移：线性层计算量随序列长度呈 $O(S)$ 线性增长，而 Attention 的 $QK^T$ 与 $PV$ 计算量随序列长度呈 $O(S^2)$ 平方增长。当 $S$ 足够长时，Attention 计算量会从次要部分反超成为主要计算负担。按上面的标准 MLP 估算，线性层每层约 $24 B S D^2$，与 $4 B S^2 D$ 相等时 $S = 6D$，例如 $D = 4096$ 时约为 24K token。
- 显存与访存瓶颈同步放大：KV Cache 显存占用随上下文长度线性膨胀（并发高时极易触发显存容量墙或 KV 读写带宽墙）；若未做分块融合（如 FlashAttention），中间 $S \times S$ 注意力矩阵的读写也会迅速打爆显存带宽。

##### 七、现场算法题：连续任务分配与最小化最大完成时间

- **题目**：给定 $N$ 个连续任务的耗时 `tasks[0..N-1]`（非负），分给 $M$ 张相同的卡，每张卡分到一段连续任务且至少一个，求最大完成时间（makespan）的最小值。
- **思路：二分答案 + 贪心校验**。
  - **单调性**：上限 $T$ 可行，则任何更大的上限也可行，所以在 `[max(tasks), sum(tasks)]` 上二分 $T$。
  - **贪心校验 `can_finish(T)`**：从左到右扫描，累计当前卡的耗时；加上下一个任务会超过 $T$ 时就换下一张卡。扫描结束时用到的卡数不超过 $M$ 即可行。
  - **为什么"每张至少一个"不影响答案**：只要 $N \ge M$，用到的卡少于 $M$ 时，可以从已有的段里拆出单个任务分给空卡，最大值不会变大。

```cpp
#include <algorithm>
#include <numeric>
#include <vector>

bool can_finish(const std::vector<long long>& tasks, int M, long long max_time) {
    int cards_used = 1;
    long long cur_sum = 0;

    for (long long t : tasks) {
        if (t > max_time) {
            return false;
        }
        if (cur_sum + t > max_time) {
            ++cards_used;
            cur_sum = t;
        } else {
            cur_sum += t;
        }
    }
    return cards_used <= M;
}

long long min_max_completion_time(const std::vector<long long>& tasks, int M) {
    if (tasks.empty() || M <= 0 || static_cast<int>(tasks.size()) < M) {
        return -1; // 任务数少于卡数时，无法保证每张卡至少一个任务
    }

    long long low = *std::max_element(tasks.begin(), tasks.end());
    long long high = std::accumulate(tasks.begin(), tasks.end(), 0LL);
    long long ans = high;

    while (low <= high) {
        long long mid = low + (high - low) / 2;
        if (can_finish(tasks, M, mid)) {
            ans = mid;
            high = mid - 1;
        } else {
            low = mid + 1;
        }
    }
    return ans;
}
```

- 复杂度：时间复杂度 $O(N \log(\sum t_i))$，空间复杂度 $O(1)$。

## 第 3 章 大模型推理系统

### 3.1 NVIDIA AI Infra 一面

#### 面试题

1. 自我介绍
2. 介绍一下Transformer
3. Transformer 归一化放在哪？其它地方呢？
4. KV Cache不影响计算正确性吗？怎么优化？
5. Transformer的因果掩码，具体数学怎么做的，有没有变QK？
6. transformer的其他部分的Token，会受到未来 token 的影响吗？
7. vLLM的底层原理，怎么把多个请求合并一个Batch？
8. 解释一下Python asyncio
9. 解释一下GIL
10. 既然GIL已经上了锁，为什么asyncio还要Lock？
11. 介绍一下装饰器
12. 介绍一下装饰器内部实现
13. coding：手撕pytorch逐通道直方图，不能用for循环
14. 反问：NV 面试需要什么能力，我不太会 Infra？回答：不需要精通，主要结合经历、基础和 coding 看综合能力

#### 参考答案

##### 1. 自我介绍（面试通用框架与示例）

本节是自我介绍的主讲位置，其他场次的自我介绍都按这个结构准备。重点讲清背景、技术栈、核心项目与量化成果、匹配岗位的动机，控制在 1～2 分钟内，突出可落地的工程指标。

- 结构建议：
  1. 一句话定位：学历背景 + 核心方向（如 AI 系统 / 推理加速 / GPU 算子）。
  2. 核心经历与亮点：挑 1～2 个最贴合岗位的项目，讲清遇到的瓶颈、采用的方案、实测收益（带测试口径）。
  3. 收尾衔接：为什么看重这个岗位或团队。
- 示例模板（方括号处换成自己的信息）：

> 面试官您好，我是 [姓名]，[学历与学校]，目前在 [公司 / 城市] 从事 AI 架构与机器学习系统工程相关工作。我主要聚焦 GPU 算子优化、大模型推理加速与底层性能分析，熟悉 CUDA、Triton、PTX / SASS 以及 Nsight Compute 等工具链，也做过推理引擎调度、量化与基准测试相关工作。比如在 [项目] 中，我发现 [瓶颈]，通过 [方案] 把 [指标] 从 [A] 优化到 [B]（[硬件、batch、测试口径]）。今天很高兴能和您交流，希望能结合我的系统与算子经验为团队带来实际提升。

##### 2. 介绍一下 Transformer

Transformer 是基于 Self-Attention（自注意力机制） 的序列建模架构，摆脱了 RNN 的逐步串行依赖，具备高度并行计算能力与长距离依赖建模能力。

- 核心组件：
  1. Input Embedding + Positional Encoding / RoPE：将 Token 映射为向量，并注入位置信息（现代 LLM 广泛使用 RoPE 旋转位置编码）。
  2. Multi-Head Self-Attention（多头自注意力）：输入经线性投影得到 $Q, K, V$，按多头切分后计算注意力权重 $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$，拼接后经输出投影。
  3. Feed-Forward Network（FFN / MLP）：逐 Token 的两层或门控（如 SwiGLU）前馈网络，负责特征变换与知识存储。
  4. Residual Connection + Normalization：残差连接缓解深层梯度退化，配合归一化稳定训练与前向数值范围。
- 形态演变：原始 Encoder-Decoder 用于机器翻译；如今 Decoder-only 成为大语言模型主流（自回归生成）；Encoder 仍常见于检索/表征模型。

##### 3. Transformer 归一化放在哪？其它地方呢？

- 主要位置（Decoder Block 内）：
  - Pre-Norm（现代 LLM 主流）：放在 Attention 之前 和 FFN 之前（残差分支外侧），即 x = x + Attn(Norm(x))、x = x + MLP(Norm(x))，梯度传播更稳、训练更易收敛。
  - Post-Norm（原始 Transformer）：放在残差相加之后，即 x = Norm(x + Attn(x))，深层训练更容易梯度爆炸/消失。
- 其他常见位置：
  - Final Norm（输出层前）：最后一个 Decoder Block 之后、LM Head 投影之前，常加一次 RMSNorm 或 LayerNorm。
  - QK-Norm：在计算 $Q K^T$ 之前对 $Q$ 和 $K$ 分别做归一化，抑制高维注意力 logits 过大导致的训练不稳定或溢出。
  - Embedding 后 / MoE 路由前后：部分模型会在词嵌入后或特定分支前做归一化以对齐尺度。

##### 4. KV Cache 不影响计算正确性吗？怎么优化？

**为什么不影响计算正确性？**

在因果自注意力（Causal Self-Attention）中，位置 $t$ 的 Token 只能关注 $\le t$ 的历史 Token。自回归解码时，第 $t$ 步新生成的 Token 不会改变前面 $1 \dots t-1$ 个 Token 对应的 $K_{1:t-1}, V_{1:t-1}$ 向量。因此将历史 $K, V$ 缓存下来直接复用，与每步重新算一遍历史 $K, V$ 在数学上是等价的（仅在极少数低精度累加顺序变化时可能存在微小的浮点舍入差异）。

**怎么优化 KV Cache？** 三个方向，完整清单见 4.3：

1. 结构上减量：GQA / MQA、MLA，减少每个 token 要缓存的 KV（对比见 4.4 Q3）。
2. 管理与复用：PagedAttention 分页消除碎片；Prefix Caching 复用共享前缀。
3. 压缩：KV 量化（FP8 / INT8 / INT4）、滑动窗口与 token 驱逐。

##### 5. Transformer 的因果掩码，具体数学怎么做的，有没有变 $QK$？

- 数学做法：在计算注意力分数矩阵 $S = \frac{QK^T}{\sqrt{d_k}}$ 之后、Softmax 之前，对所有未来位置（即查询位置 $i <$ 键位置 $j$ 的 $(i, j)$ 位置）加上一个极小的负数（如 $-\infty$ 或 -1e9）：

$$A_{ij} = \text{softmax}_j\left(\frac{Q_i K_j^T}{\sqrt{d_k}} + M_{ij}\right), \quad M_{ij} = \begin{cases} 0, & i \ge j \\ -\infty, & i < j \end{cases}$$

由于 $e^{-\infty} = 0$，经过 Softmax 后未来位置的注意力权重严格为 0，从而屏蔽未来信息。

- 有没有变 $QK$？：标准因果掩码没有修改 $Q$ 和 $K$ 的投影权重或点积公式本身，它是加在 logits 得分矩阵上的掩码（FlashAttention 等分块实现中也会在块内按因果索引跳过或掩码未来位置，本质等价）。

##### 6. Transformer 其他部分的 Token，会受到未来 Token 的影响吗？

- 因果自注意力（Causal Self-Attention）：不会，受因果掩码严格限制，当前位置只能看到 $\le$ 当前位置的 Token。
- 逐位置前馈网络（FFN / MLP）、Norm、残差与 Embedding：不会，这些操作对序列中每个 Token 位置独立执行，不跨位置交互。
- 双向注意力 / Encoder / 跨注意力（Cross-Attention）：会。如果是双向注意力（如 BERT 类 Encoder），每个 Token 都能看到整句上下文，未来 Token 会影响当前表征；Decoder 的 Cross-Attention 关注的是 Encoder 侧上下文，而非解码器自身的未来生成 Token。

##### 7. vLLM 的底层原理，怎么把多个请求合并一个 Batch？

**底层核心原理**

- PagedAttention：借鉴操作系统虚拟内存分页机制，把连续的逻辑 KV Cache 切分成固定大小的 KV Block，通过 Block Table（页表） 映射到 GPU 显存中的物理 Block 池，避免传统连续预分配带来的严重显存碎片与浪费，提升并发容量。
- Continuous Batching（连续批处理 / Iteration-level Scheduling）：以单个解码迭代步为调度粒度，请求一旦完成生成立即释放槽位与 KV Block，新请求可随时加入下一轮 Batch，提高 GPU 算力与显存利用率。

**怎么把多个请求合并成一个 Batch？**

1. 调度器选请求：根据可用 KV Block 数量、最大 Token 数预算和抢占/等待策略，挑选一批处于 Prefill 或 Decode 状态的请求（常见混合或分阶段调度）。
2. 扁平化与元数据打包：将不同长度请求的 Token 拼成一维/二维扁平输入，维护 cu_seqlens（累计序列长度）、slot_mapping（每个 Token 对应的物理 KV 槽位）以及 block_tables（每条序列的页表映射）。
3. Kernel 统一执行：Attention 与 GEMM Kernel 根据 slot_mapping / block_tables 和序列长度元数据，在单次或少量 Kernel 调用中并行完成多条变长请求的计算与 KV 读写。

##### 8. 解释一下 Python asyncio

asyncio 是 Python 标准库中的单线程异步 I/O 框架，核心机制是 事件循环（Event Loop）+ 协程（async def / await）。

- 当协程遇到 I/O 等待（如网络请求、磁盘读写、定时器）时，通过 await 主动让出控制权，事件循环切去执行其他就绪协程；等 I/O 完成后再唤醒原协程继续执行。
- 它适合 高并发 I/O 密集型 场景，避免了大量操作系统线程带来的内存开销与频繁上下文切换；但它不能绕过 CPU 密集型阻塞——如果协程里跑死循环或重计算且不让出，整个事件循环都会被卡住。

##### 9. 解释一下 GIL

GIL（Global Interpreter Lock，全局解释器锁） 是 CPython 解释器中的一把互斥锁，规定同一时刻只有一个线程能执行 Python 字节码。

- 早期设计是为了简化 CPython 内存管理（如引用计数的线程安全）与 C 扩展集成。
- 影响：在多线程跑纯 Python CPU 密集型任务时，多个线程无法真正并行利用多核 CPU；但对于 I/O 密集型任务，线程在等待 I/O 时会释放 GIL，其他线程仍可运行；对于 CPU 密集型任务，通常改用多进程（multiprocessing）或把重计算下沉到 C/C++/CUDA 扩展（释放 GIL 后执行）。

Python 的其他常考点（对象模型、深浅拷贝、垃圾回收、多进程与 CUDA）见 10.1。

##### 10. 既然 GIL 已经上了锁，为什么 asyncio 还要 Lock？

GIL 保护的是 CPython 解释器内部状态与单条字节码执行的原子性，不是业务/应用层共享状态的并发控制锁，原因有两点：

1. 复合操作不是单条原子字节码：比如 balance = balance - 100 涉及读变量、减法、写回等多步；在 asyncio 中，一旦中间出现 await（哪怕只是切出执行权），另一个协程就可能趁机修改同一份共享状态，导致竞态条件（Race Condition）。
2. 业务临界区需要互斥：例如多个协程操作同一份共享缓存、文件/连接状态或业务配额时，需要用 asyncio.Lock 保证“整段临界区逻辑”在 await 期间不被其他协程交错破坏（注意 asyncio.Lock 是协程协作锁，不会阻塞整个线程或事件循环）。

##### 11. 介绍一下装饰器

装饰器（Decorator） 是 Python 中一种高阶函数或可调用对象语法（@decorator），用于在不修改原函数/类源码的前提下，动态增强或包装其行为。

- 常见用途包括：打点计时、日志记录、权限/参数校验、缓存/重试、注册路由或算子/组件等。
- 语法糖 @dec 本质是把被装饰对象传给 dec，再用返回值替换原名字（如 def foo(): ... 加 @dec 等价于 foo = dec(foo)）。

##### 12. 介绍一下装饰器内部实现

装饰器本质上是闭包（Closure）+ 函数对象替换，带参装饰器则多一层工厂函数：

1. 无参装饰器（三层嵌套典型写法）：
   - 外层 decorator(func) 接收被装饰函数；
   - 内层 wrapper(*args, **kwargs) 接收调用参数，在调用 func(*args, **kwargs) 前后执行附加逻辑并返回结果；
   - 使用 @functools.wraps(func) 把原函数的 __name__、__doc__、签名等元数据拷贝到 wrapper 上，防止自省/调试信息丢失。
2. 带参装饰器：多一层 decorator_with_args(arg) 先接收配置参数，返回真正的 decorator(func)。
3. 类装饰器：实现 __init__(self, func) 和 __call__(self, *args, **kwargs)，用类实例替代原函数，适合需要维护状态（如调用计数、缓存字典）的场景。

##### 13. Coding：手撕 PyTorch 逐通道直方图，不能用 for 循环

假设输入张量形状为 [C, H, W]（或任意张量按通道维 dim=0 / 展平为 [C, N]），要对每个通道在区间 [min_val, max_val] 内统计 num_bins 个分箱的频数，且全程不使用 Python for 循环。

核心思路是把每个元素线性映射到箱索引 bin_idx（截断到 [0, num_bins - 1]），再通过一维偏移编码（channel_idx * num_bins + bin_idx）把逐通道分箱合并到同一张一维张量上，用向量化的 torch.bincount 一次性统计，最后 view(C, num_bins) 还原。

```python
import torch

def channel_histogram_no_loop(
    x: torch.Tensor,
    num_bins: int,
    min_val: float | None = None,
    max_val: float | None = None,
) -> torch.Tensor:
    """
    计算逐通道直方图（无 Python for 循环）。
    参数:
        x: 形状为 [C, ...] 的张量（第 0 维为通道维 C）
        num_bins: 直方图分箱数（正整数）
        min_val: 统计下界；若为 None，则自动使用 x 的最小值
        max_val: 统计上界；若为 None，则自动使用 x 的最大值
    返回:
        形状为 [C, num_bins] 的 int64 频数张量
    """
    assert x.ndim >= 1 and x.shape[0] > 0, "x 至少需要包含通道维度 C > 0"
    assert num_bins > 0, "num_bins 必须大于 0"

    c = x.shape[0]
    # 展平为 [C, N]，N 为单通道元素数
    x_flat = x.reshape(c, -1)
    n = x_flat.shape[1]

    if n == 0:
        return torch.zeros((c, num_bins), dtype=torch.int64, device=x.device)

    low = x_flat.min().item() if min_val is None else float(min_val)
    high = x_flat.max().item() if max_val is None else float(max_val)

    # 边界情况：上下界相等时，所有元素归入第 0 个 bin
    if high <= low:
        bin_idx = torch.zeros_like(x_flat, dtype=torch.int64)
    else:
        # 归一化到 [0, 1) 并映射到 [0, num_bins - 1]
        norm = (x_flat - low) / (high - low)
        bin_idx = torch.floor(norm * num_bins).to(torch.int64)
        bin_idx = bin_idx.clamp(min=0, max=num_bins - 1)

    # 构造通道索引 [C, 1] 广播到 [C, N]，映射为全局一维索引 [0, C * num_bins - 1]
    channel_offsets = (torch.arange(c, device=x.device, dtype=torch.int64) * num_bins).unsqueeze(1)
    flat_indices = (channel_offsets + bin_idx).reshape(-1)

    counts = torch.bincount(flat_indices, minlength=c * num_bins)
    return counts.reshape(c, num_bins)

# --- 简单自测 ---
if __name__ == "__main__":
    torch.manual_seed(0)
    feat = torch.randn(4, 8, 8)
    hist = channel_histogram_no_loop(feat, num_bins=10, min_val=-2.0, max_val=2.0)
    print("hist shape:", hist.shape)  # torch.Size([4, 10])
    print("per-channel counts:", hist.sum(dim=1))  # 每个通道元素总数均为 64
```

> 说明：上例所有通道共用一个统计区间（`min_val` / `max_val` 为全局值），区间外的元素会被 clamp 进首尾两个 bin。若要与 `torch.histc` 一致（忽略区间外的元素），可先计算 `mask = (x_flat >= low) & (x_flat <= high)`，再对 `flat_indices[mask.reshape(-1)]` 做 `bincount`。

### 3.2 字节跳动社招 AI Infra 一面

> 部门：Data 广告交易部门，做大模型 Infra。原作者本以为挂了，结果通过；HR 特别强调下一面之前要多刷题。

#### 面试题

1. 自我介绍
2. SGLang 的 PD 分离场景下，一个请求是怎么跑的
3. Router 做了什么工作
4. PD 分离的 KV 是怎么传输的
5. 常用的并行策略有哪些
6. 工作中优化的模型，P 和 D 通常用哪些并行策略
7. 怎么获得合适的 PD 配比
8. 投机解码的具体实现过程
9. 优化中遇到的问题怎么分析解决
10. 讲述某国产卡的架构
11. 做算子优化怎么分析
12. 讲讲 FlashAttention，它的优势有哪些
13. MLA 的 Prefill 和 Decode 计算流程一样吗
14. MLA 的矩阵吸收原理
15. 手撕：二叉树的之字形遍历

> 原作者总结：项目拷打基本没问题，手撕没写好，还是得多刷题。

#### 参考答案

##### 一、SGLang PD 分离流程、Router 与 KV 传输

###### 1. SGLang PD 分离场景下，一个请求怎么跑？

在 Prefill / Decode（PD）分离架构中，计算密集的 Prefill 阶段与访存/延迟敏感的 Decode 阶段运行在不同实例池（P 节点池与 D 节点池）上：

1. 接入与路由：客户端请求到达网关/Router，Router 选择合适的 P 实例处理输入 Prompt。
2. Prefill 计算与 KV 生成：P 实例对输入序列做完整前向，生成各层 KV Cache，并产出第一个 Token（以及采样/状态信息）。
3. KV 迁移与交接：P 实例将算好的 KV Cache 传输给选定的 D 实例（通常按 RadixCache / KV block 组织），并移交会话状态。
4. Decode 自回归生成：D 实例接收 KV 与首个 Token 后，进入循环逐 Token 生成，每步读取历史 KV 并追加写入新 Token 的 KV，直到遇到 EOS 或达到最大长度，将生成的 Token 流返回给客户端。

###### 2. Router 做了什么工作？

Router 是 PD 分离与多副本调度的控制面，主要负责：

- **前缀缓存感知（Cache-aware Routing）**：结合前缀树 / Radix 缓存视图，把请求导向命中前缀最多的 P 实例（或已持有对应 KV 的节点），减少重复 Prefill。
- **负载均衡与拥塞规避**：综合 P、D 实例的队列长度、活跃请求数、KV Cache 占用率和预估 TTFT / TPOT，避免热点实例被打爆。缓存命中与负载怎么一起打分，详见 3.5 二。
- **P-D 配对与传输协调**：为请求选定 P 实例和 D 实例，协调两端 KV 传输的建立、超时重试与失败兜底。

###### 3. PD 分离的 KV 是怎么传输的？

KV 传输的核心是在保证低延迟、高吞吐且不阻塞计算流的前提下，把 P 端显存中的 KV 块搬运到 D 端显存：

- 传输通道：同机多卡常见 NVLink / PCIe；跨机节点常见 RDMA（RoCE / InfiniBand） 或高速网络传输层，配合传输引擎/专用缓冲池实现异步搬运。
- 分层/块级搬运与重叠：按 KV Block / Page 粒度组织数据，尽量与层间计算或下一请求调度重叠（Layer-wise 或 Block-wise 流水传输），并在 D 端完成 Block Table 映射注册后才正式进入 Decode 步进。

##### 二、并行策略、PD 配比与投机解码

###### 4. 常用的并行策略有哪些？

- **TP（张量并行）**：层内切权重矩阵，每层有 AllReduce（或 ReduceScatter + AllGather），适合节点内高带宽互联。Column / Row 切法详见 1.2。
- **PP（流水线并行）**：按层切成多个 stage，靠 micro-batch 流水掩盖点对点通信，可以跨节点，但有气泡（见 4.4 Q5）。
- **EP（专家并行）**：MoE 的不同专家放在不同卡上，token 按路由 dispatch / combine（见 2.2 详解 1）。
- **DP / CP**：DP 复制模型处理不同请求；CP 沿序列维切分长上下文，具体有 Ring Attention、Ulysses、DCP（见 2.2 详解 2）。

各种并行的通信量对比见 4.4 Q5。

###### 5. 工作中优化的模型，P 和 D 通常用哪些并行策略？

- Prefill（P）阶段：算力密度高、长序列与大 Token 块常见，通常倾向较高张量并行度（TP）（在单机 NVLink 域内打满算力并分摊激活/中间张量显存），长文本场景配合 CP；若为 MoE 模型，结合 EP 分散专家计算与显存。
- Decode（D）阶段：单步计算量小、受制于读 KV 与权重的显存带宽与延迟，TP 过大会导致层内 AllReduce 通信占比过高、拉低小 Batch 效率；因此 D 侧往往采用相对适中或更轻量的 TP，多副本横向扩展，MoE 下同样结合 EP 平衡专家显存与带宽，必要时在超大规模下辅以 PP。

###### 6. 怎么获得合适的 PD 配比？

PD 配比（P 实例数与 D 实例数的比例）没有放之四海而皆准的固定值，需通过建模估算 + 压测验证 + 动态调优得到：

1. 看业务负载特征与 SLO：输入 Prompt 长度与输出生成长度的比值、并发 QPS、以及 TTFT 与 TPOT 各自的 SLO 严格程度。长输入、严 TTFT 倾向增加 P 占比；长输出、严 TPOT 倾向增加 D 占比。
2. 测单实例吞吐上限：分别压测单台 P 实例在满足 TTFT SLO 下的最大 Prefill 吞吐（tokens/s），以及单台 D 实例在满足 TPOT SLO 和 KV 容量下的最大并发/Decode 吞吐。
3. 端到端压测与动态微调：按理论比值起压测框架，观察哪一侧先出现队列积压或 KV 吃紧，再结合线上流量波峰波谷做动态扩缩容或配比调整。

###### 7. 投机解码（Speculative Decoding）的具体实现过程

投机解码通过“草稿生成 + 目标模型并行校验”加速自回归 Decode，同时保持输出分布与目标模型一致（或可控近似）：

1. Draft 阶段：轻量草稿模型（Draft Model）、EAGLE/MTP 等草稿头或并行预测分支，快速自回归生成 $K$ 个候选 Token。
2. Verify 阶段：将这 $K$ 个候选 Token 拼成短序列，送入目标大模型做一次前向计算，同时得到这 $K$ 个位置对应的目标概率分布。
3. Accept / Reject 与回退：按顺序逐个校验候选 Token（通过接受概率判定）；若第 $1 \dots m$ 个被接受，则直接采纳这 $m$ 个 Token，并在第 $m+1$ 步按目标分布采样修正（若全部接受还可额外采样 1 个新 Token）；丢弃 $m+1$ 之后的多余草稿状态，推进 KV Cache 与序列位置进入下一轮。

接受率、加速比公式、草稿模型的选择和 tree attention 的正确性见 4.4 Q9。

##### 三、问题排查、国产卡视角、算子优化与 FlashAttention

###### 8. 优化中的一些问题怎么分析解决的？

通用排障闭环是：复现与隔离 → 指标归因 → 提出假设与验证 → 回归与固化。按问题类型：

- **端到端抖动 / 慢请求**：拆解网关、排队、Prefill、KV 传输、Decode 各阶段耗时，判断是负载不均、KV 驱逐 / 重算、通信阻塞还是长尾请求。
- **算子性能不达标**：见下面第 10 题。
- **精度异常**（量化、投机解码、算子融合之后）：逐层 / 逐算子对比误差（余弦相似度、MSE、logits 差异），排查 scale 粒度、离群值、累加精度、非确定性或边界索引 bug，修复后做全量回归。难复现问题的讲法见 3.6 Q3。

###### 9. 讲述某国产卡的架构

在介绍某款国产 AI 芯片/加速卡时，建议围绕“计算单元 + 存储层级 + 片间互联 + 软件栈”四要素清晰展开：

- 计算单元：常见采用矩阵计算阵列/张量核心配合向量处理单元，支持 FP16/BF16/INT8 等常见推理与训练精度。
- 存储层级：配备高带宽片外显存（HBM/GDDR）与片上高速 SRAM/Scratchpad/Cache，片上存储的显式管理或缓存层次决定了分块与流水写法。
- 互联与软件栈：关注卡间/机间互联带宽与拓扑、驱动/运行时调度，以及对应的算子库、编译器与推理引擎适配层。

###### 10. 做算子的优化怎么分析？

1. **Roofline 定位**：算出算子的 FLOPs 与访存字节数（算术强度），与硬件的 ridge point（峰值算力 / 峰值带宽）比较，判断是 compute-bound 还是 memory-bound。
2. **按瓶颈找抓手**：
   - memory-bound：减少全局内存读写（融合、低比特）、向量化与合并访存、提高片上复用、保持足够多的在途请求隐藏延迟。离带宽上限多远才值得继续优化，见 2.3 详解 2。
   - compute-bound：提高 Tensor Core 利用率、合理的 Tiling、优化片上布局与寄存器占用、减少发射和同步等待。
3. **验证收益**：每次只改一个变量做对照，记录单算子耗时、硬件指标变化和端到端收益。

###### 11～12. 讲讲 FlashAttention 及其优势

原理（Tiling + Online Softmax）见 1.6 Q6，推导见 4.4 Q1。回答"优势"时讲三点：

1. **额外显存从 $O(N^2)$ 降到 $O(N)$**：不物化 $N \times N$ 的分数矩阵和概率矩阵，支持更长的上下文和更大的 batch。
2. **HBM 读写大幅减少，实际更快**：Attention 受带宽限制，省掉 $N \times N$ 矩阵的往返就是省时间；反向用重计算代替存储，多算一点但更快。
3. **结果精确**：只改变计算顺序，没有近似，与标准 Attention 的差别只来自浮点舍入顺序。

##### 四、MLA 的 Prefill / Decode 与矩阵吸收原理

###### 13. MLA 的 Prefill 和 Decode 计算流程一样吗？

两者数学上等价，但**实际采用的计算形式不同**，这正是考点：

- **Prefill 用"非吸收"形式（展开成 MHA）**：query 很多（S 个），先用 $W^{UK}$、$W^{UV}$ 把 latent $c^{KV}$ 展开成每个 head 的完整 K、V，再按普通多头注意力计算。以 DeepSeek-V3 为例：128 个 head，QK head dim 为 192（128 维无位置部分 + 64 维 RoPE 部分），V head dim 为 128。展开的开销被大量 query 摊薄，整体计算量更小，属于 compute-bound。
- **Decode 用"吸收"形式（等价于 MQA）**：每步只有 1 个（或几个）query，如果每步都把全部历史 latent 展开成 K、V，开销与上下文长度成正比，而且都是重复计算。吸收后，所有 head 共享同一份 576 维 latent（512 维 $c^{KV}$ + 64 维 RoPE key）作为 K，512 维 $c^{KV}$ 作为 V，相当于 KV head 数为 1、head dim 为 576 / 512 的 MQA。每步只需读 latent，算术强度高；FlashMLA 就是针对这种形式的 decode kernel。
- **对 kernel 的影响**：Prefill 走普通的 FlashAttention（varlen）；Decode 走 MLA 专用 kernel，并配合分页的 latent cache。

###### 14. MLA 的矩阵吸收原理

MLA（Multi-Head Latent Attention） 将 Key 和 Value 投影压缩到低维潜在向量（Latent Vector）$c_t^{KV}$ 中缓存，以大幅降低 KV Cache 显存占用。

以无 RoPE 的核心投影部分为例（设查询投影为 $W^Q$，Key 潜在解压矩阵为 $W^{UK}$，Value 潜在解压矩阵为 $W^{UV}$）：

若先将缓存的 $c_j^{KV}$ 解压还原出完整的 $K_j = W^{UK} c_j^{KV}$ 和 $V_j = W^{UV} c_j^{KV}$，在长上下文 Decode 时每一步都要对所有历史 Token 做解压矩阵乘，访存与计算开销较大。

矩阵吸收（Matrix Absorption）利用矩阵乘法的结合律，把解压矩阵“吸收”进 Query 投影或输出投影中：

- 计算注意力得分时：

$$q_t^T (W^{UK} c_j^{KV}) = (W^{UK\,T} q_t)^T c_j^{KV}$$

相当于先把 $W^{UK\,T}$ 吸收进查询侧变换，直接用变换后的查询向量与压缩态 $c_j^{KV}$ 点积，无需在每步 Decode 时把历史 $c_j^{KV}$ 全部展开成完整 $K$ 矩阵。

- 聚合 Value 时：先在压缩潜在空间上加权汇总 $\tilde{c}_t^{KV} = \sum_j \alpha_{tj} c_j^{KV}$，最后再乘以 $W^{UV}$ 与输出投影 $W^O$（可进一步合并吸收），从而减少历史展开开销与内存搬运。
- 注：由于 RoPE 与位置相关，实际 MLA 通常将带位置编码的部分（RoPE Key/Query）与低秩无位置部分拆开处理，在保持位置信息的同时享受低秩缓存与矩阵吸收带来的收益。

##### 五、手撕：二叉树的之字型遍历（Zigzag Level Order Traversal）

- 题意：给定二叉树根节点，按层遍历：第一层从左到右，第二层从右到左，第三层从左到右，依此类推。
- 思路：使用标准 BFS 层序队列按层遍历，维护布尔标志 left_to_right（每层结束取反）。将当前层节点值存入临时数组/双端队列，若当前层是从右到左，则反转该层结果（或直接用双端队列按奇偶方向头插/尾插），再加入最终结果。

```cpp
#include <algorithm>
#include <queue>
#include <vector>

struct TreeNode {
    int val;
    TreeNode* left;
    TreeNode* right;
    TreeNode() : val(0), left(nullptr), right(nullptr) {}
    explicit TreeNode(int x) : val(x), left(nullptr), right(nullptr) {}
};

std::vector<std::vector<int>> zigzagLevelOrder(TreeNode* root) {
    std::vector<std::vector<int>> ans;
    if (!root) {
        return ans;
    }

    std::queue<TreeNode*> q;
    q.push(root);
    bool left_to_right = true;

    while (!q.empty()) {
        int level_size = static_cast<int>(q.size());
        std::vector<int> level_vals(level_size);

        for (int i = 0; i < level_size; ++i) {
            TreeNode* node = q.front();
            q.pop();

            // 正向填 i，反向填 level_size - 1 - i，省去单独 reverse 的一次遍历
            int idx = left_to_right ? i : (level_size - 1 - i);
            level_vals[idx] = node->val;

            if (node->left) {
                q.push(node->left);
            }
            if (node->right) {
                q.push(node->right);
            }
        }

        ans.push_back(std::move(level_vals));
        left_to_right = !left_to_right;
    }

    return ans;
}
```

- 复杂度：时间复杂度 $O(N)$（每个节点入队、出队各一次），空间复杂度 $O(W)$（$W$ 为二叉树最大宽度，最坏情况下队列占 $O(N)$）。

### 3.3 小米推理框架团队

> 岗位：小米 AI Infra 推理框架团队，大模型推理优化方向（推理引擎 / 算子）。面试官来自小米基础架构下的 AI Infra，团队负责自研 MiMo 系列模型的推理优化（日调用量数十亿 token）。面试集中在大模型推理仿真、调度与系统方向。

#### 面试题

- 自我介绍：技能栈、英特尔实习、论文与项目
- 介绍英特尔实习团队及仿真项目意义（给客户提供集群配置参考，给内部 GPU 设计提供算子占比与 Pareto frontier）
- TerarkKVCache / HiCache 是什么项目，多级缓存（offload 到 CPU/分布式存储/Disk）的必要性与带宽 trade-off
- SGLang radix cache 如何管理、请求如何按 token id 做最长前缀匹配
- 多级缓存何时有收益（G2→G1 加载时间 < 命中部分重新 prefill 时间）
- 高并发服务需要权衡什么（吞吐、TTFT/TPOT、释放算力速度）
- AI Configurator 的算子 latency 数据来源（实测 / SOL 理论值 / 插值）；MAPE 如何验证（<10%）
- PD 分离仿真核心设计：单进程虚拟时钟与状态机（waiting prefill→prefill→KV transit→decode）、P/D worker 按 KV 容量绑定、worker pool/replicas（TP/PP/DP）、mix chunk 优先 decode
- Cache-aware + load score 路由打分策略，与 Dynamo 的对比
- TP/DP/EP 的背景与优劣势（MoE 中 DP attention、DP×TP=EP、EP 的 all-to-all 通信）
- 手写公式：MHA 的 KV Cache 显存占用（2×B×S×heads×head_dim×bytes×layers），TP 下如何切分
- 手写代码（C++）：LRU Cache（双向链表 + 哈希表）
- 反问：人均至少 8 卡 H200；MiMo 采用 SWA 滑动窗口注意力以减少 KV 存储与各类传输，是团队重点方向

#### 参考答案

##### 一、多级 KV Cache（TerarkKVCache / HiCache）与前缀匹配

###### 1. 多级缓存定位、必要性与带宽 Trade-off

HiCache / TerarkKVCache 属于大模型推理中的分层 KV Cache 管理与卸载系统，把 GPU 显存（HBM / G1）作为热缓存，将冷或不活跃的 KV 块卸载到 Host CPU 内存 / 本地 NVMe / 分布式存储或对象存储（G2 / G3），扩大有效上下文与前缀复用池。

- 必要性：HBM 容量有限且成本高。长上下文、多轮对话或共享系统提示词/代码库场景下，纯靠 HBM 容易触发 KV 驱逐或重算；多级缓存把“能存多少前缀”从单机显存上限扩展到内存与存储池。
- 带宽与延迟 Trade-off：
  - HBM：带宽最高、延迟最低，但容量小。
  - CPU 内存（PCIe / NVLink-C2C）：容量大很多，但跨 PCIe 搬运受限于主机-设备带宽与延迟，需做异步预取/批量搬运避免阻塞计算。
  - SSD / 分布式存储：容量最大、成本最低，但延迟更高且带宽更低，适合冷数据或跨节点共享，必须靠命中率与提前预取抵消读取开销。

###### 2. SGLang Radix Cache 管理与最长前缀匹配

SGLang 的 RadixAttention 用基数树（Radix Tree）管理 KV Cache 块，按 Token ID 序列组织共享前缀：

- 树节点与驱逐管理：每条边/节点对应一段连续的 Token 序列与对应的物理 KV Block 引用。共享前缀的请求复用同一分支；分叉处按需分裂节点。驱逐时通常优先淘汰引用计数为 0 且最近最少使用（LRU）的叶子/冷分支，释放对应 KV Block。
- 最长前缀匹配（LPM）：新请求到来时，从根节点沿 Token ID 序列逐段向下匹配；匹配到无法继续延伸的节点为止，记录已命中的 Token 长度与对应 KV 块列表。未命中部分交给 Prefill 计算并挂接到树上。

###### 3. 多级缓存何时有正收益？

核心判据是"加载代价小于重算代价"（并计入传输 / 排队对关键路径的影响）：

$$\text{Time}_{\text{load}}(G_2 \to G_1) < \text{Time}_{\text{recompute}}(\text{hit prefix})$$

若从 CPU 内存或远端存储把命中的 KV 搬回 GPU 显存的时间，短于直接让 GPU 重新 Prefill 这段命中 Token 的时间，且不挤占关键计算/通信资源，就有正收益。

反之，若命中前缀很短、算力很充裕、或 G2→G1 带宽受限导致搬运耗时超过重算，直接重算反而更快。

##### 二、高并发服务权衡、AI Configurator 与 PD 分离仿真

###### 1. 高并发推理服务的核心权衡

高并发下需在 吞吐量（Throughput）、延迟指标（TTFT 首字延迟、TPOT 每步输出延迟） 与 释放算力速度 之间做平衡：

- 吞吐 vs. TTFT / TPOT：增大 Batch 能提升 GPU 算力与带宽利用率、提高总吞吐，但排队等待与单步计算时间上升会拉高 TTFT 和 TPOT；需在业务 SLO 约束下卡最大 Batch 与并发上限。
- 释放算力速度：请求完成或超时/被抢占后，能否快速释放 KV Block 与调度槽位，直接决定新请求能否及时进场、减少队头阻塞与显存碎片化导致的拒绝或重算。

###### 2. AI Configurator 算子 Latency 来源与 MAPE 验证

AI Configurator 用于在给定模型、并行切分与硬件配置下快速估算执行时间/吞吐，算子耗时通常来自三类来源：

1. 实测（Profiling）：在目标硬件上直接跑真实或代表性 Shape 测得，最准但覆盖不了全量组合。
2. SOL（Speed-of-Light / 理论上限模型）：按算子 FLOPs / 算力峰值与访存字节数 / 带宽峰值取最大（Roofline 思想），给出理想下界，适合做趋势与缺失 Shape 兜底。
3. 插值 / 回归拟合：在已有实测点之间按维度（如 batch、seq_len、隐藏维）做插值或轻量模型预测，兼顾速度与泛化。

MAPE（Mean Absolute Percentage Error，平均绝对百分比误差）验证（目标小于 10%）：

$$\text{MAPE} = \frac{1}{n} \sum_{i=1}^{n} \left\vert{} \frac{y_i - \hat{y}_i}{y_i} \right\vert{} \times 100\%$$

验证时按真实负载分布加权（而非均匀随机 Shape）对比实测耗时 $y_i$ 与预测耗时 $\hat{y}_i$，重点排查小 Batch 尾效、量化/融合算子拐点与通信重叠导致的超过 10% 误差点。

###### 3. PD 分离仿真核心设计

单进程、事件驱动的仿真，用虚拟时钟 + 状态机快速评估配比、路由与调度策略：

- **状态机**：请求依次经过 waiting_prefill → prefill → kv_transit → decode（必要时加上排队、重算、抢占状态），每个事件推进虚拟时间并触发下一次状态转换。
- **P / D worker 与 pool**：P、D 实例按 KV Cache 容量和算力建模；用 worker_pool / replicas 组织实例组，内部映射 TP、PP、DP 配置。
- **Mix chunk 优先 decode**：混合调度时先保证活跃请求的 decode 步进以守住 TPOT，剩余的算力和 token 预算再分给 chunked prefill，避免长 prefill 阻塞 decode。

##### 三、路由打分、并行策略、公式与手写代码

###### 1. Cache-aware + Load Score 路由打分与 Dynamo 对比

打分 = 前缀命中收益 − λ × 负载惩罚（队列长度、活跃请求数、KV 占用率换算成的预计等待），选综合得分最优的实例。打分公式、λ 怎么定、对命中率的影响以及与 Dynamo 的差异，在腾讯混元二面被追问得更细，详见 3.5 二。

###### 2. TP / DP / EP 背景、优劣势与 MoE 通信

- TP（Tensor Parallelism）：层内切分权重矩阵，降低单卡权重显存与计算量，但每层引入 AllReduce / ReduceScatter / AllGather，依赖高带宽互联（通常局限于单机内）。切法与优劣详见 1.2。
- DP（Data Parallelism）：多副本独立处理不同请求或 Token 分片。MoE 中常使用 DP Attention（各 DP rank 各自算本 rank token 的 Attention 与局部 KV，减少跨卡 Attention 通信），随后进入 MoE 层。
- EP（Expert Parallelism）：将不同 Expert 分布到不同设备，常见关系为 DP × TP = EP（或结合数据并行域划分专家并行组）。Token 路由到远端 Expert 时需要 All-to-All 通信做 Dispatch（送 Token 去目标 Expert）与 Combine（把 Expert 输出送回原 Token 所在 rank）。All-to-All 对带宽与路由均衡度敏感，Token 分布倾斜会产生负载不均与通信尾效。

###### 3. 手写公式：MHA 的 KV Cache 显存占用与 TP 切分

对 Batch Size 为 $B$、序列长度为 $S$、注意力头数为 heads、单头维度为 head_dim、单元素字节数为 bytes（如 FP16/BF16 为 2）、层数为 layers 的标准 MHA（Multi-Head Attention），每层同时存 K 和 V 两份张量，总 KV Cache 显存占用为：

$$\text{KV Cache Bytes} = 2 \times B \times S \times \text{heads} \times \text{head\_dim} \times \text{bytes} \times \text{layers}$$

- TP（张量并行度为 $\text{TP}$）下如何切分：MHA 的注意力头通常按 heads 维度均分到各 TP rank（前提是 heads 可被 $\text{TP}$ 整除），因此单卡 KV Cache 显存占用为：

$$\text{KV Cache Bytes per TP Rank} = \frac{2 \times B \times S \times \text{heads} \times \text{head\_dim} \times \text{bytes} \times \text{layers}}{\text{TP}}$$

- **GQA / MQA**：把公式中的 heads 换成 KV head 数（`num_kv_heads`）。TP 度大于 KV head 数时，KV head 无法继续切分，需要在多个 rank 上复制，单卡按 `max(1, num_kv_heads / TP)` 个 KV head 计算。
- **MLA**：每层每个 token 只存一份 latent（DeepSeek-V3 为 576 维），与 head 数无关；TP 下每个 rank 通常都要保存完整的 latent，无法按 head 切分。这也是 DeepSeek 类模型常用 DP Attention 的原因之一。

###### 4. 手写代码（C++）：LRU Cache（双向链表 + 哈希表）

哈希表提供 $O(1)$ 键值查找并映射到双向链表节点，双向链表提供 $O(1)$ 的头部插入、节点摘除与尾部淘汰：

```cpp
#include <list>
#include <unordered_map>
#include <utility>

class LRUCache {
public:
    explicit LRUCache(int capacity) : capacity_(capacity) {}

    int get(int key) {
        auto it = map_.find(key);
        if (it == map_.end()) {
            return -1;
        }
        // 移动到链表头部表示最近使用
        items_.splice(items_.begin(), items_, it->second);
        return it->second->second;
    }

    void put(int key, int value) {
        if (capacity_ <= 0) {
            return;
        }
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->second = value;
            items_.splice(items_.begin(), items_, it->second);
            return;
        }

        if (static_cast<int>(items_.size()) == capacity_) {
            int evict_key = items_.back().first;
            items_.pop_back();
            map_.erase(evict_key);
        }

        items_.emplace_front(key, value);
        map_[key] = items_.begin();
    }

private:
    int capacity_;
    // 双向链表存储 (key, value)，头部为 MRU，尾部为 LRU
    std::list<std::pair<int, int>> items_;
    // 哈希表映射 key -> 链表迭代器
    std::unordered_map<int, std::list<std::pair<int, int>>::iterator> map_;
};
```

##### 四、团队上下文与高价值反问方向

团队人均至少 8 卡 H200，MiMo 用 SWA（滑动窗口注意力）压缩 KV 存储和各类传输。反问可以紧扣"大显存、高 NVLink 带宽 + 滑动窗口局部性"对系统设计的改变：

1. SWA 与分层缓存/路由的协同：既然 MiMo 用 SWA 把单 Token 有效 KV 窗口收窄，KV Cache 显存压力与跨节点/跨层级传输量都会下降，这在多大程度上改变了 HiCache 卸载阈值、PD 分离的 KV 传输耗时占比，以及前缀路由的命中收益模型？
2. 8 卡 H200 下的并行与通信瓶颈迁移：在 8 卡 H200 高带宽互联下，SWA 减少了 KV 访存与传输后，当前线上或仿真中最先触及的瓶颈是在 MoE 的 All-to-All / 专家负载不均、Prefill/Decode 配比与调度抖动，还是 Configurator 预测与实测对齐？

### 3.4 字节跳动 AI Infra 三面

| 问题 | 要点 |
|---|---|
| MoE EP、去重、overlap | **EP**：专家分布在不同 rank，每层 MoE 前 dispatch（All-to-All，把 token 发到专家所在的 rank），后 combine（收回专家输出，按路由权重加权求和）。**去重**：一个 token 的 top-k 专家中若有多个位于同一 rank / 同一节点，只发送一份 token，到达后在本地复制给多个专家；DeepEP normal 模式在跨节点 RDMA 上按节点去重，再经 NVLink 分发，可大幅减少跨节点流量。**overlap**：shared expert 与 dispatch 重叠；two-batch overlap（把 batch 拆成两个 micro-batch，一个算 attention / MLP 时另一个在通信）；combine 按块流水；DeepEP low-latency 模式的 hook 接口通信期间不占 SM。详见 2.2、2.5 |
| DiT / AR 与 Ulysses / Ring | DiT 反复扩散、序列长；AR 分 Prefill / Decode，涉及 KV Cache 与调度。Ulysses 用 All-to-All 重排 sequence / head；Ring 沿设备环传 KV（详见 2.2 详解 2） |
| Linear Attention 在 Prefill 和 Decode 中怎样执行 | Hybrid 模型通常混合 full attention 与 linear attention，并非所有层都没有 KV Cache。Prefill 在 chunk 内并行、chunk 间传播 state；Decode 每个 token 做一次 streaming state update。瓶颈转向 state 的 HBM 读写、归约、gating 的 SFU 开销和小 batch 下的 launch 开销 |
| LLM batching 与调度分别优化什么 | continuous batching 让请求动态进出；chunked prefill 切分长 Prefill；token budget 控制每轮计算量。TTFT 看首 token，TPOT / ITL 看 token 间隔；要区分 token/s、request/s 和 goodput（TTFT 变高的排查见 6.11） |

**代码题**：实现超长一维向量的数值稳定 Softmax。

**思路**：向量太长，一个 block 处理不完，分三个阶段：

1. 每个 block 处理一段，计算局部最大值 $m_b$ 和局部指数和 $l_b = \sum_i e^{x_i - m_b}$；
2. 合并所有 block 的统计量：$M = \max_b m_b$，$L = \sum_b l_b\, e^{m_b - M}$（与 online softmax 的合并公式相同）；
3. 逐元素写出 $y_i = e^{x_i - M} / L$。

```cuda
// 把 (m, l) 与 (m2, l2) 合并：先对齐到同一个最大值基准，再相加
__device__ void merge(float& m, float& l, float m2, float l2) {
    float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;                       // 两边都为空
    l = l * __expf(m - mn) + l2 * __expf(m2 - mn);
    m = mn;
}

// 阶段 1：grid-stride 遍历，每个 block 输出一组局部 (max, sum)。blockDim = 256
__global__ void partial_stats(const float* x, int n, float* bm, float* bl) {
    float m = -INFINITY, l = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        merge(m, l, x[i], 1.f);                        // 单个元素视为 (x_i, 1)
    for (int off = 16; off > 0; off >>= 1)             // warp 内归约
        merge(m, l, __shfl_down_sync(~0u, m, off), __shfl_down_sync(~0u, l, off));
    __shared__ float sm[8], sl[8];
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { sm[w] = m; sl[w] = l; }
    __syncthreads();
    if (w == 0) {                                      // 第一个 warp 归约 8 个 warp 的结果
        m = lane < 8 ? sm[lane] : -INFINITY;
        l = lane < 8 ? sl[lane] : 0.f;
        for (int off = 4; off > 0; off >>= 1)
            merge(m, l, __shfl_down_sync(~0u, m, off), __shfl_down_sync(~0u, l, off));
        if (lane == 0) { bm[blockIdx.x] = m; bl[blockIdx.x] = l; }
    }
}
// 阶段 2：用一个 block 对 bm / bl 做同样的 merge 归约，得到全局 (M, L)
// 阶段 3：y[i] = __expf(x[i] - M) / L，逐元素写出
//（也可以让每个 block 自己归约一遍 bm / bl，把阶段 2、3 合成一个 kernel）
```

**优化点**：向量化读取（`float4`）；阶段 1 只读一遍输入；warp shuffle 归约代替 shared memory 多轮同步；数据量不大时可把一段数据暂存在寄存器中，阶段 3 不必重读 HBM。

按行做 softmax（每行一个 warp 或一个 block）的写法见 9.3。

> 流程记录：技术面后三个工作日左右约 HR 面，随后因横向比较未通过。

### 3.5 腾讯混元推理团队二面

> 岗位：混元 AI 推理团队，大模型推理优化方向。面试官是负责 KV Cache 与调度的 leader，面试集中在大模型推理系统方向。

#### 面试题

- 自我介绍及 AI Infra 项目、论文成果
- 安培→Hopper→Blackwell 三代指令集变化（TMA、Tensor Memory、异步调度、FP4/FP6）
- Hopper WGMMA 需 Warp Group 发射，Blackwell UMMA 为何只需单 Warp；Tensor Memory 上如何应用 scale factor
- Cache-aware 路由中热点实例问题：cache score+load score 方案、lambda 确定、命中率影响、跨实例 KV Cache 共享、与 Dynamo 已有策略的差异
- 英特尔 TILE cache 仿真（为客户提供并行配置与 PD 配比参考）及系统层级
- W4A4 稀疏 kernel：WMMA 指令、量化方案、4 Tile 对应 1 Bitmap 创新、split key/double buffer/LSBD pipeline、M16N8K64、应用场景
- 笔试二选一：手写 Safe Softmax 及优化点（Warp Shuffle 归约、寄存器暂存减访存）
- 反问：团队业务、技术难点、人均 GPU、调度 / 框架 / 算子分团队

#### 参考答案

##### 一、Ampere → Hopper → Blackwell 指令集与硬件演进

本节是三代架构对比的主讲位置。核心主线：把"线程手动算地址、搬数据、做同步"逐步下沉到硬件状态机与专用片上存储，同时把低比特张量计算扩展到 FP6 / FP4 与硬件内的块缩放。

| 维度 | Ampere（sm_80） | Hopper（sm_90） | Blackwell 数据中心卡（sm_100） |
|---|---|---|---|
| 矩阵指令与发射粒度 | mma.sync / wmma，单个 Warp 协同发射，操作数和累加器都在寄存器（fragment） | wgmma.mma_async，Warp Group（4 个 Warp，128 线程）协同发射，B 必须在 SMEM、A 可在 SMEM 或寄存器，累加器在寄存器 | tcgen05.mma（常称 UMMA），**单个线程**发起，A / B 用 SMEM 描述符给出（A 也可在 TMEM），累加器在 TMEM |
| 数据搬运 | cp.async 异步拷贝到 SMEM，地址由线程计算 | TMA：硬件异步搬运 Global ↔ SMEM，支持多维布局、im2col、Swizzle、Multicast | 沿用 TMA；另有 tcgen05.cp / ld / st 在 SMEM、TMEM、寄存器之间搬运 |
| 累加器存储 | 寄存器文件 | 寄存器文件（WGMMA 的大 Tile 占用大量寄存器） | Tensor Memory（TMEM），每个 SM 256 KB，需要显式分配（tcgen05.alloc，按 Warp 执行） |
| 异步同步 | cp.async.commit_group / wait_group + `__syncthreads` | mbarrier + transaction count 跟踪 TMA 完成的字节数，Producer-Consumer 流水 | 同样基于 mbarrier；MMA 完成要用 tcgen05.commit 把完成事件挂到 mbarrier 上再等待 |
| 低比特支持 | FP16 / BF16 / TF32 / INT8 / INT4（INT4 由 mma.sync 原生支持；另有 2:4 稀疏 mma.sp） | 新增 FP8（E4M3 / E5M2） | 新增 FP6、FP4，以及 MXFP8 / MXFP6 / MXFP4 / NVFP4 的块缩放 MMA |

注意：消费级 Blackwell（sm_120，RTX 50 系）没有 TMEM 和 tcgen05，矩阵乘仍是扩展了低比特格式的 mma.sync。

###### 1. Hopper WGMMA 为何需 Warp Group 发射，Blackwell UMMA 为何只需单个线程？

- **WGMMA 为什么要 Warp Group**：累加器在寄存器里。一个 64×N 的累加 Tile 要分布到 128 个线程的寄存器上才放得下（每个 Warp 负责 16 行），所以 4 个 Warp 必须一起发射、一起等待（`wgmma.fence` / `commit_group` / `wait_group`）。代价是粒度粗，而且累加器长期占用大量寄存器，限制了其他工作。
- **tcgen05.mma 为什么单个线程就够**（题目说"单 Warp"，更准确的说法是单个线程发起；TMEM 的分配 tcgen05.alloc 才是按 Warp 执行的）：累加器搬到了 TMEM，操作数用 SMEM 描述符给出，计算不再需要任何线程的寄存器参与。发起 MMA 只是向 Tensor Core 提交一个异步任务，所以由一个线程（通常是专门的 MMA warp 中选出的线程）发起即可；完成通过 tcgen05.commit + mbarrier 通知，其他 warp 再用 tcgen05.ld 把结果从 TMEM 读回寄存器做 epilogue。这样 MMA、搬运、epilogue 可以由不同 warp 分工流水，寄存器压力也小得多。

###### 2. Tensor Memory（TMEM）上如何应用 Scale Factor？

- **硬件怎么做**：Blackwell 的 block-scaled MMA（`tcgen05.mma ... .block_scale`，kind 为 `mxf8f6f4` / `mxf4` / `mxf4nvf4`）要求 A、B 的 scale factor 事先放进 TMEM（通常用 `tcgen05.cp` 从 Shared Memory 拷入）。MMA 指令同时给出数据的描述符和 scale 在 TMEM 中的地址，Tensor Core 在内部按块（每 16 或 32 个 K 方向元素一个 scale）把 scale 乘进部分积，再累加到 FP32 累加器里。
- **软件要做什么**：
  1. 按硬件规定的布局排好 scale，与数据块一一对应（离线量化时就按这个布局存，避免运行时重排）；
  2. 把 scale 的搬运（Global → SMEM → TMEM）纳入流水，和数据一起预取，与上一轮 MMA 重叠；
  3. 每个张量一个的全局 scale（如 NVFP4 的 FP32 global scale）不在 MMA 里乘，留到 epilogue 从 TMEM 读出累加结果后统一乘一次。
- **对比 Hopper**：Hopper 的 FP8 MMA 不支持块缩放，块级 scale 只能在 CUDA Core 上乘部分和（见 2.2 详解 8）；Blackwell 把这一步收进了 Tensor Core。各格式的 block 大小和 scale 格式见 3.7。

##### 二、Cache-aware 路由中的热点实例问题

在前缀缓存（Prefix Caching）生效的 LLM 推理集群中，纯粹按前缀命中率路由会导致热门系统 Prompt 或高频公共前缀把所有请求打向同一批实例（Hotspot Instances），造成单机队列积压、KV Cache 驱逐抖动与尾延迟飙升；而纯粹按负载路由又会打散缓存亲和性，导致命中率暴跌、Prefill 重复计算。

###### 1. cache score + load score 方案

典型做法是为每个候选实例计算综合打分（以“代价越低越优”或“收益越高越优”统一量纲后加权）：

$$\text{Score}(i) = \text{CacheScore}(i) - \lambda \cdot \text{LoadScore}(i)$$

（若定义为“路由代价 Cost”，则为 $\text{Cost}(i) = -\alpha \cdot \text{CacheScore}(i) + \beta \cdot \text{LoadScore}(i)$，本质等价。）

- CacheScore(i)：衡量请求前缀在实例 $i$ 上的匹配程度，常见形式包括最长公共前缀匹配长度/Token 比例、命中 KV Block 数量，或考虑该前缀当前是否仍驻留在显存且未被高频驱逐。
- LoadScore(i)：衡量实例 $i$ 当前的瞬时负载与拥塞程度，常用归一化指标包括：
  - 活跃请求数 / 等待队列长度；
  - KV Cache 使用率（最关键：KV 满时会触发抢占/重算或驱逐）；
  - 预计新增 Token 带来的 Prefill/Decode 负载（如 pending_tokens 或预计 TTFT/TPOT 排队等待时间）。
- 热点缓解机制：当热门前缀对应的实例 $i^*$ 负载升高时，$\lambda \cdot \text{LoadScore}(i^*)$ 增大，综合得分下降，路由会自动把部分请求分流到“虽无完全命中、但负载更低或拥有次级前缀”的实例上。

###### 2. $\lambda$ 如何确定？

$\lambda$ 本质上是“省下的计算/首字延迟收益”与“排队/显存拥塞代价”之间的权重系数，且两者单位不同，通常需要先做指标归一化再确定 $\lambda$：

1. 量纲对齐与归一化：把 CacheScore 归一到 [0, 1]（如匹配前缀长度占总 Prompt 长度的比例，或节省的 Prefill 估算时间），把 LoadScore 也归一到 [0, 1]（如 KV 利用率、队列长度相对最大并发上限的比例）。
2. 基于 SLO 与算力特性标定：
   - Prefill 重算成本高 / 长 Prompt 场景：缓存未命中的代价大，可适当调低 $\lambda$（更看重缓存命中），但需设硬阈值保护 KV 接近打满的实例。
   - 高并发 / 严格 TTFT SLO / Decode 显存吃紧场景：排队等待带来的延迟往往大于重算几十个 Token，应适当调高 $\lambda$，优先避免打爆单实例。
3. 动态自适应调整：线上流量有波峰波谷，可用反馈控制根据集群全局 P99 TTFT 或 KV 驱逐率动态微调 $\lambda$——例如当热点实例 KV 利用率超过阈值（如 85%–90%）时，自动放大 $\lambda$ 或对该实例施加拥塞惩罚。

###### 3. 对命中率的影响及权衡

- 引入 LoadScore 后，部分命中实例 $i^*$ 的请求会被分流到未缓存该前缀的实例 $j$，因此全局原始前缀命中率通常会略低于“纯 Cache 路由”。
- 但命中率下降不等于性能变差：
  - 如果实例 $i^*$ 已经过载，强行追求 100% 命中会让请求排长队、TTFT 爆炸，甚至因 KV 空间不足触发频繁驱逐，反而破坏后续缓存；
  - 在实例 $j$ 上首次处理后，该前缀也会写入实例 $j$ 的 KV Cache，后续同类请求可在 $j$ 上形成新的局部命中；
  - 工程上真正优化的是 Goodput（满足 SLO 下的有效吞吐） 与 P99 延迟，而非孤立的缓存命中率数字。

###### 4. 跨实例 KV Cache 共享

当单实例容量或热点分流受限时，可通过跨实例 KV Cache 共享缓解热点：

- 共享方式：
  - KV 传输/拉取（如 PD 分离或跨节点 KV 传输）：远端实例命中或计算好的 KV 通过高速网络/RDMA/NVLink 传给目标实例复用，避免重复 Prefill；
  - 分层存储 / 分布式 KV 池：把热前缀或超出单卡显存的 KV 卸载到 Host DRAM 或共享缓存层，供多实例按需读取。
- 路由协同：路由器不仅要知道“哪台实例算过”，还要知道“哪些实例可通过低成本传输拿到该 KV”，把跨实例传输开销折算进 CacheScore 中。

###### 5. 与 Dynamo 已有策略的差异

在分布式推理框架（如 NVIDIA Dynamo）的架构语境下，路由与调度通常不是孤立的单点打分，而是与 Prefill / Decode 分离、全局 KV 索引与队列状态感知 深度耦合：

- 状态感知粒度：朴素 cache + load 往往只看单实例粗粒度负载或本地缓存估计；Dynamo 类架构更强调全局/分布式 KV 路由表（前缀到 Worker 的映射）与跨阶段（Prefill vs. Decode）协调。
- 分离架构下的差异：在 PD 分离中，Prefill 节点关注的是前缀命中与 Prefill 算力/显存队列，Decode 节点关注的是活跃序列数、KV 显存占用与生成步延迟；路由需要同时考虑 Prefill 命中收益与 Decode 端接纳能力/KV 迁移成本，而不是只用单一实例的 cache + load 简单相加。

##### 三、Intel TILE Cache 仿真与系统层级

在面向客户的架构评估与容量规划中，TILE Cache 仿真主要用于在没有完整实机集群或尚未最终锁定硬件/部署拓扑前，评估并行切分配置与 Prefill / Decode（PD）配比对吞吐、延迟和缓存行为的影响。它与 3.3 的 AI Configurator、PD 分离仿真是同一类项目，算子耗时来源、MAPE 验证和状态机设计见 3.3 二。

###### 1. 为什么做 TILE Cache 仿真？

- 为客户提供并行配置参考：不同 TP / PP / EP（或对应多 Tile/多卡切分）组合下，单实例可用显存、通信开销与计算分块粒度不同，直接影响可承载的 Batch 大小和 KV 容量。
- 为客户提供 PD 配比参考：Prefill 偏计算/长上下文处理，Decode 偏访存/持续生成；两者配比失衡会导致一侧空闲、另一侧排队或 KV 传输瓶颈。仿真可结合业务输入的 Prompt/Output 长度分布与 SLO，给出推荐的 P 实例与 D 实例比例及扩容步长。

###### 2. 涉及的系统层级

TILE Cache 仿真通常跨越从硬件微架构到集群调度的多个层级：

1. 硬件与 Tile/存储层级：计算 Tile / 引擎算力、片上 Cache / SRAM 容量与带宽、HBM/内存带宽、多 Tile / 多卡互联带宽与拓扑。
2. 算子与执行引擎层级：算子分块（Tiling）、量化精度、KV Cache 分块管理与读写访存模式、Continuous Batching 调度步进。
3. 节点与并行策略层级：张量/流水/专家并行切分带来的切分维度变化、集合通信或跨 Tile 数据搬运开销与显存占用。
4. 服务与集群调度层级：PD 分离架构下的请求路由、KV Cache 复用/传输、并发队列与 SLO 约束下的容量模型。

##### 四、W4A4 稀疏 Kernel 机制与落地

W4A4 稀疏 Kernel 面向权重 4-bit、激活 4-bit 且具备结构化/半结构化稀疏的矩阵乘场景，核心目标是把访存带宽占用与计算量双重压低。

> **注意**：W4A4 稀疏 kernel 是候选人自己的项目，以下内容是按通用知识推测的作答框架，面试前必须换成项目中的真实设计。几处需要核对：
>
> 1. "split key" 很可能指 **Split-K**（沿归约维 K 切给多个 CTA 并行，再归约部分和），而不是对 Key 的拆分；
> 2. "LSBD pipeline" 的具体含义以项目为准，下文的展开只是猜测；
> 3. M16N8K64 是 PTX `mma.sync` 对 4 bit 整数（`.s4` / `.u4`）的原生形状，稀疏版本 `mma.sp` 支持 M16N8K128；WMMA API 对 4 bit 只有 experimental 的 8×8×32 形状，口述时注意区分 WMMA 与 mma.sync。

###### 1. WMMA 指令与执行思路

- 在传统 CUDA 中，wmma（Warp Matrix Multiply-Accumulate）指 Warp 级矩阵乘指令族；在 W4A4 稀疏场景下，由于硬件原生 Tensor Core 往往不直接以“稀疏 + 4-bit 权重 + 4-bit 激活 + 稀疏掩码”的单一指令形态暴露，常见做法是：
  1. 打包与解包（Unpack / Dequant）：一个 32-bit 寄存器可打包多个 4-bit 元素，在寄存器或片上路径中按需解包/对齐到计算所需的位宽与布局；
  2. 结合矩阵乘指令或稀疏执行：利用底层矩阵乘指令（或定制微核/稀疏跳过逻辑）累加到更高位宽累加器（如 INT32 或 FP16/FP32），避免 4-bit 累加溢出。

###### 2. 量化方案

- 权重 4-bit（W4）：通常采用分组量化（Group-wise，如 group_size = 64 或 128）或通道/块级缩放，保存低比特量化索引与 scale（及可选 zero-point），以控制离群权重带来的精度损失。
- 激活 4-bit（A4）：激活值动态范围随输入变化大、离群值更明显，常采用逐 Token 或逐子块动态量化（计算 scale 后量化为 INT4 或 FP4），必要时配合平滑/旋转或对敏感通道做保护。

###### 3. “4 Tile 对应 1 Bitmap” 的创新

在细粒度稀疏或非严格 2:4 稀疏中，若为每个极小数据块单独存元数据，索引开销会吃掉稀疏收益：

- 核心思想：把相邻的 4 个基本 Tile 归为一组，共用 1 份 Bitmap（位图） 来标记非零/有效元素或有效子块的位置。
- 优势：
  - 元数据压缩：Bitmap 体积远小于显式坐标索引，减少从 Global Memory 读取稀疏元数据的带宽消耗；
  - 对齐与掩码判定高效：加载 1 份 Bitmap 后，4 个 Tile 可按位掩码快速跳过零元素/无效计算，提升稀疏跳过效率。

###### 4. split key / double buffer / LSBD Pipeline

三者都是为了让访存、解码和计算重叠。具体含义以项目为准，下面按上方注意事项里的理解作答：

- **Split-K**：沿归约维 K 切给多个 CTA 并行，最后归约部分和。decode 时 M 很小，只靠 M、N 方向的 Tile 填不满所有 SM，Split-K 能把并行度补上。
- **Double Buffer**：Shared Memory（或寄存器）里开两套缓冲区交替使用：一套参与计算时，另一套异步预取下一块的数据、Bitmap 和 Scale，掩盖访存延迟。
- **LSBD Pipeline**：猜测是把加载（Load）、位图解析与解包（Decode）、矩阵计算和写回拆成多级流水，各 stage 错位执行，让 Tensor Core 尽量保持满载。面试前要换成项目里真实的阶段划分。

###### 5. M16N8K64 分块含义

M16N8K64 表示该矩阵乘分块在三个维度上的大小：

- M = 16：输出矩阵行方向分块大小（通常对应 16 个 Token / 行）；
- N = 8：输出矩阵列方向分块大小（通常对应 8 个输出通道 / 列）；
- K = 64：归约（内积）维度分块大小（一次规约跨 64 个元素）。
- 在 4-bit 输入下，K = 64 意味着单次 K 维分块包含 64 个 4-bit 元素（原始数据仅 32 字节/行），选择 M16N8K64 是在寄存器容量、Shared Memory 占用、线程映射粒度与 K 维累加次数之间做折中。

###### 6. 典型应用场景

- 大模型推理的线性层 / MLP / MoE 专家层：尤其是 Batch 较小或中等、访存带宽敏感的 Decode 阶段，以及权重稀疏化或激活稀疏化后的前馈网络（FFN）。
- 端侧 / 边缘或显存受限场景：在显存容量与带宽都紧张的设备上，通过 W4A4 + 稀疏压缩进一步降低权重与激活传输量，换取更高吞吐或更低延迟。

##### 五、笔试：Safe Softmax 及优化点

做法与 3.4 的代码题相同：先求最大值，再求 $\sum e^{x_i - \max}$，最后归一化。单行长度不超过几千时，可以一个 warp 或一个 block 处理一行：整行读入寄存器，只读一次 HBM；用 warp shuffle 依次做 max 归约和 sum 归约；最后写回。

### 3.6 蚂蚁 AI Infra 一面

> 团队主要做 LLM 推理的国产卡适配，偏华为卡方向。

1. MiniMax 最近有一些视频生成加速的工作，如果要做到 10～30 倍加速，你会怎么做？
2. 内部推理框架和 SGLang / vLLM 怎么看？
   - 为什么还要维护内部框架？
   - 内部定制和跟进社区怎么权衡？
3. 项目里遇到过什么比较难的问题？有没有难发现、难复现的问题？
4. 平时怎么用 AI Coding？
   - AI 写工程代码怎么看？
   - AI 写 Kernel 靠不靠谱？
5. 对 SGLang / vLLM 熟悉多少？看过哪些 feature？平时有没有实际用过？

**Q1 参考思路**：单一手段做不到 10～30 倍，需要多项收益相乘。

| 手段 | 收益量级 | 说明 |
|---|---|---|
| 步数蒸馏（consistency / DMD / 对抗蒸馏） | 5～10 倍 | 去噪步数从几十步降到 4～8 步，是收益最大的一项 |
| CFG 蒸馏或 CFG 并行 | 约 2 倍 | 去掉无条件分支的那次前向，或把两路放到两张卡上 |
| 稀疏 / 滑窗注意力（利用时空局部性） | 2～3 倍 | 视频 token 数巨大，attention 占主导 |
| 特征缓存（相邻去噪步复用中间特征） | 1.5～2 倍 | 相邻步的特征变化小 |
| 低比特（FP8 / INT8 的注意力与 GEMM） | 1.5～2 倍 | 如量化注意力 kernel |
| 序列并行（Ulysses / Ring）多卡 | 接近卡数 | 降低单请求延迟 |
| VAE 解码优化（分块、并行） | 视情况 | 长视频时 VAE 也会成为瓶颈 |

**Q2 内部框架与社区框架**：

- **为什么还要维护内部框架**：国产卡适配和私有算子在社区支持滞后；业务定制（内部模型结构、调度策略、多租户、监控与运维体系）；需要可控的稳定性和发布节奏；可以针对固定的几个模型做深度优化。
- **怎么权衡**：通用能力尽量跟进社区（新模型支持、PD 分离、投机解码等新特性）；硬件差异放进插件或后端抽象层（如 vLLM 的 platform plugin 机制），尽量不 fork 核心代码，减少分叉；有价值的改动回馈上游，降低每次 rebase 的成本；定期对比内部框架与社区版本的性能，差距大时考虑迁移。

**Q3 难发现、难复现的问题**：按"现象 → 复现条件 → 定位过程 → 根因 → 修复与防回归"讲。常见类型：

- 只在高并发或特定 batch 组合下出现的精度问题，如 KV Cache 越界写、block 被复用时未清理；
- 非确定性：atomicAdd 的累加顺序不同，或不同 batch size 走了不同的 kernel，导致结果不一致；
- 多卡通信的时序竞态或死锁；
- 内存泄漏，长时间运行后才 OOM；
- 编译器或驱动 bug。

重点讲定位手段：缩小复现条件、固定随机种子、加断言并 dump 中间结果、二分版本或 commit、与参考实现对拍。

**Q4 AI Coding**：

- **工程代码**：适合脚手架、测试、重构、胶水代码和查文档，效率提升明显；但接口设计、边界条件和并发正确性要人来把关，并用测试兜底。
- **Kernel**：能快速生成能跑的初版和常见模式（elementwise、reduction、简单 GEMM）；但高性能 kernel 依赖对硬件的精确理解（布局、流水、同步、bank conflict），AI 生成的代码常有隐蔽的正确性问题（边界、竞态）和性能问题。必须配合严格的数值对拍和 profiling，把 AI 当助手而不是作者。

**Q5 对 SGLang / vLLM 的熟悉程度**：说出具体看过、用过的 feature 和源码模块。vLLM：PagedAttention、continuous batching 调度器、prefix caching、chunked prefill、投机解码、CUDA Graph、V1 引擎架构（独立的 EngineCore 进程）。SGLang：RadixAttention、CPU 调度与 GPU 计算重叠的 overlap scheduler、PD 分离、DP Attention 与 EP、结构化输出（压缩有限状态机）。最好能讲一个自己读源码或改代码的具体例子。各引擎的架构和对比见第 11 章。

### 3.7 百度 AI Infra 一面

| 问题 | 要点 |
|---|---|
| DiT / 视频生成和 LLM 推理的优化重点有什么区别 | DiT 更像超长 Prefill：长序列 + 多步迭代，重点在计算和 Attention 优化；LLM 还有 Decode，涉及 KV Cache、调度等更多系统问题 |
| TP / SP / CP / EP 分别怎么切，通信开销是什么 | TP：切权重（单独 TP，或 TP 配合 SP），每层 all-reduce（见 1.2）；Ulysses SP：核心是 All-to-All，通信量小；Ring CP：KV 分片并沿 Ring 通信（两者见 2.2 详解 2）；EP：核心是 dispatch / combine（见 2.2 详解 1） |
| Prefill CP 和 Decode CP 有什么区别 | Prefill 可以沿 Ring 传 KV，边通信边计算；Decode 的历史 KV 很大，更适合保持 KV 分片不动，只通信小得多的 Q（见 2.2 的 DCP） |
| Prefill / Decode 的特点和优化方向 | Prefill 偏 compute-bound；Decode 偏 memory-bound，重点包括 KV Cache、调度等 |
| PagedAttention 解决什么问题 | KV Cache 分页管理，减少内存碎片 |
| Prefix Cache 是什么 | 命中相同前缀时复用已有的 KV Cache，减少重复的 Prefill 计算 |
| 量化的收益有哪些 | 提高 Tensor Core 计算吞吐；减少访存流量；降低显存占用，从而支持更长 context / 更大 batch |
| NVFP4 / MXFP4 / block-wise FP8 有什么区别 | 主要看数据格式、group size / block size、scale 格式和是否两级量化，见下表 |
| Roofline Model 怎么分析 kernel | 用算术强度（FLOPs / Bytes）对比硬件 ridge point（峰值算力 / 峰值带宽），低于 ridge point 为 memory-bound，高于为 compute-bound |
| HBM / Shared Memory 访存分别要注意什么 | 见下文「HBM / Shared Memory 访存要点」 |

**低比特格式对比**（本表是全书低比特格式的主讲位置）：

| 格式 | 元素格式 | Block 大小 | Scale 格式 | 说明 |
|---|---|---|---|---|
| MXFP4（OCP 标准） | E2M1 | 32 | E8M0（2 的整数次幂） | 单级 scale；scale 只能取 2 的幂，精度损失相对大 |
| NVFP4（NVIDIA） | E2M1 | 16 | E4M3，另加每个张量一个 FP32 全局 scale | 两级量化：block scale 用 FP8 表示更精细，FP32 全局 scale 把 block scale 拉回 E4M3 的可表示范围 |
| MXFP8（OCP 标准） | E4M3 / E5M2 | 32 | E8M0 | Blackwell 原生支持 block-scaled MMA |
| Block-wise FP8（DeepSeek-V3 式） | E4M3 | 激活 1×128，权重 128×128 | FP32 | Hopper 上靠软件在 CUDA Core 上乘 scale，并以 FP32 累加 |

**HBM / Shared Memory 访存要点**：

- **HBM（Global Memory）**：合并访存（一个 warp 的访问落在尽量少的 32B sector 内）；128-bit 向量化读写与地址对齐；保持足够多的在途请求（occupancy、ILP、TMA 多级流水）才能打满带宽；通过 tile 调度顺序和 swizzle 提高 L2 复用；通过融合和低比特减少总访存字节数。
- **Shared Memory**：避免 bank conflict（padding / swizzle，见 2.4 二面）；布局要与向量化读写和 `ldmatrix` 匹配；控制用量，以免压低 occupancy；读写之间正确同步（`__syncthreads` / mbarrier），多级缓冲避免读写同一个 stage。

### 3.8 通用推理服务与后端问题

**项目与认知**

1. 自我介绍
2. 聊一个你觉得最有技术含量的项目，重点讲你负责的基础设施或性能优化部分
3. 你理解的 AI Infra 到底在做什么，和纯业务后端有什么区别

**推理系统**

4. 一个推理请求从网关到返回第一个 token，全链路经过哪些环节
5. KV Cache 是什么，为什么推理服务里必须管它
6. 静态批处理和连续批处理的区别，为什么连续批处理吞吐更高
7. vLLM 的 PagedAttention 解决什么问题，和操作系统虚拟内存分页的思路像在哪里
8. GPTQ、AWQ、量化推理在生产里怎么权衡精度和延迟

**应用与微调**

9. 说一下你做过的 RAG 或 Agent 项目，检索链路怎么设计
10. LangGraph 和普通链式 Agent 相比，状态管理和循环控制强在哪
11. SFT 和 LoRA 分别解决什么问题，Multi-LoRA 在线推理怎么调度不同的适配器

**后端基础**

12. MySQL 联合索引最左匹配原则，什么情况下索引会失效
13. Redis 缓存击穿、穿透、雪崩分别怎么防，分布式锁用什么实现
14. Kafka 消费中途宕机、没提交 offset，会丢消息还是重复消费，怎么保证幂等
15. 线程池的核心参数，给一个突发流量场景让你调参数
16. 手撕：LRU Cache，要求 O(1) 读写（代码见 3.3）

#### 参考要点

| 题号 | 要点 |
|---|---|
| 1–2 | 自我介绍结构见 3.1 Q1。项目讲法：背景与目标 → 自己负责的部分 → 难点与方案（为什么这样选）→ 量化结果与测试口径 → 反思 |
| 3 | AI Infra 的目标是让模型训练和推理更快、更省、更稳，覆盖算子与编译、推理引擎、分布式训练、集群调度与存储、服务化。与业务后端的区别：核心资源是昂贵且显存受限的 GPU，关注 GPU 利用率以及吞吐 / 延迟 / 成本；负载以计算和带宽为主，请求耗时差异极大（几百毫秒到几分钟）且有状态（KV Cache）；需要懂硬件和模型结构，性能问题经常要下沉到 kernel 和通信层解决 |
| 4 | 网关（鉴权、限流）→ 路由 / 负载均衡（可做 cache-aware）→ 推理服务入口 → tokenizer / chat template → 调度器排队 → Prefill（可能 chunked，可能命中 prefix cache）→ 采样出首 token → detokenize → 流式返回（SSE）。TTFT = 排队 + Prefill + 网络与前后处理 |
| 5 | 缓存历史 token 的 K、V，避免每步重算；显存占用随 batch × 序列长度线性增长，直接决定并发上限，所以要做分配、回收、复用、驱逐和卸载（显存公式见 3.3，优化清单见 4.3） |
| 6 | 静态批处理要等整批里最长的请求结束才能换批，短请求占着槽位空转；连续批处理以每个 decode 迭代为调度粒度，完成即退出、新请求随时加入，GPU 一直满载（对比表见 6.8） |
| 7 | 解决 KV Cache 连续预分配造成的内部 / 外部碎片。类比：KV block 对应物理页，block table 对应页表，按需分配；还可以共享（前缀共享，beam search / 并行采样中的 copy-on-write）。vLLM 如何组 batch 见 3.1 Q7 |
| 8 | GPTQ 基于二阶信息逐列量化并补偿误差；AWQ 按激活幅值保护重要通道（原理见 4.4 Q8）。W4A16 在 decode（memory-bound）收益大，在 prefill（compute-bound）收益有限甚至变慢；W8A8 / FP8 在两个阶段都能受益（原因详见 6.4）。上线前在业务评测集上验证精度，并在目标 batch 区间压测延迟 |
| 9 | RAG 链路：文档解析 → 切块（按语义或文档结构，设置块大小与重叠）→ embedding 入向量库 → 查询改写（多路查询、HyDE）→ 混合检索（BM25 + 向量）→ 重排（cross-encoder）→ 拼接上下文生成 → 引用溯源。评估看召回率、MRR、答案忠实度；优化手段有元数据过滤、父子块（小块检索、大块送入上下文）、缓存。Agent 部分讲工具定义、规划与反思、记忆管理 |
| 10 | LangGraph 把 Agent 建模成有状态的图：显式的共享 state（有类型，可按字段定义合并方式）、节点与条件边，原生支持循环（"思考 → 调工具 → 观察"反复进行）、分支和并行；支持 checkpoint 持久化，因此可以中断恢复、人工介入（human-in-the-loop）和回溯调试。普通链式 Agent 是线性流程，状态靠隐式传参，循环和条件跳转需要自己手写 |
| 11 | SFT 让模型学会任务格式与能力；LoRA 用低秩增量降低微调成本。Multi-LoRA 推理：基座权重共享，适配器按需加载到显存池（LRU 换入换出），同一 batch 中的请求可以使用不同 LoRA，用 SGMV 类 kernel（Punica、S-LoRA）分段计算 |
| 12 | 联合索引 (a, b, c) 按 a → b → c 排序，查询必须从最左列开始连续使用。失效情形：跳过最左列；对索引列做函数运算或隐式类型转换；`LIKE '%x'` 前导通配；范围查询之后的列无法继续用于索引查找；`OR` 中包含非索引列 |
| 13 | 击穿（热点 key 过期）：互斥锁重建、逻辑过期；穿透（查询不存在的数据）：布隆过滤器、缓存空值；雪崩（大量 key 同时失效或 Redis 宕机）：过期时间加随机值、多级缓存、限流降级、集群高可用。分布式锁：`SET key value NX PX ttl`，释放时用 Lua 校验 value 后再删除；或用 Redisson（看门狗自动续期） |
| 14 | 不会丢，会重复消费（at-least-once）。幂等：消息带唯一 ID，消费端用唯一索引、去重表或 Redis SETNX 判重，或让业务操作本身幂等（如按状态机条件更新） |
| 15 | corePoolSize、maximumPoolSize、keepAliveTime、workQueue、threadFactory、RejectedExecutionHandler。任务先交给核心线程，核心线程满了进队列，队列满了再扩到最大线程数，仍然满就执行拒绝策略。突发流量：CPU 密集型线程数约为核数 + 1，IO 密集型可以更多；用有界队列防止 OOM；按峰值 QPS × 平均耗时估算需要的并发；配合限流与降级 |

### 3.9 推理方向面试：基础题与实习追问（CP / DCP）

> 原稿只有问题。从实习部分的追问看，候选人在推理框架里做过长上下文的 context parallel（Ring 与 All-Gather 两种 CP，以及 decode 阶段的 DCP），下面按这个背景给参考思路。实际回答时要换成自己项目里的数字和测试口径。

#### 面试题

**基础**

1. prefill 和 decode 分别是什么 bound
2. continuous batching 和离线组 batch 有什么区别
3. 投机解码加速的原理是什么
4. GQA 和 MHA 有什么区别
5. KV Cache 量化到 INT8 的收益和风险是什么

**实习追问**

6. Ring 和 All-Gather 有什么区别，各自的收益是什么
7. 收益分析过吗，主要是什么贡献的
8. 显存变小了，batch size 会变大吗
9. PP 的 bubble 是怎么测的
10. DCP 修改后如何确保精度
11. 4 种注意力机制在 layout 上有什么区别
12. （追问）不是有额外开销吗，如何取舍

#### 参考答案

##### 1. Prefill 和 Decode 分别是什么 bound

- **Prefill 是 compute-bound**：一次处理整段 prompt，线性层是 [S, d] × [d, d′] 的 GEMM，算术强度约等于 token 数（几百到几千），远高于 ridge point（H100 BF16 约 295 FLOP/B）；attention 的计算量随 S² 增长，也偏计算。
- **Decode 是 memory-bound**：每个请求每步只有 1 个 token，线性层退化成 GEMV（batch 为 B 时是很瘦的 GEMM），算术强度约等于 B，batch 到两三百之前都在等读权重；attention 读每条序列自己的 KV Cache，不能在请求之间复用，batch 再大也是 memory-bound。
- **推论**：prefill 靠算力优化（FP8、FlashAttention、更好的分块）；decode 靠少读字节（权重量化、KV 量化、GQA / MLA）和用大 batch 摊薄权重读取。详见 6.1，数量级估算见 8.7。

##### 2. Continuous batching 和离线组 batch 的区别

- **离线组 batch**（static batching）：一批请求一起进、一起出，生成过程中 batch 不变。短请求生成完后槽位空转，新请求要等整批结束；输入还要补齐到同样长度。
- **Continuous batching**：以每个 decode 迭代为调度粒度，请求结束立即退出、新请求随时插入；配合 PagedAttention 按需分配 KV，chunked prefill 把长 prompt 切块后与 decode 混排。GPU 一直满载，吞吐高得多，排队时间也短。
- 对比表见 6.8，vLLM 调度器的规则见 4.3。

##### 3. 投机解码加速的原理

- **为什么能快**：decode 是 memory-bound，大模型一次前向验证 k + 1 个 token 和生成 1 个 token 读的权重一样多，耗时几乎相同。
- **做法**：先用便宜的草稿（小模型、EAGLE / MTP 头、n-gram）猜 k 个 token，大模型一次前向并行验证，接受最长的正确前缀，再补一个 token。每步平均产出"接受数 + 1"个 token，成本只多了草稿和稍大的验证。
- **不损失质量**：按拒绝采样规则接受，输出分布与大模型完全相同；greedy 时逐 token 一致。
- **收益取决于**：接受率和草稿开销。batch 大到接近 compute-bound 时，验证多出来的 token 不再"免费"，加速比下降。
- 接受率、加速比公式和 tree attention 见 4.4 Q9，入门见 6.6。

##### 4. GQA 和 MHA 的区别

- **MHA** 每个 query head 有自己的 K、V head；**GQA** 把 H 个 query head 分成 G 组，每组共享一个 KV head；MQA 是 G = 1 的特例。
- **KV Cache 缩小 H / G 倍**，decode 时读的 KV 字节同样缩小，效果接近 MHA。例如 Llama-3-8B 有 32 个 query head、8 个 KV head，缩小 4 倍。
- **kernel 上**：把共享同一 KV 的多个 query head 拼在一起与这份 KV 做矩阵乘，decode attention 的算术强度提高 H / G 倍。
- 详见 6.3，各种 attention 的 KV 布局见本节第 11 题。

##### 5. KV Cache 量化到 INT8 的收益和风险

**收益**：

- **容量**：相对 BF16 减半，同样的显存能放 2 倍的"并发 × 上下文长度"，或者缓存更多前缀；
- **带宽**：decode attention 是 memory-bound，读的 KV 字节减半，长上下文时 attention 耗时接近减半；
- **传输**：PD 分离传 KV、把 KV 卸载到 CPU 或 SSD 的流量也减半。

**风险**：

- **精度**：K 有明显的离群通道（少数 channel 的幅值远大于其他），用整个张量一个 scale 会把其他通道的精度压没；V 的分布相对均匀。常见做法是 K 按 channel、V 按 token 量化（KIVI 的结论），或者按 head、按 token 分组，scale 动态计算。误差会在长上下文、长推理链上累积，短评测看不出来。
- **实现**：量化要融合进写 KV 的 kernel，反量化要在 attention kernel 里做（读进寄存器后转回 FP16 / BF16 再算）。如果 attention kernel 不支持，只能先反量化到临时缓冲区再算，带宽收益就没了。scale 本身也占显存，PD 分离和前缀缓存时 scale 要跟着 KV 一起走。
- **只对 decode 有用**：prefill 是 compute-bound，KV 量化帮不上，反而多了量化的开销。
- **INT8 与 FP8 的差别**：FP8（E4M3）自带指数，动态范围大，整个张量一个 scale 往往就够；INT8 是均匀刻度，对离群值更敏感，需要更细的量化粒度。

**怎么验证**：困惑度、长上下文评测（大海捞针、LongBench 一类）、业务任务的准确率；分别测只量化 K、只量化 V 的影响，定位误差主要来自哪边。

##### 6. Ring 和 All-Gather 的区别与收益

两者都是 context parallel：序列切成 N 份，每张卡持有自己那段 token 的 Q、K、V。难点是每个 query 要看到全部（因果时是之前的）K、V。

| | Ring | All-Gather |
|---|---|---|
| 通信方式 | N − 1 步，每步把一块 KV 点对点发给环上的下一张卡 | 一次 All-Gather 拿到全量 KV |
| 通信与计算重叠 | 算当前块时传下一块，可以完全掩盖 | 先通信再计算，同一层内难重叠（可以提前为下一层发起） |
| 显存 | 每步只多一块 KV | 要放下一整层的完整 KV（算完即释放） |
| 结果合并 | 每步得到部分结果，用 LSE 合并（2.2 详解 3） | 一次算完，不需要合并 |
| mask 与负载均衡 | 因果 mask 下各卡工作量不均，要按 zigzag 方式切分；文档内 mask 等复杂 mask 难处理 | 拿到全量 KV 后任意 mask 都好做 |
| 适合 | MHA、超长序列、通信能被计算掩盖时 | GQA / MQA（KV 比 Q 小得多，All-Gather 的数据量小）、序列不是极端长时 |

- **Ring 的收益**：省显存，通信可以全部藏在计算后面。代价是步数多；切得太细时每步的计算掩盖不住通信，互联延迟低才划算。
- **All-Gather 的收益**：实现简单、kernel 调用少、mask 灵活。Llama 3 训练选的就是 All-Gather 式 CP，理由正是 GQA 下 KV 小、通信暴露的时间短，以及要支持文档内 mask。
- Ulysses 和 DCP 的做法对比见 2.2 详解 2。

##### 7. 收益分析过吗，主要是什么贡献的

讲法是先拆端到端时间，再归因到具体项。以 decode 阶段的 DCP 为例（KV 按 token 切到 N 张卡上）：

1. **拆分**：用 nsys 看每一步的时间构成（attention、GEMM、通信、调度空隙），对比开启前后各项的变化。
2. **归因**：
   - **显存**：每张卡只存 1/N 的 KV。MLA 模型只有一份潜向量，没法按 head 切，TP 下每张卡都存一份完整的 KV；DCP 去掉了这个重复，KV 容量直接变成 N 倍。这通常是最大的收益来源：能同时容纳的请求变多，吞吐上去。
   - **计算**：每张卡的 decode attention 只读 1/N 的 KV，长上下文时 attention 耗时下降。
   - **代价**：每层多了通信（汇集 Q，交换部分输出和 LSE）和合并计算，单步延迟会略有上升。
3. **结论要带口径**：什么模型、多长的上下文、多大的并发下，吞吐提升多少、TPOT 变化多少、各项各占多少。主要贡献一般是"省下的显存换成了更大的 batch"，而不是单步变快。

##### 8. 显存变小了，batch size 会变大吗

不一定，要看原来的瓶颈在哪：

- **原来受限于 KV 容量**（调度器因为 KV block 不够而让请求排队或被抢占）：会变大。能容纳的并发约为"KV 可用显存 /（每 token 的 KV 字节 × 平均序列长度）"。
- **受限于配置**（`max_num_seqs`、`max_num_batched_tokens`）：不会自动变大，要同步调参数。
- **负载不够**（请求到达率低）：实际 batch 由流量决定，省下的显存用不上。
- **受限于 SLO**：batch 变大后每一步变慢、TPOT 上升，要在 TPOT 约束内选 batch。
- **已接近 compute-bound**：再加 batch 吞吐也不再增长（8.7）。

回答时要说清：省下的是哪部分显存（KV 还是权重），调度器实际的 batch 分布（监控正在运行的请求数）有没有变，吞吐和延迟各变了多少。

##### 9. PP 的 bubble 怎么测

- **理论值**：p 个 stage、m 个 micro-batch 时，GPipe 和 1F1B 的 bubble 比例为 (p − 1) / (m + p − 1)（推导见 4.4 Q5、7.1），先用它估一个下界。
- **实测方法**：
  1. **nsys 时间线**：抓每个 stage（每张卡）的时间线，统计一个训练 step（或一轮推理）里 GPU 没有计算 kernel 在跑的时间，bubble = 1 − Σ计算 kernel 时间 / step 墙钟时间。还要区分"在等 P2P 接收"和"纯空闲"。
  2. **打点画甘特图**：在每个 micro-batch 的前向、反向开始和结束处记录 CUDA event，把各 stage 的时间戳（对齐到 step 开始前 barrier 之后的同一起点）汇总成甘特图，bubble 一目了然。Megatron 的计时器会分别报告 forward-recv、backward-send 等等待时间，可以直接用。
  3. **对照实验**：全局 batch 不变，改 micro-batch 数 m，看 step 时间是否按 (m + p − 1) / m 的规律变化；或者与不切 PP 时的纯计算时间比较。
- **推理里的 PP**：没有反向，bubble 来自同时在途的 batch 数少于 stage 数，或者各 batch 大小不均，看各 stage 的 GPU 空闲时间和单步延迟。
- **实测比理论值大的常见原因**：各 stage 的计算量不均（首末 stage 还有 embedding 和 lm_head）、P2P 通信没有与计算重叠、CPU 调度跟不上。

##### 10. DCP 修改后如何确保精度

1. **算子级单测**：同一组 Q、K、V，分别用不切分的参考实现和 DCP 实现计算，比较输出（参考用 FP32，按相对误差设容差）。要覆盖的边界：序列长度不能被 N 整除；序列比 N 还短，某些卡分到 0 个 token，局部 LSE 是 −inf，合并时要特判，否则出 NaN；因果 mask；同一 batch 里长度差异很大；prefill 和 decode 混合的 batch。
2. **检查容易错的地方**：LSE 合并在 FP32 下做；RoPE 用 token 的全局位置，而不是分片内的位置；token 按交错或分块分配到各卡后，KV 写入的 slot mapping 与 block table 要一致。
3. **逐层对拍**：同一个 prompt，DCP = 1 与 DCP = N 逐层比较 attention 输出和 hidden state。正常误差是浮点求和顺序不同带来的量级（BF16 下约 1e-2 的相对误差）；误差突然变大的那一层就是 bug 所在。
4. **端到端**：greedy 解码比较生成的文本，前面一段应当一致（后面可能因浮点误差分叉，属于正常）；在 GSM8K、MMLU 等评测集和长上下文评测上比较准确率与困惑度，差异应在评测噪声以内。
5. **长度和调度路径要覆盖全**：bug 往往只在长上下文或特定长度边界出现，测试长度要扫到上限，还要覆盖抢占、前缀缓存命中等调度路径。

##### 11. 4 种注意力机制在 layout 上的区别

原稿没说是哪 4 种，这里按 MHA、MQA、GQA、MLA 回答，比较每个 token、每层的 KV Cache：

| | 缓存什么 | 每 token 每层的元素数 | 分页布局（以 FlashInfer 的 NHD 为例） |
|---|---|---|---|
| MHA | 每个 head 各一份 K、V | 2 × H × d | `[num_blocks, 2, block_size, H, d]` |
| GQA | G 个 KV head，每 H / G 个 query head 共享一个 | 2 × G × d | 同上，head 维从 H 变成 G |
| MQA | 只有 1 个 KV head | 2 × d | 同上，head 维为 1 |
| MLA | 低秩压缩后的潜向量 c_KV 加一段解耦的 RoPE key，所有 head 共享，K、V 不分开存 | d_c + d_R（DeepSeek-V3 为 512 + 64 = 576） | `[num_blocks, block_size, 576]` |

- **计算上**：MHA 按 head 并行；GQA / MQA 把共享同一份 KV 的多个 query head 拼成矩阵乘的 M 维，decode 的算术强度提高 H / G 倍；MLA 在 decode 时把 K 的上投影吸收进 Q、V 的上投影吸收进输出投影，attention 直接在 576 维的潜空间里算，形式上相当于一个 head 维很大的 MQA。
- **并行切分上**：MHA / GQA 的 KV 可以按 head 切给 TP 的各张卡，KV head 数少于 TP 度时要复制；MLA 只有一份潜向量，TP 下每张卡都存完整的一份，这正是 DCP 按 token 切 KV 的动机（第 7 题）。
- **如果问的是 attention 后端**（FlashAttention、FlashInfer、FlashMLA 等）：要点是各后端要求的 KV 布局不同（K、V 分开还是放在一起、block 大小、head 维在哪一维），换后端可能要换 cache 布局。

##### 12. 不是有额外开销吗，如何取舍

先承认开销，再给出判断方法：

- **开销**：每层每步多两次通信（汇集 Q，交换部分输出和 LSE），通信量与"batch × head 数 × head_dim"成正比，与上下文长度无关；另外还有合并计算和更多的 kernel 启动。单步延迟会增加多少取决于互联和层数，要实测。
- **收益**：每张卡存的 KV 和读的 KV 都只有 1/N，与上下文长度成正比。
- **盈亏点**：上下文越长、并发越受 KV 容量限制，越划算；短上下文、低并发、对延迟敏感的场景不开，或者用更小的 N。
- **怎么定**：在目标模型和真实流量下扫 N 和并发，画吞吐与 TPOT 的关系曲线，取满足 SLO 时吞吐最高的配置。通信放在 NVLink 域内，并尽量与其他计算重叠（比如与下一层的 GEMM 重叠，或者两个 micro-batch 交错执行）。

## 第 4 章 训练框架与分布式并行

### 4.1 字节跳动芯片部门训练方向一面

#### 面试题与过程记录

1. **融合算子**：为什么融合算子可以提升线性度？线性度怎么算？为什么要融合算子？（原作者认为这题需要再想想）
2. **精度**：怎么对比精度？精度问题怎么定位？
   - 原作者回答：算子接入后可能引入精度问题，比如某个算子的输入不连续（非 contiguous）。面试官追问：到底是加了一个 `contiguous()`，还是提了需求？
   - 面试官补充：PyTorch 的 storage 存的是一维数据，tensor 通过 size、stride 等元信息定义元素位置，所以一般直接 `contiguous()` 就好。
3. **通信**：知道 all-gather 的实现原理吗？有什么优化手段？
   - 面试官提示：可以每张卡一个分片，然后分块 gather。原作者问这是否相当于 CP 中把 all-gather 转成 P2P，面试官确认。
   - 常见的通信方式有哪些（NVLink、PCIe、RDMA 等）？项目用的什么通信？
4. **MoE**：MoE FC 的原理（原作者认为还需加强）。
5. **稳定性与显存**：OOM、通信超时、显存占用都怎么优化？
   - 原作者讲了 ZeRO、PP、EP、TP、CP；讲到 EP 时被要求讲 DeepEP（原作者认为还可以加强）。
   - 追问 FSDP 的实现与前反向流程，涉及参数 All-Gather、梯度归约与优化器状态分片。
   - 面试官补充：还有 GQA、KV Cache 优化、重计算（原作者其实讲了）。
6. **代码**：连续子数组和。

> 反馈：未通过。面试官认为资历和经验较浅，希望候选人的项目知识面更广。

#### 参考要点

| 问题 | 要点 |
|---|---|
| MoE FC 原理 | MoE 层把一个 FFN 换成 E 个专家 FFN 加一个 router：router 对每个 token 给 E 个专家打分（线性层 + softmax / sigmoid），取 top-k，token 只经过这 k 个专家，输出按路由权重加权求和。计算分三步：按专家 permute（把 token 按专家分组重排）→ grouped GEMM（每个专家一个 GEMM，M 维随 token 数变化）→ unpermute 并加权合并。EP 下 permute 前后各有一次 All-to-All（dispatch / combine）。工程优化：permute 与量化融合、grouped GEMM、用 capacity factor 限制每个专家的 token 上限、负载均衡损失 |
| 通信超时 | 先分清是真慢还是死锁。NCCL 超时多数是某个 rank 没进入同一个集合通信：代码分支不一致、某 rank 已 OOM 或异常退出、各 rank 的集合通信调用顺序不一致，或者数据加载、保存 checkpoint 让某个 rank 迟到。排查：`NCCL_DEBUG=INFO`；PyTorch 的 flight recorder（`TORCH_NCCL_TRACE_BUFFER_SIZE`）查看各 rank 卡在哪个 collective；`py-spy dump` 看 Python 栈；网络层检查 IB / RoCE 链路、拓扑和 `NCCL_SOCKET_IFNAME` 等配置。必要时调大超时，但要先找到根因 |
| 常见通信方式 | 节点内：NVLink / NVSwitch（每张卡数百 GB/s 量级）远高于 PCIe（Gen4 x16 单向约 32 GB/s，Gen5 约 64 GB/s）；节点间：InfiniBand 或 RoCE 的 RDMA（单网卡 200–400 Gb/s），GPUDirect RDMA 让网卡直接读写显存，不经过 CPU 内存；没有 RDMA 时走 TCP socket，带宽和延迟都差很多。NCCL 按拓扑自动选择 ring / tree 算法和通道数（各互联承载哪种并行、瓶颈在哪见 7.7） |
| DeepEP | 见 2.2 |
| 线性度 | 通常指多卡扩展效率：线性度 = N 卡吞吐 /（单卡吞吐 × N）。融合算子减少 kernel launch 和访存，单卡计算更高效、更稳定；把计算与通信融合（如 GEMM 与 reduce-scatter 重叠）还能减少暴露的通信时间，因此能提升扩展线性度 |
| 精度对比与定位 | 与基线（FP32 或原实现）在相同输入、相同种子下逐层比对输出和梯度：最大绝对误差、相对误差、cosine 相似度；训练层面对比 loss 曲线和 grad norm。定位时逐层 dump、二分查找第一个出现偏差的算子，再检查数据类型、累加精度、非连续输入和边界索引 |
| all-gather 原理与优化 | Ring：p−1 步，每步把收到的分片转发给下一个 rank，每卡发送 (p−1)/p 的数据，带宽最优（Ring AllReduce 的完整推导见 7.3）；树形或 recursive doubling 适合小消息（延迟低）。优化：分块流水；与计算重叠（如 FSDP 预取下一层参数）；按拓扑分层（节点内 NVLink、节点间 RDMA）；拆成 P2P 与计算交织 |
| FSDP 流程 | 参数、梯度和优化器状态都按 rank 分片（相当于 ZeRO-3）。前向：每层 all-gather 完整参数 → 计算 → 释放非本地分片；反向：再次 all-gather 参数 → 计算梯度 → reduce-scatter 梯度，各 rank 只保留自己的分片 → 用本地优化器状态更新本地参数分片。可预取下一层参数，与计算重叠。通信量比 DDP 多约 50%（见 4.3、4.4 Q5） |
| 显存优化手段 | ZeRO / FSDP 分片；TP / PP / CP / EP 切分模型与激活；激活重计算；混合精度；CPU offload；减小 micro-batch 并配合梯度累积；推理侧还有 GQA / MLA、KV Cache 量化与分页。先算显存账再按占比压，见 7.4、7.2 |
| 连续子数组和 | 若为"和为 k 的子数组个数"（LeetCode 560）：前缀和 + 哈希表计数，O(n)；若为最大子数组和：Kadane，见 1.3 |

### 4.2 拼多多 AI Infra 二面

1. **模型量化有哪些阶段？** 从准备模型与方案、准备校准集、运行统计，到确定量化参数、精度验证和部署，各阶段分别做什么？
2. **CP（Context Parallelism，上下文并行）是什么？** 如何把长序列分配给多张 GPU？Attention 为什么需要交换 KV 信息？主要解决什么显存瓶颈？
3. **SP（Sequence Parallelism，序列并行）是什么？** 它如何分摊激活存储？与 CP 有什么区别？为什么 Megatron 中通常需要配合 TP 使用？
4. **MoE 中，TP 切分为什么可能导致 Weight 与 Scale 不匹配？** 以局部维度 2112、量化块大小 128 为例，如何分析对齐问题，并通过调整并行策略、适配 kernel 或重新量化来解决？
5. **手撕：有效的括号字符串（LeetCode 678）**。字符串只包含 `(`、`)`、`*`，其中 `*` 可以替换为左括号、右括号或空串。如何判断是否存在合法替换？为什么只维护 low / high 就够了？

#### 参考要点

| 题号 | 要点 |
|---|---|
| 1 | 各步的原理见 1.6 Q4、1.1 Q4。① 确定方案：精度格式（W8A8 / W4A16 / FP8）、粒度、对称与否、哪些层跳过；② 准备校准集：覆盖真实分布，几百条量级；③ 运行统计：插入 observer 跑前向，收集激活范围或直方图；④ 确定参数：按校准算法计算 scale / zero-point，需要时使用 GPTQ / AWQ / SmoothQuant；⑤ 精度验证：逐层误差 + 任务指标，不达标就回退敏感层或调整方案；⑥ 部署：导出量化权重和 scale，选择 kernel，压测性能 |
| 2 | CP 沿序列维把 token 切给多张卡，所有层的激活都按序列切分。Attention 中每个 query 要看到所有（因果下为之前的）key / value，所以要交换 KV（Ring 传 KV 或 All-Gather KV），或者交换 Q（DCP，三种做法详见 2.2 详解 2）。主要解决长序列下激活显存和 attention 计算随序列长度增长的问题 |
| 3 | Megatron SP 是 TP 的补充（见 1.2 第 7 节）：TP 区域之外的 LayerNorm、Dropout、残差等激活原本在每张 TP 卡上完整保存，SP 把这些区域沿序列维切分，激活显存再降为 1/p；同时把 TP 的 all-reduce 拆成 reduce-scatter + all-gather，通信总量不变。因此它依附于 TP 组使用。CP 则对包括 attention 在内的所有层切序列，可以与 TP 独立组合 |
| 4 | 2112 = 16.5 × 128，本身就不是 128 的整数倍；TP=2 切分后每卡 1056 = 8.25 × 128，量化块会跨越分片边界，权重分片与 scale 分片对不上。分析方法：检查切分维度上每卡的分片大小是否为 block size 的整数倍。解决：① 调整并行策略（换 TP 度，或该层改用 EP / 复制而不切分）；② kernel 支持按元素偏移索引 scale，或沿切分维 padding 到 128 的倍数；③ 按切分后的布局重新量化（让 block 边界与分片边界对齐，或换用更小的 block） |
| 5 | 维护"未匹配左括号数"的可能区间 [low, high]：遇 `(` 两者加 1；遇 `)` 两者减 1；遇 `*` 则 low 减 1、high 加 1。若 high < 0 立即返回失败；low 与 0 取 max。结束时 low == 0 即可行。所有可达的未匹配数构成一个连续区间（每个 `*` 只让取值加 1、减 1 或不变），所以只需维护上下界 |

### 4.3 沐曦 AI 工程师面试

> 部门为 PDEA，方向涉及训练、推理、算子与 Agent。原作者收到 offer 后未接受。

| 轮次 | 问题 |
|---|---|
| 技术一面 | ① KV Cache 优化有哪些；② 稀疏注意力机制、MLA；③ vLLM 和 ONNX Runtime 的区别；④ 项目细节 |
| 技术二面 | ① vLLM scheduler 机制；② FSDP（ZeRO-3）相比 ZeRO-1 通信增加了什么；③ 岗位需要根据硬件迭代训推框架，这也是目前主要的工作难点 |
| HR 面 | 后续流程（如通过后发意向的时间）、兴趣爱好等 |

#### 参考要点

- **KV Cache 优化有哪些**（全书的完整清单，其他场次只列要点）：
  1. 结构上减少每个 token 的 KV：GQA / MQA、MLA、跨层共享、滑窗注意力（SWA）、与线性注意力混合；
  2. 管理：PagedAttention 分页、prefix / radix cache 复用、chunked prefill；
  3. 压缩：KV 量化（FP8 / INT8 / INT4），token 驱逐（H2O、SnapKV，StreamingLLM 的 attention sink + 滑窗）；
  4. 卸载与分层存储：offload 到 CPU 内存或 SSD（HiCache、LMCache）；
  5. 分布式：PD 分离时传输 KV，CP 下分片存储。
- **稀疏注意力与 MLA**：稀疏注意力让每个 query 只关注部分 key，计算量从 O(N²) 降到约 O(N·k)。分固定模式（滑窗、block-sparse、dilated，如 Longformer、BigBird）和动态选择（DeepSeek 的 DSA 用轻量 indexer 为每个 query 选 top-k token；NSA 把压缩、选择和滑窗三路结合）。MLA 是另一条路线：不减少关注的 token，而是把 KV 压缩成低秩 latent，缓存量大幅下降，配合矩阵吸收实现高效 decode（见 3.2 Q13–Q14 和第 5 章）。
- **vLLM vs. ONNX Runtime**：vLLM 是面向 LLM 的推理服务引擎，核心是 PagedAttention、连续批处理、调度、分布式并行和 OpenAI 兼容服务；ONNX Runtime 是通用的计算图推理运行时，以 ONNX 图为输入，通过 Execution Provider 接入不同硬件，重在跨平台执行计算图，不负责请求调度和 KV Cache 管理。
- **vLLM scheduler**：每个迭代从 waiting / running 队列中挑选请求，受 token budget（`max_num_batched_tokens`）、序列数上限和 KV block 余量约束；优先保证正在 decode 的请求，KV 不足时抢占（重算或换出）；chunked prefill 把长 prompt 切块，与 decode 混合调度；V1 中不再区分 prefill / decode 阶段，统一为"每个请求本轮计算多少个 token"。
- **ZeRO-3 相比 ZeRO-1 的通信**：ZeRO-1 只分片优化器状态，通信量与 DDP 相同（梯度 reduce-scatter + 参数 all-gather，约 2Ψ，Ψ 为参数量）。ZeRO-3 还分片参数，前向、反向各需要 all-gather 一次参数，再加上梯度 reduce-scatter，通信量约 3Ψ，增加约 50%；而且通信分散在每一层、处在关键路径上，需要预取来重叠。各 stage 每卡省多少显存见 7.2。

### 4.4 字节跳动大模型算法一面

> 本场偏算法岗，原稿只有题目，以下答案为整理补充。

#### Q1 推导 FlashAttention 的 online softmax 与反向重计算，说明其 HBM 访存复杂度，以及为何不改变数学结果

**前向（online softmax）**：对一行 query，按块遍历 K、V，维护运行最大值 $m$、指数和 $\ell$ 和未归一化输出 $\tilde O$。处理第 $j$ 块（分数 $s_j = q K_j^\top / \sqrt d$）时：

$$m' = \max(m, \max s_j),\quad \ell' = e^{m - m'}\ell + \textstyle\sum e^{s_j - m'},\quad \tilde O' = e^{m - m'}\tilde O + e^{s_j - m'} V_j$$

遍历完后 $O = \tilde O / \ell$，并为每行保存一个 $\text{LSE} = m + \log \ell$。代码见 1.6 Q7。

**反向（重计算）**：前向不保存 $N \times N$ 的 $S$ 和 $P$，只保存 $O$ 和 LSE。反向时按块重新计算 $S = QK^\top/\sqrt d$，并用 $P = \exp(S - \text{LSE})$ 直接恢复已归一化的概率，然后：

$$dV = P^\top dO,\quad dP = dO\, V^\top,\quad dS = P \odot (dP - D),\quad dQ = dS\, K / \sqrt d,\quad dK = dS^\top Q / \sqrt d$$

其中 $D_i = \text{rowsum}(dO \odot O)_i$。它等于 $\sum_j P_{ij}\, dP_{ij}$，是 softmax 反向 $dS = P \odot (dP - \text{rowsum}(P \odot dP))$ 的高效算法，只需 O(N) 的额外存储。

**HBM 访存**：设序列长 $N$、head dim $d$、SRAM 大小 $M$。标准实现要把 $S$、$P$ 写回再读出，HBM 访存为 $\Theta(Nd + N^2)$；FlashAttention 为 $\Theta(N^2 d^2 / M)$，而 $d^2$ 通常比 $M$ 小好几倍，所以访存大幅减少；额外显存从 $O(N^2)$ 降到 $O(N)$。重计算多花了约一次 $QK^\top$ 的 FLOPs，但 attention 受带宽限制，省下的 HBM 读写远多于多算的时间。

**为什么结果不变**：重缩放依据的是恒等式 $e^{s - m_{\text{old}}} \cdot e^{m_{\text{old}} - m_{\text{new}}} = e^{s - m_{\text{new}}}$，只改变计算顺序和分块方式，没有任何近似；与标准 attention 的差别只来自浮点舍入的顺序。这一点与稀疏注意力、线性注意力等近似方法不同。

#### Q2 证明 RoPE 点积只依赖相对位置；解释 NTK-aware、YaRN 外推的频域缩放本质与失效场景

**证明**：把 $d$ 维向量两两配对看成复数，第 $i$ 对的频率为 $\theta_i = b^{-2i/d}$（$b = 10000$）。位置 $m$ 的 query 与位置 $n$ 的 key 分别乘以旋转因子：$\tilde q_m = q\, e^{\mathrm{i} m\theta}$，$\tilde k_n = k\, e^{\mathrm{i} n\theta}$。两者的点积为

$$\langle \tilde q_m, \tilde k_n \rangle = \text{Re}\sum_i q_i\, \bar k_i\, e^{\mathrm{i}(m - n)\theta_i}$$

只与 $m - n$ 有关。矩阵形式下 $R_m^\top R_n = R_{n-m}$，因为旋转矩阵正交，且 $R_a R_b = R_{a+b}$。

**外推为什么失败**：超过训练长度后，低频维度的旋转角 $(m-n)\theta_i$ 进入训练时从没见过的范围（高频维度在训练中已经转过很多圈，各种角度都见过），模型在这些角度上的行为是分布外的。

**几种频域缩放方法**（扩展倍数 $s = L_{\text{new}} / L_{\text{train}}$）：

- **位置插值（PI）**：$m \to m / s$，所有频率统一压缩。不再越界，但高频维度的分辨率也被压缩，相邻 token 更难区分，需要微调。
- **NTK-aware**：不改位置，改底数 $b \to b \cdot s^{d/(d-2)}$。效果是高频维度几乎不变（保留局部分辨率），最低频维度相当于被插值 $s$ 倍——高频外推、低频内插，是一种非均匀的频域缩放。
- **YaRN**：按维度分段处理（NTK-by-parts）。比较每个维度的波长 $\lambda_i = 2\pi/\theta_i$ 与训练长度：波长远小于训练长度的维度不缩放，波长超过训练长度的维度完全插值，中间线性过渡；再加一个注意力温度修正（logits 乘以 $(0.1 \ln s + 1)^2$），补偿插值后注意力分布变平的问题。少量微调即可扩展到数倍长度。

**失效场景**：扩展倍数过大时局部分辨率损失明显；不微调时一般只能可靠扩展 2–4 倍；Dynamic NTK 随长度改变底数，已缓存的 key 是用旧底数旋转的，与新 query 不一致；需要精确检索长文中间内容的任务（大海捞针、多跳推理）仍会退化；训练与推理的缩放设置不一致。

#### Q3 比较 MHA / MQA / GQA 在 KV Cache、算术强度、并发吞吐上的差异，并给出分组数的选择依据

设 query head 数为 $h$、KV head 数（组数）为 $g$、head dim 为 $d$：

| | MHA | GQA（g 组） | MQA |
|---|---|---|---|
| KV head 数 | h | g | 1 |
| 每 token 每层的 KV 元素数 | 2hd | 2gd | 2d |
| Decode 时每读 1 个 KV 元素对应的乘加次数 | 1 | h/g | h |
| 质量 | 最好 | 接近 MHA | 有明显下降，训练也更不稳 |

- **KV Cache**：容量缩小 h/g 倍，同样的显存可以支持更多并发或更长上下文。
- **算术强度与吞吐**：decode 时 attention 受带宽限制。一个 KV head 被 h/g 个 query head 共享，读一次 KV 能做 h/g 倍的计算，每步读取的字节数减少，decode 吞吐提升。kernel 上通常把同组的多个 query head 打包成 MMA 的 M 维（FlashDecoding、FlashInfer 的做法），否则 M=1 填不满 Tensor Core。
- **质量**：GQA 取 g=8 时质量接近 MHA。也可以把已有 MHA 模型的 KV head 按组取均值，再用约 5% 的预训练算力 uptrain 成 GQA。
- **分组数的选择依据**：① 质量与 KV 显存之间的平衡；② g 最好是 TP 度的整数倍，否则 KV head 要在多卡间复制（常见 g=8，对应单机 8 卡）；③ h/g 与 kernel 的 tile 大小对齐，便于打包 query head；④ 目标场景——长上下文、高并发更需要小的 g。

#### Q4 MoE 中 top-k 路由、负载均衡损失、专家容量与 token drop 如何共同影响训练稳定性？如何诊断路由坍缩？

- **top-k 路由**：$g = \text{softmax}(W_r x)$（或 sigmoid），选出 top-k 专家，权重可以再归一化；输出 $y = \sum_{i \in \text{topk}} g_i E_i(x)$。
- **负载均衡损失**（Switch Transformer）：$L_{\text{aux}} = \alpha E \sum_i f_i P_i$，$f_i$ 为路由到专家 $i$ 的 token 比例，$P_i$ 为 router 给专家 $i$ 的平均概率，均匀分配时最小。α 太大损害主任务质量，太小则负载失衡。DeepSeek-V3 改用无辅助损失的方法：给每个专家的打分加一个只用于选 top-k 的偏置，按负载动态调整。
- **专家容量与 token drop**：容量 $C = \text{capacity\_factor} \times T k / E$，超出容量的 token 被丢弃（只走残差）。丢弃会损失信息，而且训练与推理（推理通常不丢）不一致；capacity factor 越大丢得越少，但 padding 浪费越多。MegaBlocks 等 dropless 实现可以完全不丢 token。
- **对稳定性的影响**：负载失衡时，过载的专家大量丢 token，冷门专家得不到梯度；router logits 过大时 softmax 在 bf16 下数值不稳定，ST-MoE 用 router z-loss（惩罚 $(\log\sum_i e^{z_i})^2$）抑制，router 也常在 FP32 下计算。
- **路由坍缩**：少数专家拿到大部分 token，训练得更充分、更容易再被选中，形成正反馈，其他专家"饿死"。
  - **诊断**：按 step 统计每个专家的 token 数分布和路由熵；观察 aux loss、被丢弃 token 的比例、长期拿不到 token 的"死专家"；看 router logits 的幅值；看专家权重之间的相似度（专家是否趋同）。
  - **缓解**：增大均衡损失权重或使用偏置均衡；router 加噪声（noisy top-k）；改用 expert-choice 路由；加 z-loss；降低 router 学习率；训练初期施加更强的均衡约束。

#### Q5 推导 3D 并行下 TP、PP、DP、ZeRO 的通信量，并分析 PP bubble 与 micro-batch 的关系

设每张卡持有的参数量为 Ψ（3D 并行下为总参数量 / (t·p)），每层激活大小为 $B S H$，TP 度为 t。按 ring 算法统计每张卡每步的发送量：

| 并行方式 | 通信内容 | 通信量 |
|---|---|---|
| DP | 梯度 all-reduce | ≈ 2Ψ·(d−1)/d ≈ 2Ψ |
| ZeRO-1 / 2 | 梯度 reduce-scatter + 参数 all-gather | ≈ 2Ψ，与 DP 相同 |
| ZeRO-3 | 前向、反向各 all-gather 一次参数 + 梯度 reduce-scatter | ≈ 3Ψ，是 DP 的 1.5 倍 |
| TP（Megatron） | 每层前向 2 次、反向 2 次 all-reduce，每次大小为 BSH | 每层 ≈ 4 × 2(t−1)/t × BSH；与激活成正比，与参数量无关 |
| PP | 相邻 stage 之间点对点发送激活（前向）和激活梯度（反向） | 每个 micro-batch ≈ 2 × $b_m S H$，很小 |

- **布局原则**：TP 通信最频繁且在关键路径上，放在节点内 NVLink；PP 只有点对点小消息，可以跨节点；DP 在最外层，梯度通信可以与反向计算重叠。
- **PP bubble**：p 个 stage、m 个 micro-batch 时，GPipe 与 1F1B 的气泡时间占总时间的比例都是

$$\text{bubble} = \frac{p - 1}{m + p - 1}$$

  （Megatron 论文按"气泡时间 / 理想计算时间"定义，为 $(p-1)/m$。）所以 m 要远大于 p；但全局 batch 固定时，m 增大意味着每个 micro-batch 变小，GEMM 效率下降，需要折中。1F1B 的气泡与 GPipe 相同，但同时在飞的 micro-batch 从 m 个降到 p 个，激活显存大幅减少。交错式 1F1B（每卡 v 个虚拟 stage）把气泡降到 $(p-1)/(v m)$，代价是点对点通信增加 v 倍。Zero Bubble 把反向拆成"对输入求梯度"和"对权重求梯度"两部分，用后者填充气泡。

#### Q6 完整写出 PPO 在 RLHF 中的目标函数，解释 GAE、KL 惩罚、reward hacking 与 critic 偏差的相互作用

**涉及四个模型**：策略 $\pi_\theta$（从 SFT 初始化）、参考模型 $\pi_{\text{ref}}$（冻结的 SFT 模型）、奖励模型 $r_\phi$、价值模型（critic）$V_\psi$。

**总目标**：

$$\max_\theta\ \mathbb{E}_{x \sim D,\, y \sim \pi_\theta}\big[r_\phi(x, y)\big] - \beta\, \text{KL}\big(\pi_\theta(\cdot|x)\,\|\,\pi_{\text{ref}}(\cdot|x)\big)$$

**按 token 计算的奖励**（KL 惩罚放进奖励里，奖励模型分数只在最后一个 token 给出）：

$$r_t = -\beta \log\frac{\pi_\theta(a_t|s_t)}{\pi_{\text{ref}}(a_t|s_t)} + \mathbb{1}[t = T]\cdot r_\phi(x, y)$$

**GAE 优势估计**：

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t),\qquad \hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l}$$

价值目标为 $\hat R_t = \hat A_t + V(s_t)$，LLM 场景常取 $\gamma = 1$。

**PPO 裁剪目标**（$\rho_t = \pi_\theta(a_t|s_t) / \pi_{\theta_{\text{old}}}(a_t|s_t)$）：

$$L^{\text{CLIP}} = \mathbb{E}_t\big[\min\big(\rho_t \hat A_t,\ \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, \hat A_t\big)\big]$$

总损失为 $-L^{\text{CLIP}} + c_1 \big(V_\psi(s_t) - \hat R_t\big)^2 - c_2 \cdot \text{entropy}$。

**相互作用**：

- **GAE 的 λ**：λ 小则更依赖 critic，方差小但偏差大；λ 大则更依赖实际回报，偏差小但方差大。奖励只在最后一个 token 给出，critic 要学会每个位置的价值，训练初期估计不准。
- **critic 偏差**：critic 有偏会让优势的符号或大小出错，把策略推向错误方向；critic 通常从奖励模型或 SFT 模型初始化，需要预热。GRPO 去掉 critic，用同一 prompt 多次采样的组内奖励标准化作为优势，正是为了规避 critic 偏差并节省显存。
- **KL 惩罚**：限制策略偏离参考模型，既防止语言能力退化，也抑制 reward hacking；β 太大学不到东西，太小容易被奖励模型的漏洞带偏。常用自适应 KL 控制器，把 KL 维持在目标值附近。
- **reward hacking**：策略利用奖励模型的缺陷拿高分（回答变长、谄媚、重复套话、格式投机），表现为奖励分持续上升而人工评估或 held-out 指标下降，同时 KL 快速增长。缓解：奖励模型集成、长度惩罚、奖励归一化与裁剪、按 KL 提前停止、用新数据迭代更新奖励模型。

#### Q7 从数学上讨论 DPO 与 PPO 的等价条件、偏好数据假设，以及 DPO 的常见失败模式

**推导**：KL 正则化的 RL 目标 $\max_\pi \mathbb{E}[r(x,y)] - \beta\,\text{KL}(\pi \| \pi_{\text{ref}})$ 有闭式最优解

$$\pi^*(y|x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y|x)\exp\big(r(x,y)/\beta\big)$$

反解得 $r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$。代入 Bradley-Terry 偏好模型 $P(y_w \succ y_l) = \sigma\big(r(y_w) - r(y_l)\big)$ 后 $Z(x)$ 相互抵消，得到 DPO 损失：

$$L_{\text{DPO}} = -\mathbb{E}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\Big)\Big]$$

**与 PPO 等价的条件**：两者优化同一个 KL 正则化目标且 β 相同；偏好确实由 BT 模型生成（存在一个标量潜在奖励），PPO 用的奖励模型是同一份数据上的 BT 最大似然解；策略族足以表示 $\pi^*$；数据覆盖充分，PPO 能优化到全局最优。满足这些条件时，两者的最优解相同。

**偏好数据的假设**：偏好可以用一个标量奖励解释（满足传递性，没有循环偏好）；标注噪声服从 logistic 形式；理论上数据应当从 $\pi_{\text{ref}}$ 采样，与参考模型的分布一致。

**常见失败模式**：

- **离线、off-policy**：数据不是当前策略生成的，存在分布偏移，也没有探索。
- **chosen 和 rejected 的概率一起下降**：损失只看两者之差，差值在变大，但 $y_w$ 的似然也在下降，概率质量流向数据之外的回答。
- **过拟合偏好数据**：偏好近乎确定时，最优解要求对数概率比趋于无穷，KL 正则实际上不起作用（IPO 针对这一点做了改进）。
- **长度偏差**：chosen 往往更长，模型学会变长（SimPO 等做了长度归一化）。
- **对 β 和标注噪声敏感**。

改进方向：IPO、KTO、SimPO，以及在线 / 迭代 DPO（用当前策略采样后重新标注）。

#### Q8 解释 GPTQ 的 Hessian 近似与误差补偿、AWQ 的激活感知缩放、SmoothQuant 的数学变换，以及各自的适用边界

**GPTQ（只量化权重）**：

- 逐层目标 $\min_{\hat W}\|WX - \hat W X\|_2^2$。每一行可独立求解，Hessian 为 $H = 2XX^\top$，由校准数据得到，各行共享。
- 源自 OBS / OBQ：量化第 q 列后产生误差，用剩余未量化的列补偿：$\delta_F = -\frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}}\,(H^{-1})_{:,q}$，再把第 q 列从 Hessian 中消去。
- GPTQ 的加速：所有行使用相同的列顺序，使 $H^{-1}$ 的更新可以共享；以 128 列为一块做 lazy batch 更新，提高计算密度；用 $H^{-1}$ 的 Cholesky 分解保证数值稳定，并在对角线加阻尼。百亿参数级模型几个小时即可量化完。
- 适用边界：适合 3–4 bit 的 weight-only 量化；依赖校准数据，可能过拟合校准分布；act-order（按激活大小排序量化）精度更好，但和 group-wise scale 结合时会让 kernel 访问 scale 变得不规则。

**AWQ（只量化权重）**：

- 观察：约 1% 的显著权重通道决定了精度，而显著性应按**激活幅值**而不是权重幅值来判断。
- 把这些通道保留为 FP16 会形成混合精度，对硬件不友好。AWQ 改为按输入通道缩放：$Q(w \cdot s) \cdot (x / s)$，放大显著通道后，它们的相对量化误差变小。
- 缩放系数 $s = s_x^\alpha$（$s_x$ 为每个输入通道的平均激活幅值），在 $\alpha \in [0, 1]$ 上网格搜索，使量化后的输出误差最小。不需要反向传播和重建，所以不容易过拟合校准集，泛化更好。
- 适用边界：4 bit group-wise 权重量化效果好；在 2–3 bit 极低比特下不如 GPTQ 这类重建方法（两者可以叠加使用）；不处理激活量化。

**SmoothQuant（W8A8）**：

- 观察：激活在固定的几个通道上有离群值（各 token 一致），难以量化；权重分布平滑，容易量化。
- 等价变换：$Y = (X\,\text{diag}(s)^{-1})\,(\text{diag}(s)\,W)$，其中 $s_j = \max|X_j|^\alpha / \max|W_j|^{1-\alpha}$，迁移强度 α 常取 0.5，把激活的量化难度部分转移给权重。$s$ 可以离线折叠进前一层的 LayerNorm 或线性层，推理时没有额外开销。
- 适用边界：面向 8 bit；4 bit 激活时离群值过于严重，需要旋转类方法（QuaRot、SpinQuant 用正交变换打散离群值）；α 需要按模型调；前一层无法吸收 scale 时会引入额外开销。

#### Q9 分析 speculative decoding 的接受率、加速比与 draft model 的选择；tree attention 如何保证并行验证的正确性？

**接受规则**：草稿模型按分布 $q$ 提出 token $x$，以概率 $\min\big(1, p(x)/q(x)\big)$ 接受；被拒绝时从 $\text{norm}\big(\max(0, p - q)\big)$ 重新采样。可以证明最终输出的分布严格等于目标模型的分布 $p$。

**接受率**：单个 token 的期望接受率 $\alpha = \sum_x \min\big(p(x), q(x)\big) = 1 - \text{TV}(p, q)$，草稿分布越接近目标分布越高。

**加速比**：每轮草拟 γ 个 token，假设各位置独立、接受率都为 α，每轮期望产出

$$\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

设草稿模型单步耗时是目标模型的 c 倍。decode 受带宽限制，验证 γ+1 个 token 的耗时约等于目标模型单步，所以加速比约为

$$\text{speedup} \approx \frac{1 - \alpha^{\gamma + 1}}{(1 - \alpha)(\gamma c + 1)}$$

**草稿模型的选择**：α 要高（同系列模型、蒸馏得到的模型，tokenizer 必须一致）；c 要小（参数量小一两个数量级，或者用复用目标模型隐藏状态的草稿头：Medusa、EAGLE、MTP）；γ 需要调：$\alpha^\gamma$ 衰减很快，γ 过大会浪费草稿计算。大 batch 下系统接近算力瓶颈，验证不再"免费"，加速比会明显缩小。

**tree attention 如何保证正确**：草稿给出一棵候选树（每个位置有多个分支），把树上所有节点展平成一个序列，一次送入目标模型。注意力 mask 设为：每个节点只能看到已缓存的前缀和自己在树上的祖先；位置编码按节点深度给出。这样每个节点的计算结果与它所在的那条线性路径单独计算时完全一致，一次前向就得到所有分支上每个位置的目标分布。然后按接受规则沿树找出被接受的最长路径（采样时使用多候选的拒绝采样，输出分布仍然不变），保留这条路径的 KV，丢弃其他分支。

#### Q10 比较 Ring Attention、序列并行、attention sink、位置插值在长上下文中的原理、代价与组合方式

| 方法 | 原理 | 代价 | 解决什么 |
|---|---|---|---|
| Ring Attention | 序列切到 P 张卡，每卡持有一段 Q；KV 块沿环传递，每卡逐块计算并用 online softmax 合并 | 每卡累计要接收全部 KV；单块计算时间不小于传输时间才能完全掩盖通信；结果精确 | 训练 / prefill 的显存与计算按卡数线性分摊 |
| 序列并行（Ulysses） | All-to-All 把"按序列切"转成"按 head 切"，每卡对部分 head 计算完整序列的 attention | 每卡通信量约 O(N·d / P)，比 Ring 少；并行度受 head 数限制（GQA 下受 KV head 数限制） | 同上；常见做法是节点内用 Ulysses、跨节点用 Ring（USP） |
| attention sink | 开头几个 token 无论语义如何都会吸收大量注意力（softmax 需要一个地方放多余的概率）；StreamingLLM 保留前约 4 个 token 的 KV 加最近窗口，即可稳定地流式生成任意长度 | 窗口外的内容被遗忘，不是真正的长上下文，无法检索中间内容 | 推理显存有界的流式生成；训练时也可以加可学习的 sink（gpt-oss 每个 head 有可学习的 sink 项） |
| 位置插值 | 见 Q2（PI、NTK-aware、YaRN） | 需要少量微调；倍数过大时局部分辨率下降 | 让模型本身能理解更长的位置 |

Ring、Ulysses 与推理侧的 DCP 的通信方式对比见 2.2 详解 2。

**组合方式**：位置插值 / YaRN 让模型"能看懂"长上下文；Ring / Ulysses 分摊长序列训练和 prefill 的显存与计算；每张卡内部用 FlashAttention；推理时如果不需要完整上下文，可以用 sink + 滑窗把 KV 限制在固定大小。

#### Q11 bf16 训练中 attention logits 溢出如何发生？softmax、LayerNorm / RMSNorm、初始化与残差缩放如何影响稳定性？

- **问题出在哪里**（各浮点格式的范围与精度见 8.6）：bf16 的指数位与 FP32 相同（最大约 3.4×10³⁸），真正溢出很少见；FP16 最大只有 65504，未缩放的 $QK^\top$ 或未减最大值的 exp 很容易溢出。bf16 的主要问题是**精度**：只有 8 位有效位（约 2–3 位十进制有效数字）。训练中 query / key 的范数会持续增长（ViT-22B 报告过 attention logit growth），logits 变得很大，softmax 接近 one-hot，注意力熵坍缩，进而梯度消失或出现 loss spike；logits 很大时 bf16 的舍入误差也被放大。
- **softmax**：始终减去行最大值（safe softmax），exp 与求和在 FP32 中计算；乘以 $1/\sqrt{d}$ 让初始化时 logits 的方差约为 1。
- **LayerNorm / RMSNorm**：均值与平方和在 FP32 中计算，否则 FP16 会溢出、bf16 会损失精度。Pre-Norm 训练更稳，但残差流本身不做归一化，幅值随深度增长；Post-Norm 的深层梯度不稳定。**QK-Norm**（对 q、k 先归一化再做点积）直接给 logits 设了上界，ViT-22B、OLMo 2、Qwen3 等都在用；Gemma 2 用 logit soft-capping（$c \cdot \tanh(x / c)$）。
- **初始化与残差缩放**：初始化标准差取小值（如 0.02），输出投影再按 $1/\sqrt{2L}$ 缩放（GPT-2 的做法），避免残差流随层数累积变大；DeepNorm 对残差分支做缩放；μP 让不同宽度的模型保持一致的激活尺度。输出层加 z-loss（PaLM 的做法），让 $\log Z$ 保持在 0 附近。
- **工程手段**：监控每层最大 attention logit、激活范数和梯度范数；梯度裁剪；出现 loss spike 时回滚并跳过对应数据；适当降低学习率或调大 Adam 的 ε。

#### Q12 代码题：实现 GQA 推理的 KV Cache 更新与 attention 计算，要求支持 batch、变长序列和 past_key_values

思路：每层一个预分配的缓存 `[B, H_kv, S_max, D]`，并记录每条序列已缓存的长度 `lens`。新 token 按右侧 padding 组织，只把有效 token 写到 `lens[b]` 之后的位置；attention 时不复制 KV，而是把同组的 query head reshape 到一起，用"因果 + 有效长度"的 mask 屏蔽无效位置。

```python
import torch

class KVCache:
    """单层的 KV 缓存；多层时每层一个实例，即 past_key_values。"""

    def __init__(self, B, Hkv, S_max, D, dtype=torch.float16, device="cuda"):
        self.k = torch.zeros(B, Hkv, S_max, D, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.lens = torch.zeros(B, dtype=torch.long, device=device)  # 每条序列已缓存的长度

    def update(self, k_new, v_new, new_lens):
        """k_new / v_new: [B, Hkv, T, D]，右侧 padding；new_lens: [B]，每条序列本步的有效 token 数。
        返回写入前的长度 old_lens，作为本步 query 的起始位置（也用于 RoPE）。"""
        B, _, T, _ = k_new.shape
        t = torch.arange(T, device=k_new.device)
        valid = t[None, :] < new_lens[:, None]                       # [B, T]，只写有效 token
        b_idx = torch.arange(B, device=k_new.device)[:, None].expand(B, T)[valid]
        t_idx = t[None, :].expand(B, T)[valid]
        pos = (self.lens[:, None] + t[None, :])[valid]               # 写入位置
        self.k[b_idx, :, pos] = k_new[b_idx, :, t_idx]               # 两侧形状都是 [N, Hkv, D]
        self.v[b_idx, :, pos] = v_new[b_idx, :, t_idx]
        old_lens = self.lens.clone()
        self.lens += new_lens
        return old_lens

def gqa_attention(q, cache, old_lens):
    """q: [B, Hq, T, D]，本步 KV 已写入 cache。返回 [B, Hq, T, D]。"""
    B, Hq, T, D = q.shape
    Hkv = cache.k.shape[1]
    g = Hq // Hkv                                     # 每个 KV head 对应的 query head 数
    S = int(cache.lens.max())
    k, v = cache.k[:, :, :S], cache.v[:, :, :S]      # [B, Hkv, S, D]

    # 不复制 KV：query head h 使用 KV head h // g，把同组的 query 合并成 [B, Hkv, g*T, D]
    qg = q.reshape(B, Hkv, g * T, D)
    scores = qg.float() @ k.float().transpose(-1, -2) / D ** 0.5      # [B, Hkv, g*T, S]

    # mask：key 位置 j 必须满足 j <= 该 query 的绝对位置（因果），这也排除了未写入的位置
    q_pos = old_lens[:, None] + torch.arange(T, device=q.device)[None, :]   # [B, T]
    j = torch.arange(S, device=q.device)
    mask = j[None, None, :] <= q_pos[:, :, None]                            # [B, T, S]
    mask = mask[:, None, None].expand(B, Hkv, g, T, S).reshape(B, Hkv, g * T, S)
    scores = scores.masked_fill(~mask, float("-inf"))

    p = torch.softmax(scores, dim=-1)                 # softmax 内部会减去最大值
    out = (p @ v.float()).to(q.dtype)                 # [B, Hkv, g*T, D]
    return out.reshape(B, Hq, T, D)

# 用法：prefill 时 T 为 padding 后的提示长度，new_lens 为各自的真实长度；decode 时 T = 1
# old = cache.update(k, v, new_lens); out = gqa_attention(q, cache, old)
# q / k 的 RoPE 位置取 old_lens[b] + t；padding 位置的输出无意义，由调用方忽略
```

要点：

- 每个 query 至少能看到位置 0，不会出现整行都是 `-inf` 导致的 NaN。
- 生产实现会用分页缓存（block table）替代连续的 `S_max` 预分配，并用 FlashAttention varlen / FlashInfer 这类 kernel 代替显式的 `scores` 矩阵。

#### Q13 从 scaling law 出发，推导计算预算下模型参数量与训练 token 的最优配比，并讨论数据质量和重复训练的影响

**Chinchilla 形式**：

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},\qquad C \approx 6ND$$

原论文的拟合值约为 α ≈ 0.34、β ≈ 0.28、E ≈ 1.69。

**推导**：把 $D = C / (6N)$ 代入：

$$L(N) = E + A N^{-\alpha} + B\Big(\frac{C}{6}\Big)^{-\beta} N^{\beta}$$

对 N 求导并令其为 0：

$$\alpha A N^{-\alpha-1} = \beta B \Big(\frac{C}{6}\Big)^{-\beta} N^{\beta-1} \;\Rightarrow\; N_{\text{opt}} = G\Big(\frac{C}{6}\Big)^{\frac{\beta}{\alpha+\beta}},\quad D_{\text{opt}} = G^{-1}\Big(\frac{C}{6}\Big)^{\frac{\alpha}{\alpha+\beta}},\quad G = \Big(\frac{\alpha A}{\beta B}\Big)^{\frac{1}{\alpha+\beta}}$$

由于 α ≈ β，两个指数都约为 0.5：算力翻倍时，参数量和数据量各增加约 √2 倍，经验值约为每个参数 20 个 token。Kaplan 等（2020）得出参数量应增长得更快（N ∝ C^0.73），主要原因是没有随训练长度调整学习率衰减，以及只统计了非 embedding 参数。

**考虑推理成本**：推理成本与 N 成正比，所以实践中常用更小的模型训练远超 Chinchilla 最优的 token 数，例如 Llama 3 8B 训练了 15T token（约每参数 1900 个）。这是用更多训练算力换更低的推理成本。

**数据质量**：scaling law 的系数依赖数据分布。高质量数据（去重、过滤、优化配比）在同样 token 数下 loss 更低，相当于提高了有效数据量；不同的数据配比也有各自的规律（data mixing laws）。

**重复训练**：Muennighoff 等（2023）发现，数据受限时把数据重复约 4 个 epoch，效果与使用全新数据几乎相同；继续重复，新增 epoch 的价值按指数衰减，几十个 epoch 之后几乎没有收益。数据受限时应把更多算力分配给参数量，并用代码、数学等其他数据补充。

### 4.5 NVIDIA 测试开发实习一面

1. **自我介绍**：详细介绍项目。
2. **职业规划**：有转正机会，未来是否考虑留下？未来规划是什么？除了测开，还喜欢什么岗位？
3. **AI 工具使用**：用过哪些 AI 工具，用来做什么？有没有在大模型上做过二次开发？
4. **对 NVIDIA 的了解**：你的电脑用的什么芯片、什么显卡、显存多大？
5. **Linux 常用指令**：如何创建多级目录？如何在很多文件中搜索某个字符串？
6. **Python**：怎么用 Python 运行 shell / Linux 命令？怎么用 Python 分析日志？训练模型前数据怎么准备？transform 怎么用？CUDA 怎么安装？程序跑起来后怎么判断显卡在工作？
7. **其他**：对实习有什么期待？给你一个软件，怎么写测试？
8. **反问**：
   - 实习时间与地点：每周四天，上海地铁 2 号线广兰路附近，有班车。
   - 是否有二面：第二轮由技术面和 HR 面组成。
   - 对面试的建议：提前了解公司产品和技术文档。

#### 参考要点

- 多级目录：`mkdir -p a/b/c`；在多个文件中搜索：`grep -rn "pattern" dir/`（或 `rg`）。
- Python 执行命令：`subprocess.run(["ls", "-l"], capture_output=True, text=True, check=True)`；分析日志：逐行读取 + 正则提取字段，或用 pandas 汇总统计。
- 判断显卡在工作：`nvidia-smi`（看进程、显存占用和 GPU 利用率）；代码中用 `torch.cuda.is_available()`，并检查张量的 `.device`。
- 训练前的数据准备：清洗（去重、缺失值、异常样本）、检查标注质量、划分训练 / 验证 / 测试集（避免泄漏）、归一化、数据增强，再封装成 `Dataset` / `DataLoader`。
- transform 的用法：`torchvision.transforms.Compose([Resize(...), ToTensor(), Normalize(mean, std)])`，在 `Dataset.__getitem__` 中调用；训练集加随机增强（随机裁剪、翻转），验证集只做确定性变换。
- CUDA 安装：先用 `nvidia-smi` 确认驱动版本及其支持的最高 CUDA 版本 → 安装对应的 CUDA Toolkit（只用 PyTorch 的话，直接装自带 CUDA 运行时的 wheel 即可）→ 配置 `PATH` / `LD_LIBRARY_PATH` → 用 `nvcc --version` 验证。注意 PyTorch、CUDA、驱动三者版本匹配。
- 自我介绍、职业规划、AI 工具：结构见 3.1 Q1；AI 工具讲具体场景（写测试脚本、分析日志、生成用例）和你如何验证它的输出。
- 软件测试思路：先明确需求和接口，再按功能（等价类、边界值）、异常输入、性能与压力、兼容性分层设计用例，并考虑自动化与回归。

## 第 5 章 前沿开源模型架构演进（2024-12 至 2026）

> 按「DeepSeek 主线 → 其他头部开源模型 → 趋势与对推理侧的影响」组织。DeepSeek V3 / R1 / V3.2、Kimi K2、gpt-oss 的信息来自较早的公开资料；V4 及之后的 DeepSeek 模型和其他家 2026 年的模型来自技术报告与公开资料，细节以官方报告为准。

### 5.1 DeepSeek 主线演进

#### 5.1.1 总览

| 模型 | 发布 | 总参/激活 | Attention | MoE | 精度 | 关键新增 |
|---|---|---|---|---|---|---|
| V3 | 2024-12 | 671B / 37B | MLA | 256 routed + 1 shared，top-8，前 3 层 dense | FP8 训练 | aux-loss-free 负载均衡，MTP |
| R1 | 2025-01 | 同 V3 | 同 V3 | 同 V3 | 同 V3 | 架构不变，GRPO 大规模 RL 推理 |
| V3.1 | 2025-08 | 同 V3 | 同 V3 | 同 V3 | UE8M0 FP8 | 混合 think/non-think |
| V3.2 (Exp→正式) | 2025-09 → 12 | 同 V3 | MLA + **DSA**（lightning indexer，top-2048 token） | 同 V3 | FP8 | 首次引入稀疏 attention |
| V4-Flash | 2026-04 | 284B / 13B | CSA/HCA 混合 + SWA | 256 routed + 1 shared，前 3 层 hash 路由 | 专家 FP4，其余 FP8 | mHC，Muon，1M ctx |
| V4-Pro | 2026-04 | 1.6T / 49B | 同上，61 层 | 同上 | 同上 | 同上 |
| **V4.1-Flash** | 2026-09 | 552B 主干 + 196B Engram；prefill 8B / decode 16B | **CED + CSA2**，FP4 KV | 384 routed + 1 shared，top-6 | FP4 KV，FP8 Engram | 原生多模态，Engram，DSpark |

#### 5.1.2 V3 / R1 基线（MLA）

MLA 把每层 KV 压缩为一个 latent 向量（`kv_lora_rank=512` 加上 `rope_dim=64`，共 576 维），所有 head 共享这个 latent：

$$\text{KV/token}_{V3} = 61 \times 576 \times 2\text{B (BF16)} \approx 68.6\ \text{KB}$$

R1 的架构与 V3 完全相同，变化全部在 post-training（冷启动 SFT 加 GRPO）。

#### 5.1.3 V3.2：DSA

lightning indexer 用低精度的轻量打分，为每个 query 选出 top-k 个 token，主 attention 只对这些 token 计算。decode 时 attention 的计算量从 $O(L)$ 降到 $O(k)$，但 KV 仍然全量存储，indexer 本身也仍是 $O(L)$。

#### 5.1.4 V4：CSA / HCA / mHC

- **整体**：V4 系列包含 V4-Pro（1.6T，激活 49B）和 V4-Flash（284B，激活 13B），都支持 1M 上下文。架构上有三项升级：结合 CSA 和 HCA 的混合注意力、增强残差连接的 mHC，以及 Muon 优化器。两个模型都在超过 32T token 上预训练。
- **CSA**：沿序列维度把 KV 压缩 4 倍（softmax 门控池化加可学习位置偏置），再由 FP4 的 lightning indexer 为每个 query 选 top-k 压缩块，相当于在缩短 4 倍的序列上做 DSA。
- **HCA**：压缩 128 倍，不做稀疏选择，直接对所有压缩块做 dense attention，因为序列已经足够短。
- **层排布**：V4-Pro 的 61 层中，第 0–1 层是 HCA，第 2–60 层 CSA 与 HCA 交替，末尾的 MTP block 只用 sliding window。
- **存储精度**：大部分 KV 用 FP8 存储，只有 RoPE 维度用 BF16；CSA 内的 indexer 跑 FP4。
- **效率**：1M 上下文下，V4-Pro 的单 token 推理 FLOPs 是 V3.2 的 27%，KV cache 是 10%；V4-Flash 分别降到 10% 和 7%。与 BF16 存储的 GQA-8 相比，KV cache 约为其 2%。
- **V4-Flash 的 MoE**：每个 Transformer block 都是 MoE 层，前 3 层用 Hash 路由；每层 1 个共享专家加 256 个路由专家，专家中间维度 2048。
- **发布权重精度**：instruct 版 MoE 专家权重为 FP4，其余为 FP8；base 版全部 FP8。

#### 5.1.5 V4.1-Flash（2026-09）：KV 压缩做到极致

**规格**：40 层，hidden 5120，CED 结构为 20 层 encoder 加 20 层 decoder。前两层是纯 SWA；其余 18 层 encoder 用压缩率 m=2 的 CSA2，分为 3 组、每组 6 层（1 层 Full 加 5 层 Reuse）；20 层 decoder 用 m=1 的 CSA2，分为 5 组、每组 4 层。Attention 有 64 个 query head，head dim 512，attention top-k 为 512，SWA 窗口 128。MoE 为 1 个共享专家加 384 个路由专家，每 token 激活 6 个，专家中间维度 2304。mHC 扩展因子为 4。

**四项核心机制：**

| 机制 | 作用 | 要点 |
|---|---|---|
| **CED**（Causal Encoder-Decoder） | 砍 prefill | 受 YOCO 启发：上半部 decoder 层的全局 KV 不由各自的 hidden state 计算，而是用逐层投影矩阵从第 L/2 层的 hidden state 直接投影得到；当 N 远大于窗口时，prefill 复杂度从 O(NL) 降到约 O(NL/2) |
| **CSA2** | 跨层共享 KV | 每层静态指定三种模式之一：Full 生成全局 KV 并做 indexing；Reindex 复用前层的全局 KV，但用自己的 indexer Q 重新选 top-k；Reuse 直接复用前层的全局 KV 和 top-k 索引做稀疏 attention |
| **Hierarchical Sparse Indexer** | 降 indexer 开销 | decoder 第一个 Full 层建立候选池，例如选 2048 个 block、每个 8 个位置，共 16384 个候选；后续 indexer 只在池内打分，代价从 O(L) 变为常数 |
| **FP4 主 KV** | 降存储 | 采用 E2M1 格式，每 16 个通道配一个 E4M3 scale，沿用 NVFP4 但去掉第二级 global scale；SWA KV 对量化敏感，保留 FP8 |

**结果**：常驻 HBM 的全局 KV 降到每 token 890 字节，约为 V4-Flash 的 1/4；通过 SWA Bounded Replay，持久化 KV（SSD 或 host 内存）降到约 V4-Flash 的 1/8。报告称相对 DeepSeek-V1，单 token 全局 KV 缩小约 437 倍；相对 V3（BF16 存储的 MLA）约为 77 倍：

$$\frac{68.6\ \text{KB (V3, BF16)}}{0.89\ \text{KB (V4.1-Flash)}} \approx 77\times$$

**其他组件：**

- **Engram**（条件记忆）：196B 参数平均分到两个模块，放在第 1 层和第 14 层。由于寻址是确定性的，推理时可以通过后台 RDMA 从 host 内存预取 embedding。这是一种"超大查表放 host、计算放 GPU"的结构。
- **DSpark**（投机解码，取代 MTP）：drafter 由 3 个 Transformer block 组成，滑窗 128；一次前向并行算出 5 个草稿位置，用轻量 Markov head 建模草稿间的依赖，并用置信度头加引擎吞吐曲线动态决定验证长度。
- **Single-Pass mHC**：把 input-mixing 系数错位一个 block，消除数据依赖，于是部署时可以把残差更新、input mixing 和系数预测融合为一个 Mega-mHC kernel，激活访存减半。
- **kernel 数量**：大多数处于 CSA2 Reuse 模式的层，prefill 只需 15 个 kernel，decode 只需 11 个。
- **效果**：base 模型的知识和推理能力与 V4-Pro-Base 相当，held-out 评估提升 5%–10%，而总参只有其 1/3、激活参数只有其 1/4。

### 5.2 其他头部开源模型（2025–2026）

| 模型 | 发布 | 总参/激活 | Attention 路线 | MoE |
|---|---|---|---|---|
| Kimi K2 | 2025-07 | 1T / 32B | MLA（沿用 V3 结构） | 384 选 8 |
| gpt-oss-120b | 2025-08 | 117B / 5.1B | 128 窗口 SWA 与 dense 交替，GQA，attention sink | 128 选 4，MXFP4 |
| Qwen3.5-397B-A17B | 2026-02 | 397B / 17B | Gated DeltaNet : Gated Attn = 3:1 | 高稀疏 |
| Qwen3.6-35B-A3B | 2026-04 | 35B / 3B | 同上 3:1 | — |
| GLM-5 / 5.1 | 2026-02 | 744B / 40B | MLA + DSA | 256 专家 |
| MiMo-V2-Flash | 2025-12 前后 | 309B / 15B | SWA(128) : Global = 5:1 | — |
| **Kimi K3** | 2026-07 | 2.78T / 104B | **KDA : Gated MLA = 3:1** | **896 选 16，加 2 个共享** |

**Qwen3.5**：60 层，排布为 15 组 ×（3 层 Gated DeltaNet + 1 层 Gated Attention），每层后接 MoE，hidden 4096。Gated DeltaNet 有 64 个 value head、16 个 QK head，head dim 128；Gated Attention 有 32 个 Q head、2 个 KV head，head dim 256。
**Qwen3.6-35B-A3B**：40 层，排布为 10 组 ×（3 层 Gated DeltaNet + 1 层 Gated Attention）。

**GLM-5**：扩展到 256 个专家，层数减到 80 以降低专家并行的通信开销，总参 744B、激活 40B，约为 GLM-4.5（355B / 32B）的两倍。采用 MLA 式低秩投影：q_lora_rank 2048，kv_lora_rank 512，64 个 attention head，qk_head_dim 256（其中 192 为非 RoPE、64 为 RoPE）。技术报告指出 MLA 在 decode 时要做 576 维点积，而 GQA 是 128 维，计算开销更高。

**MiMo-V2-Flash**：309B 总参、15B 激活，SWA 与全局 attention 交错，滑窗 128，混合比 5:1。

**Kimi K3**：93 层，每 token 激活 2.8T 中的 104B；896 个专家每 token 选 16 个，另有 2 个共享专家。attention 分为 69 层 KDA 和 24 层 Gated MLA，即线性 attention 与周期性全局 attention 按 3:1 交错，官方称百万 token 上下文时 decode 最多快 6.3 倍。hidden 7168，96 个 attention head；发布精度为 MXFP4 专家权重加 MXFP8 激活。还用 Attention Residuals 取代标准残差：在深度方向上做 attention，让每一层选择性地读取前面各层的输出。KDA 先在 2025 年 10 月发布的 Kimi Linear（48B-A3B）上做过小规模验证。

### 5.3 趋势归纳

#### 5.3.1 压缩 KV 的主要路线

可以把 KV 存储量写成三个维度相乘：

$$\text{KV} = \underbrace{L_{\text{eff}}}_{\text{层维}} \times \underbrace{N/m}_{\text{序列维}} \times \underbrace{d_{\text{entry}} \times b}_{\text{条目维} \times \text{精度}}$$

V4.1-Flash 报告本身也是这样拆分的：条目维对应 GQA 和 MLA，序列维对应 CSA/HCA 这类每 m 个 token 压缩成一个条目的做法，层维对应跨层复用或替换为更便宜的层。

| 路线 | 代表 | 压缩维度 | 对 kernel 的影响 |
|---|---|---|---|
| Latent 压缩 | MLA（V3、K2、GLM-5） | 条目维 | decode 时 absorb 后 head dim 576，计算密度高 |
| 稀疏选择 | DSA、CSA、CSA2 | 计算量（以及 CSA 的序列维） | top-k gather 带来不规则访存，indexer 需要单独的低精度 kernel |
| 线性 attention 混合 | Gated DeltaNet、KDA | 3/4 的层只有固定大小的 state | prefill 需要 chunked delta rule kernel，decode 是 state 更新 |
| SWA 混合 | gpt-oss、MiMo、V4 的 SWA 分支 | 局部层的 KV 有上界 | 简单，但长距离依赖全靠少数全局层 |
| 跨层共享 | CED、CSA2 Reuse | 层维 | 存在跨层数据依赖，对 pipeline 切分有约束 |

**分化**：DeepSeek 和 GLM 坚持 softmax 稀疏化；Qwen 和 Kimi 选择线性 attention 混合。GLM-5 的消融实验把 DSA 与 SWA、Gated DeltaNet 比较，结论是 DSA 在保持长上下文性能、不丢信息方面更强。

#### 5.3.2 其他维度

| 维度 | 2024 末 | 2026 末 |
|---|---|---|
| 训练精度 | FP8 | FP8，专家权重 FP4 QAT |
| 发布权重 | FP8 / BF16 | MXFP4 专家，FP8 / MXFP8 其余 |
| KV 精度 | BF16 | FP8 → FP4（V4.1） |
| MoE 稀疏度 | 8/256 | 6/384（V4.1），16/896（K3） |
| 残差 | 标准残差 | mHC（DeepSeek），AttnRes（Kimi） |
| 优化器 | AdamW | Muon / head-wise Muon |
| 投机解码 | MTP | DSpark（后训练阶段单独训练） |
| 模态 | 文本 | 原生多模态（Qwen3.5、K3、V4.1） |

#### 5.3.3 对推理部署的启示

**decode 带宽上界**：

$$\text{tok/s} \le \frac{BW}{\text{active\_bytes} + \text{KV\_bytes}}$$

（数据中心卡上的完整估算例子见 8.7。）以 Thor（LPDDR5X 约 273 GB/s）跑 Qwen3.6-35B-A3B、权重 4bit 为例：3B × 0.5 B ≈ 1.5 GB，上界约 180 tok/s。这一档是边缘部署最现实的选择，同时也说明 Gated DeltaNet 的 kernel 在 Thor 和 Orin 上值得做。

**V4.1-Flash 的部署形态**：激活只有 16B，但总参 552B 加 196B Engram，再加 host 内存预取，本质是数据中心形态，不适合边缘。

**对静态调度类芯片的影响**：Symatics 这类芯片主打 MoE、长上下文和静态调度，而现在的主流结构对静态调度并不友好。DSA 和 CSA 的 top-k gather 是数据依赖的，MoE 路由是数据依赖的，Engram 的 hash 寻址虽然确定，但需要从 host 预取。真正适合编译期确定调度的部分是线性 attention（KDA/GDN）和 SWA，因为它们的访存模式是固定的。

**新 kernel 热点**：FP4 KV 的在线反量化 attention、top-k gather attention、chunked gated delta rule、Mega-mHC 式的残差融合，都适合用 CuTeDSL 来实现。

## 第 6 章 大模型推理模拟面试复盘

> 11 道面试题 + 3 个延伸问题，附参考答案、公式、常见错误与复盘建议。答案按"面试时 1～2 分钟能说完"的长度写，更深的推导指向前面各章的主讲位置。

| 节 | 题目 | 核心考点 | 深入阅读 |
|---|---|---|---|
| 6.1 | Prefill vs Decode | 算术强度、算力 / 访存瓶颈 | 1.6 补充、2.3 |
| 6.2 | KV cache 原理与大小 | 显存估算公式 | 3.1、3.3 |
| 6.3 | GQA 与 PagedAttention | 结构层 vs 系统层省显存 | 4.4 Q3、3.1 Q7 |
| 6.4 | W4A16 量化 | 访存加速 vs 算力加速 | 3.7、4.4 Q8 |
| 6.5 | FlashAttention | tiling、online softmax、融合 | 1.6 Q6–Q7、4.4 Q1 |
| 6.6 | 投机解码 | draft-verify、拒绝采样 | 4.4 Q9 |
| 6.7 | NCU 分析 GEMV | Memory SOL、Roofline | 2.3 |
| 6.8 | Continuous batching | iteration-level 调度 | 3.1 Q7、4.3 |
| 6.9 | 张量并行 | 列切 / 行切、all-reduce 次数 | 1.2 |
| 6.10 | RMSNorm | 公式、CUDA kernel 设计 | — |
| 6.11 | TTFT 与 TPOT | 指标定义、线上排查 | 3.4、3.8 |
| 6.12 | NCU：elementwise vs GEMM vs GEMV | 不同瓶颈看不同指标 | 2.5 五 |
| 6.13 | 推理 profile Top 5 kernel | Prefill / Decode 对比 | — |
| 6.14 | SwiGLU 的 gate / up / down | MLP 结构与融合 | — |
| 6.15 | 复盘总结 | — | — |

### 6.1 Prefill 和 Decode 的计算特性

**题目**：两个阶段在计算特性上有什么区别？瓶颈分别是算力还是访存？为什么？

| | Prefill | Decode |
|---|---|---|
| 一次处理 | 整段 prompt，S 个 token | 每个请求 1 个 token |
| 主要算子 | GEMM（M = B·S） | GEMV / 小 M GEMM（M = B） |
| 算术强度 | 高 | 低，约等于 batch |
| 瓶颈 | **算力** | **访存**（读整份权重 + KV cache） |
| 对应指标 | TTFT | TPOT |

**算术强度**（FP16，GEMM 尺寸 M×K 乘 K×N）：

$$
AI = \frac{2MNK}{2(MK + KN + MN)} \approx M \quad (M \ll K, N)
$$

- Decode 时 M = batch，AI ≈ B FLOP/Byte，远低于 GPU 的 ridge point（峰值算力 / 峰值带宽，一般几百；H100 的算例见 8.7）。
- batch 增大，AI 线性上升，所以服务端用 continuous batching 提高吞吐。

> **常见错误**：把 prefill 说成访存瓶颈。第一反应要稳。

### 6.2 KV cache 原理与显存估算

**题目**：KV cache 为什么能加速？32 层、hidden 4096、FP16、无 GQA、序列 4096，单请求 KV cache 多大？

**通用公式**（推导与 TP 下的切分见 3.3 三·3）：

$$
\text{KV bytes} = 2 \times L \times n_{kv\_heads} \times d_{head} \times S \times B \times \text{bytes}
$$

无 GQA 时 $n_{kv\_heads} \times d_{head} = \text{hidden}$：

$$
2 \times 32 \times 4096 \times 4096 \times 2\,\text{B} = 2^{31}\,\text{B} = 2\,\text{GiB}
$$

（两个 4096 分别是 hidden 和序列长度。）

**为什么能加速**（为什么不影响正确性见 3.1 第 4 题）：

- 自回归生成时，历史 token 的 K、V 不变，缓存起来就不用重算。
- 每步 decode 只算新 token 的 QKV，用新 Q 和缓存的 K、V 做 attention；每步的计算量从随序列长度平方增长降到线性增长。
- 代价：占显存，而且读 KV cache 是 decode 访存的主要来源之一。

> **常见错误**：只说"提前算好、快速取出"，太笼统。要讲到"历史 K、V 不变、避免重算"。

### 6.3 GQA 与 PagedAttention

**题目**：改成 GQA（32 个 query head，8 个 KV head），KV cache 多大？PagedAttention 解决什么问题，和 GQA 思路有何不同？

**GQA 计算**：KV cache 只与 KV head 数有关，与 query head 无关。

$$
2\,\text{GiB} \times \frac{8}{32} = 512\,\text{MiB}
$$

**PagedAttention**（vLLM 如何组 batch 见 3.1 第 7 题）：

- 解决的是**显存碎片和预留浪费**，不是让 KV cache 本身变小。
- 旧做法：每个请求按最大长度预留连续显存，内部 + 外部碎片浪费可达 60%–80%。
- 做法：借鉴 OS 分页，KV cache 切成固定大小 block，用 block table 映射逻辑块到物理块，按需分配；支持前缀共享（copy-on-write）。

GQA 的分组数怎么选、对 decode 算术强度的影响见 4.4 Q3。

| | GQA / MQA | PagedAttention |
|---|---|---|
| 层面 | 模型结构 | 推理系统 / 显存管理 |
| 省什么 | 每个 token 要存的数据量 | 碎片和预留浪费 |
| 效果 | KV cache 按 KV head 比例缩小 | 显存利用率接近 100%，batch 开得更大 |
| 是否需要重训 | 是（或 uptraining） | 否 |

> **常见错误**：GQA 用乘法算；把 PagedAttention 说成"解决 HBM 容量不够"。

### 6.4 W4A16 量化的加速原理

本节是"weight-only 与 W8A8 各自在哪个阶段加速"的主讲位置；各低比特格式的细节见 3.7，GPTQ / AWQ 的原理见 4.4 Q8。

**题目**：W4A16 为什么能在 decode 加速？为什么 prefill 或大 batch 时效果变差？

**Decode 加速**：

- Decode 是访存瓶颈，耗时 ≈ 读权重字节数 / 带宽。
- 权重 16 bit → 4 bit（加上 group scale，约 4.1–4.25 bit），每 token 读权重量约降 4 倍，接近按带宽成比例加速。
- 关键是**每步读的字节少了**，不是"显存占得少"。

**Prefill / 大 batch 变差**：

- 瓶颈从访存变成算力。
- 权重需反量化回 FP16，在 FP16 Tensor Core 上计算，算力上限不变。
- 多了反量化开销，有时甚至比 FP16 慢。

**为什么 W8A8 / FP8 能真正提高算力**：

- 两个操作数都是低精度，直接用 INT8 / FP8 Tensor Core 做 MMA，无需反量化。
- 同一 GPU 上 INT8 / FP8 Tensor Core 峰值一般是 FP16 的 2 倍。
- 累加用 INT32 / FP32，epilogue 中做一次 scale。

| 硬件 | 架构 | INT8 | FP8 | FP4 |
|---|---|---|---|---|
| Jetson Orin | Ampere SM87 | ✓ | ✗ | ✗ |
| Jetson Thor | Blackwell | ✓ | ✓ | ✓ |

| 方案 | 适合场景 | 加速来源 |
|---|---|---|
| W4A16 / W8A16 | 小 batch decode | 减少访存 |
| W8A8 / FP8 | prefill、大 batch | 低精度 Tensor Core 算力翻倍 + 减少访存 |

> **常见错误**：把 prefill 变差归因于"超过 HBM 容量"。真正原因是瓶颈变成算力 + 反量化开销。

### 6.5 FlashAttention

**题目**：FlashAttention 为什么能加速？减少计算还是访存？怎么做到的？

**答**：减少**访存**。计算量没少，反向还因重计算略有增加。三个关键点：

1. **不把 N×N 注意力矩阵写回 HBM**。标准实现把 $S = QK^T$、$P = \text{softmax}(S)$ 完整写回 HBM 再读，访存 $O(N^2)$。
2. **Tiling + online softmax**。Q、K、V 分块放进 SRAM，逐块计算，用 running max / running sum 增量修正。
3. **算子融合**。matmul、softmax、乘 V 在一个 kernel 内完成。

能写出 online softmax 的递推和 HBM 访存量会加分：递推公式、反向重计算以及"标准实现 $\Theta(Nd + N^2)$、FlashAttention $\Theta(N^2 d^2 / M)$"的访存对比都在 4.4 Q1，手写代码见 1.6 Q7。FA3 在 Hopper 上用 TMA + warp specialization 让 softmax 与 GEMM 重叠（见 2.5 四），这是进一步的优化，不是本质。

> **常见错误**：只说"放进 SRAM、流水线掩盖延迟"，没讲出 N×N 矩阵不落 HBM 和 online softmax。

### 6.6 投机解码（Speculative Decoding）

**题目**：原理是什么？为什么不改变输出分布？什么时候反而变慢？

**原理**：

1. 小的 draft 模型自回归猜 k 个 token。
2. 大模型一次 forward 并行验证 k 个 token。
3. Decode 是访存瓶颈，验证 k 个 token 和生成 1 个耗时接近，一次接受多个就赚了。

**分布不变（拒绝采样）**：设大模型概率 p、draft 概率 q。对 draft token x 以 $\min(1, p(x)/q(x))$ 接受；拒绝时从 $\max(0, p - q)$ 归一化后的分布重新采样。可以证明输出分布严格等于大模型的分布。接受率、期望产出 $\frac{1 - \alpha^{k+1}}{1 - \alpha}$ 和加速比公式的推导见 4.4 Q9。

**何时变慢**：

| 情况 | 原因 |
|---|---|
| 接受率低 | draft 猜不准，验证白做 |
| draft 太慢 | draft 开销吃掉收益 |
| batch 很大 | 大模型已是算力瓶颈，并行验证不再"免费" |

**常见变体**：独立 draft 模型、Medusa（多 head）、EAGLE（特征层 draft）、n-gram / prompt lookup。

> **常见错误**：和"选 head / head pruning"混淆。

### 6.7 NCU 分析 decode GEMV

**题目**：profile 一个 decode GEMV kernel 主要看哪些指标？怎么判断优化到位？（GEMV 怎么写见 2.3 详解 4；"离上限多远才值得继续优化"见 2.3 详解 2。）

| 指标 | 关注点 |
|---|---|
| Memory SOL / DRAM throughput | 占峰值 80%–90% 以上基本到位 |
| Compute SOL | 低是正常的，不用追 |
| Roofline | 确认落在访存斜线上 |
| Sectors per request | 访存是否合并，是否 128 bit 向量化加载 |
| Warp stall reason | long scoreboard 为主 → 在等访存，增加每线程在飞的加载数或提高 occupancy |

> **常见错误**：说看 compute 占用率。GEMV 是访存瓶颈，应看带宽利用率。

### 6.8 Continuous batching vs Static batching

**题目**：两者区别？为什么能大幅提高吞吐？

| | Static batching | Continuous batching |
|---|---|---|
| 调度粒度 | request-level | **iteration-level**（in-flight batching） |
| 短请求结束后 | 空位 padding，陪最长请求跑完 | 立即退出 |
| 新请求加入 | 等整个 batch 结束 | 下一个 decode step 立即补入 |
| GPU 利用率 | 低 | batch 始终满载 |

**吞吐提升原因**：decode 是访存瓶颈，读一次权重服务的请求越多越划算；batch 保持满载，单位权重读取收益最大。配合 PagedAttention 按需分配，batch 还能开更大。vLLM 调度器的具体规则（token budget、抢占、chunked prefill）见 4.3。

> **常见错误**：把 continuous batching 说成"到时间自动填空数据"，恰好说反。

### 6.9 张量并行（Tensor Parallelism）

**题目**：Transformer 层内如何切 MLP？一层几次 all-reduce？为什么 Jetson 上基本用不到？

**Megatron 切法**（MLP：$Y = \text{act}(XW_1)W_2$；完整推导、伪代码与 pros / cons 见 1.2）：

| 层 | 切法 | 通信 |
|---|---|---|
| $W_1$（up / gate） | **按列切**，每卡得到部分输出 | 无，激活可各自算 |
| $W_2$（down） | **按行切**，每卡得到部分和 | 1 次 all-reduce |

- MLP 前向：1 次 all-reduce
- Attention（按 head 切 QKV，O 投影按行切）：1 次 all-reduce
- **整层前向：2 次**（反向也是 2 次）

**Jetson 用不上的原因**：

1. **只有一颗 GPU**，没有可切的对象。
2. CPU / GPU 共享 LPDDR 统一内存：Thor 128 GB，Orin 最高 64 GB，量化后模型一般放得下。
3. 多个 Jetson 互联只有以太网 / PCIe，没有 NVLink，每层 2 次 all-reduce 的通信开销远超收益。
4. 边缘端提速主要靠量化、投机解码、算子融合、CUDA Graph。

> **常见错误**：行列说混；把原因说成"数据量不够大"。

### 6.10 RMSNorm

**题目**：RMSNorm 和 LayerNorm 区别？为什么大模型用 RMSNorm？CUDA kernel 怎么设计？

**公式**（对每个 token，在 hidden 维度 d 上归一化）：

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta
$$

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot \gamma
$$

| | LayerNorm | RMSNorm |
|---|---|---|
| 减均值 | ✓ | ✗ |
| 规约次数 | 2（均值、方差；或 Welford 一次） | 1（平方和） |
| 参数 | γ、β | γ |
| 效果 | 基准 | 基本持平，起作用的主要是缩放 |

> LayerNorm 的 "Layer" 指跨特征维度，不是"按层"；对比 BatchNorm 是跨 batch。

**Kernel 设计**：

- 并行：一个 block（或一个 warp）处理一行 token
- 加载：128 bit 向量化（8 × FP16），数据留在寄存器，**只读一次 HBM**
- 规约：FP32 累加平方和，warp 内 shuffle，跨 warp 用 shared memory
- 计算：`rsqrtf` 求倒数，乘 γ 写回
- 融合加分项：residual add、输出 FP8 / INT8 量化结果给下一个 GEMM

```cuda
#include <cuda_fp16.h>

// 每个 block 处理一行；HIDDEN 编译期常量，数据全程留在寄存器
template <int HIDDEN, int BLOCK>
__global__ void rmsnorm_fp16(const half* __restrict__ x,
                             const half* __restrict__ gamma,
                             half* __restrict__ y,
                             float eps) {
    static_assert(HIDDEN % (8 * BLOCK) == 0, "HIDDEN must be divisible by 8*BLOCK");
    static_assert(BLOCK % 32 == 0 && BLOCK <= 1024, "bad BLOCK");
    constexpr int VPT = HIDDEN / 8 / BLOCK;   // 每线程 uint4 个数
    constexpr int NWARP = BLOCK / 32;

    const size_t base = (size_t)blockIdx.x * HIDDEN;
    const uint4* xv = reinterpret_cast<const uint4*>(x + base);
    const uint4* gv = reinterpret_cast<const uint4*>(gamma);
    uint4*       yv = reinterpret_cast<uint4*>(y + base);

    // 1. 向量化加载 + 平方和
    uint4 reg[VPT];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < VPT; ++i) {
        reg[i] = xv[threadIdx.x + i * BLOCK];
        const half2* h = reinterpret_cast<const half2*>(&reg[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h[j]);
            sum += f.x * f.x + f.y * f.y;
        }
    }

    // 2. block 规约：warp shuffle + shared memory
    __shared__ float smem[NWARP];
    __shared__ float s_inv;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        sum = (lane < NWARP) ? smem[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, off);
        if (lane == 0) s_inv = rsqrtf(sum / HIDDEN + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    // 3. 归一化 × gamma，向量化写回
    #pragma unroll
    for (int i = 0; i < VPT; ++i) {
        const int idx = threadIdx.x + i * BLOCK;
        uint4 g = gv[idx];
        const half2* xh = reinterpret_cast<const half2*>(&reg[i]);
        const half2* gh = reinterpret_cast<const half2*>(&g);
        uint4 out;
        half2* oh = reinterpret_cast<half2*>(&out);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __half22float2(xh[j]);
            float2 b = __half22float2(gh[j]);
            oh[j] = __floats2half2_rn(a.x * inv * b.x, a.y * inv * b.y);
        }
        yv[idx] = out;
    }
}

// 启动示例：hidden = 4096，每个 token 一个 block
// rmsnorm_fp16<4096, 256><<<num_tokens, 256>>>(x, gamma, y, 1e-6f);
```

### 6.11 TTFT 与 TPOT

**题目**：TTFT、TPOT 是什么？受哪个阶段影响？TTFT 突然变高怎么排查？

| 指标 | 全称 | 定义 | 主要影响因素 |
|---|---|---|---|
| TTFT | Time To First Token | 请求到达 → 第一个 token | 排队 + **prefill** |
| TPOT | Time Per Output Token | 后续 token 平均间隔 | **decode**（带宽、batch） |

$$
\text{E2E latency} \approx \text{TTFT} + \text{TPOT} \times (N_{out} - 1)
$$

**TTFT 突然变高的排查**：

| 方向 | 现象 / 原因 | 对策 |
|---|---|---|
| 排队 | QPS 上升、KV cache 不够，新请求进不来 | 扩容、限流、KV 量化 |
| 长 prompt | 输入长度分布变化，attention 近似平方增长 | 限制长度、chunked prefill |
| prefill 被 decode 挤占 | continuous batching 中 decode 请求过多 | chunked prefill、PD 分离 |
| 前缀缓存失效 | prefix caching 命中率下降 | 检查 system prompt 是否变化、缓存淘汰策略 |
| 抢占 / 换出 | 显存紧张，请求被 preempt 后重算 | 调整调度、预留显存 |

**排查顺序**：拆分排队时间与 prefill 计算时间 → 看输入长度与缓存命中率 → 看调度策略。请求从网关到首 token 的完整链路见 3.8 第 4 题。

### 6.12 延伸 A：NCU 分析 elementwise / GEMV / GEMM

| | Elementwise | GEMV（decode） | GEMM（prefill） |
|---|---|---|---|
| 瓶颈 | 纯访存 | 访存 | 算力 |
| 核心指标 | DRAM throughput 占峰值 | Memory SOL、DRAM 带宽利用率 | Compute SOL、Tensor pipe 利用率 |
| 达标线 | 85%–90%+ | 80%–90%+ | Tensor Core 尽量打满 |
| 访存检查 | 合并、128 bit 向量化 | sectors per request、向量化 | shared memory bank conflict、ldmatrix / swizzle、L2 命中与 tile reuse |
| Stall | 一般不是重点 | long scoreboard → 增加在飞加载 | long scoreboard / barrier / mio throttle → 加深 multistage pipeline（cp.async、TMA、warp specialization） |
| 其他 | grid 填满 SM、小 tensor 的 tail effect | Roofline 确认在斜线上 | occupancy、寄存器溢出、wave quantization（tile 数为 SM 数整数倍） |
| 最大优化空间 | **融合**进前后 GEMM epilogue | 量化减字节、batch | 流水线掩盖访存 |

**一句话**：elementwise 追求带宽打满，再靠融合消灭它；GEMM 追求 Tensor Core 打满，靠流水线掩盖访存。

### 6.13 延伸 B：推理 profile 耗时 Top 5 kernel

| 排名 | Prefill（算力瓶颈） | Decode（访存瓶颈） |
|---|---|---|
| 1 | MLP GEMM（gate / up / down），常占 50%+ | MLP GEMV / 小 M GEMM |
| 2 | Attention（FlashAttention），长序列占比快速上升 | QKV、O 投影 GEMV |
| 3 | QKV、O 投影 GEMM | Decode attention / PagedAttention（长上下文可冲第一） |
| 4 | RMSNorm（常融合 residual add） | RMSNorm、SiLU×、RoPE 等 elementwise（单个快，次数多） |
| 5 | SiLU×、RoPE 等 elementwise | 采样（softmax、top-k / top-p）+ lm_head 大词表 GEMV |

**可能冲进前五的**：

- 张量并行时的 **all-reduce**
- 量化模型中未融合的**反量化 / 激活量化** kernel
- 小 batch decode 的 **kernel launch 开销** → 用 CUDA Graph（原理与限制见 8.5）

**一句话**：GEMM 永远是大头，长上下文时 attention 追上来，elementwise 靠融合解决。

### 6.14 延伸 C：SwiGLU 中的 gate / up / down

$$
\text{MLP}(x) = W_{down}\Big(\text{SiLU}(W_{gate}\,x) \odot (W_{up}\,x)\Big), \quad \text{SiLU}(z) = z \cdot \sigma(z)
$$

以 LLaMA-7B 为例（hidden 4096，intermediate 11008）：

| 投影 | 形状 | 作用 |
|---|---|---|
| gate_proj | 4096 → 11008 | 过 SiLU，作为"门" |
| up_proj | 4096 → 11008 | 不过激活，与 gate 结果逐元素相乘 |
| down_proj | 11008 → 4096 | 投影回 hidden |

- 传统 MLP 只有 up + 激活 + down 两个线性层。
- SwiGLU 多一个 gate，为保持参数量，中间维度从 4d 缩到约 $\frac{8}{3}d$。

**工程优化**：gate 和 up 输入都是 x，权重拼成 4096 × 22016 的一个 GEMM，SiLU 和逐元素乘融合进 epilogue。所以 profile 里常只看到两个 MLP GEMM。

```python
import torch
import torch.nn.functional as F

def swiglu_mlp_fused(x, w_gate_up, w_down):
    # x: [T, 4096], w_gate_up: [4096, 2*11008], w_down: [11008, 4096]
    gu = x @ w_gate_up                 # 一个 GEMM 同时算 gate 和 up
    gate, up = gu.chunk(2, dim=-1)
    return (F.silu(gate) * up) @ w_down
```

### 6.15 复盘总结

| 题目 | 表现 | 要补的点 |
|---|---|---|
| Prefill / Decode | 一开始说反，后改对 | 第一反应要稳；补 batch 对算术强度的影响 |
| KV cache | 公式对 | 原理讲到"历史 K、V 不变，避免重算" |
| GQA / Paged | GQA 算错，Paged 说偏 | GQA 按 KV head 比例缩小；Paged 解决碎片而非容量 |
| W4A16 | 一半对 | Prefill 不加速 = 算力瓶颈 + 反量化开销 |
| FlashAttention | 方向对 | N×N 不落 HBM、tiling + online softmax、算子融合 |
| 投机解码 | 概念混淆 | draft 猜、大模型并行验证、拒绝采样保分布 |
| NCU GEMV | 基本对 | 看 DRAM 带宽利用率和 Roofline |
| Continuous batching | 说反 | iteration-level 调度，不做 padding |
| 张量并行 | 基本对 | 先列后行别说混；Jetson 只有一颗 GPU |
| RMSNorm | 不熟 | 不减均值、无 β；kernel 单次读 + 规约 + 融合 |
| TTFT / TPOT | 不熟 | 定义、公式、排查顺序 |

**重点复习**：投机解码、PagedAttention、continuous batching、RMSNorm、TTFT / TPOT。

**答题框架**：先说结论 → 再说原因（瓶颈是什么、省的是什么）→ 最后讲 trade-off 和适用场景。

## 第 7 章 分布式训练参考答案

> 原稿题号从第 3 题开始（第 1、2 题未收录），这里依次编为 7.1–7.9。第 4 章的训练类面经可以对照本章：通信量推导见 4.4 Q5，FSDP 前反向流程见 4.1。

| 节 | 题目 | 与前文的关系 |
|---|---|---|
| 7.1 | DP、TP、PP 分别解决什么问题，怎么组合 | 通信量与 bubble 推导见 4.4 Q5；TP 切法见 1.2 |
| 7.2 | ZeRO stage 1/2/3 和 FSDP | 本章是显存账的主讲位置；FSDP 流程见 4.1 |
| 7.3 | Ring AllReduce | 本章主讲；all-gather 见 4.1 |
| 7.4 | 单卡装不下时先看哪个、怎么压 | 本章主讲；4.1 只列了手段 |
| 7.5 | 梯度检查点 | — |
| 7.6 | GPU 利用率在 30% 左右震荡怎么查 | 推理侧的 MFU 排查见 2.4 一面 |
| 7.7 | NVLink、IB、RoCE 用在哪，瓶颈在哪 | 本章主讲；4.1 有简表 |
| 7.8 | Checkpoint 保存频率和续训 | — |
| 7.9 | LoRA、QLoRA、全量微调 | Multi-LoRA 推理见 3.8 第 11 题 |

### 7.1 DP、TP、PP 分别解决什么问题，怎么组合

| | 数据并行 DP | 张量并行 TP | 流水线并行 PP |
|---|---|---|---|
| 切什么 | 数据，每卡一份完整模型 | 层内矩阵（按列或行） | 按层切成多个 stage |
| 解决的问题 | 吞吐和数据量 | 单层太大、单卡放不下 | 模型太深、总参数放不下 |
| 通信 | 每步一次梯度 all-reduce | 每层前向 2 次、反向 2 次 all-reduce | stage 之间点对点传激活 |
| 通信量和频率 | 量大，频率低，能和反向重叠 | 量中等，**频率极高**，在关键路径上 | 量小 |
| 对互联的要求 | 跨节点可以 | 必须用 NVLink，一般限节点内 | 跨节点可以 |
| 主要代价 | 不省显存（ZeRO 除外） | 通信多，TP 规模一般不超过 8 | 流水线气泡 |

**PP 的气泡比例**（p 个 stage，m 个 micro-batch，1F1B 调度）：

$$
\text{bubble} = \frac{p-1}{m+p-1}
$$

m 远大于 p 时气泡就小了。Interleaved 1F1B 每卡放 v 个虚拟 stage，气泡还能再降到大约 1/v。GPipe 与 1F1B 的显存差别、Zero Bubble 见 4.4 Q5。

**按规模组合**，总卡数 = TP × PP × DP：

| 模型规模 | 常见组合 |
|---|---|
| 1B 以下 | DDP |
| 1B 到 10B | FSDP 或 ZeRO-2/3 |
| 10B 到 70B | 节点内 TP=8，外层 DP 加 ZeRO-1，必要时加 PP |
| 100B 以上 | 3D 并行：节点内 TP，跨节点 PP，最外层 DP |
| 长序列 / MoE | 再加 SP 或 CP（上下文并行）/ EP（专家并行） |

原则：**通信最频繁的放在带宽最高的链路上**，所以 TP 放 NVLink，PP 和 DP 走 IB（各种互联的带宽见 7.7）。

### 7.2 ZeRO stage 1/2/3 和 FSDP

混合精度加 Adam，每个参数的显存开销是 **16 字节**：FP16 参数 2 字节，FP16 梯度 2 字节，FP32 主参数、m、v 共 12 字节。设参数量为 Φ，DP 卡数为 N：

| | 切了什么 | 每卡显存 | 通信量（相对 DDP） |
|---|---|---|---|
| DDP | 不切 | 16Φ | 1× |
| ZeRO-1 | 优化器状态 | 4Φ + 12Φ/N | 1× |
| ZeRO-2 | + 梯度 | 2Φ + 14Φ/N | 1× |
| ZeRO-3 | + 参数 | 16Φ/N | 约 1.5× |

例子：7B 模型、8 卡，DDP 每卡要 112 GB；ZeRO-3 每卡约 14 GB，再加激活。

ZeRO-3 多出来的通信：前向要 all-gather 参数，反向要再 all-gather 一次，最后梯度 reduce-scatter（逐层的前反向流程见 4.1）。

**FSDP 和 DeepSpeed ZeRO 的关系**：FSDP 是 PyTorch 原生对 ZeRO 思路的实现。

| FSDP 模式 | 对应 |
|---|---|
| `FULL_SHARD` | ZeRO-3 |
| `SHARD_GRAD_OP` | ZeRO-2 |
| `NO_SHARD` | DDP |
| `HYBRID_SHARD` | 节点内切、节点间复制，类似 ZeRO++ 的 hpZ |

区别在生态上：DeepSpeed 多了 ZeRO-Offload 和 ZeRO-Infinity（卸载到 CPU 或 NVMe）；FSDP2 基于 DTensor 按参数切，和 `torch.compile`、TP 组合更自然。

### 7.3 Ring AllReduce

**原理**：N 张卡连成环，数据切成 N 块。

1. **Reduce-scatter**：走 N−1 步，每步把一块发给下一张卡并累加。结束时每张卡拥有一块完整的归约结果。
2. **All-gather**：再走 N−1 步，把各自的完整块传一圈。

每张卡的发送量和耗时（数据量 D，带宽 B，单次延迟 α）：

$$
\text{发送量} = \frac{2(N-1)}{N} D \approx 2D, \qquad
T \approx 2(N-1)\alpha + \frac{2(N-1)}{N}\cdot\frac{D}{B}
$$

**为什么比参数服务器抗瓶颈**：

| | 参数服务器 | Ring AllReduce |
|---|---|---|
| 流量分布 | 所有 worker 都打到 server | 每条链路负载均匀 |
| server 端流量 | 接收 N·D，发送 N·D | 没有中心节点 |
| 每卡带宽开销随 N | 线性增长（server 端） | 约为常数 2D，**带宽最优** |

**Ring 的缺点**：延迟项随 N 线性增长，小消息、大规模时吃亏；任何一个慢节点会拖慢整个环。所以 NCCL 还会用 tree（双二叉树）算法，以及节点内和节点间分层的 all-reduce。

### 7.4 单卡装不下时，先看哪个，怎么压

先量化：静态部分是 16Φ，激活随 batch × 序列长度增长。用 `torch.cuda.memory._record_memory_history()` 看 snapshot。

一般顺序：**先看优化器状态，它最大，占 12Φ；再看激活，长序列时它可能最大；然后是参数和梯度。**

| 对象 | 大小 | 怎么压 |
|---|---|---|
| 优化器状态 | 12Φ | ZeRO-1、8-bit Adam、换 Adafactor 等低状态优化器、CPU offload |
| 梯度 | 2Φ | ZeRO-2、BF16 梯度、梯度累加时就地累加 |
| 参数 | 2Φ | ZeRO-3/FSDP、TP/PP、冻结大部分参数（LoRA）、4-bit 量化（QLoRA） |
| 激活 | 随 b·s 变化 | 梯度检查点、减小 micro-batch 配合梯度累加、FlashAttention、序列并行、激活 offload |

**Megatron 的激活估算**（每层，FP16，不重计算）：

$$
\text{activation} \approx s \cdot b \cdot h \cdot \left(34 + \frac{5 a s}{h}\right)\ \text{bytes}
$$

其中 s 是序列长度，b 是 batch，h 是 hidden，a 是 head 数。第二项是 attention 的 N² 部分，用 FlashAttention 可以去掉。

### 7.5 梯度检查点

**为什么省显存**：前向只保存部分节点（比如每层的输入），丢掉中间激活，反向时再重算一次前向。

| 策略 | 激活显存 | 额外计算 |
|---|---|---|
| 不重计算 | O(L)，全部中间激活 | 0 |
| 每层做 checkpoint | 每层只存输入 2sbh，加上一层的完整激活 | 多一次完整前向 |
| √L 分段（Chen 2016） | O(√L) | 多一次前向 |
| 选择性重计算（Megatron） | 只丢 attention 的 softmax、dropout 这类占显存但计算便宜的部分 | 约 2% 到 4% |

**代价**：前向和反向的计算量大约是 1:2，完整重计算多一次前向，总计算变成 4/3 倍，**吞吐通常掉 20% 到 30%**。

**什么时候不划算**：
- 显存本来就够，或者省下的显存换不来更大的有效 batch；
- 模型小、序列短，激活本来就不大；
- 已经是算力瓶颈的大规模训练，多 33% 的计算就是多 33% 的成本；这时优先用选择性重计算、序列并行；
- 用卡数换显存（加 DP 或 ZeRO）比重计算更便宜的时候。

### 7.6 GPU 利用率在 30% 左右震荡怎么查

先说明一点：nvidia-smi 的 utilization 只表示"有 kernel 在跑的时间占比"，不代表 SM 效率。**周期性震荡**通常说明有周期性的停顿。

先用 **Nsight Systems** 看时间线，找 GPU 空闲的间隙前面 CPU 在干什么。

| 方向 | 典型现象 | 对策 |
|---|---|---|
| 数据加载 | 每步开头 GPU 空闲，CPU 满载 | 增加 `num_workers`、`pin_memory`、`prefetch_factor`；预处理离线做；用 DALI 在 GPU 上解码；检查存储 IO |
| 通信 | 反向结束后长时间 NCCL kernel | 梯度桶大小、通信和计算重叠、检查网络（见 7.7）；NCCL 超时的排查见 4.1 |
| Host 端开销 | 大量小 kernel，kernel 之间有缝隙 | 增大 batch、`torch.compile`、CUDA Graph、算子融合 |
| 同步点 | 每步都有 `.item()`、打印 loss、`cuda.synchronize` | 降低日志频率，异步统计 |
| 负载不均 | 某些 rank 一直在等其他 rank | 序列长度变化大的话用 packing 或按长度分桶，查慢节点 |
| 流水线气泡 | PP 下各 stage 交替空闲 | 增加 micro-batch 数、用 interleaved 调度 |
| 周期性任务 | 固定步数出现长停顿 | eval、checkpoint 保存阻塞，改成异步 |
| 硬件 | 时钟频率掉下来 | 查功耗墙、温度降频，`nvidia-smi -q -d PERFORMANCE`；查 CPU 亲和性和 NUMA 绑定 |

### 7.7 NVLink、IB、RoCE 用在哪，瓶颈在哪

| 互联 | 位置 | 带宽量级（以 H100 为例） | 承载的并行方式 |
|---|---|---|---|
| NVLink + NVSwitch | 节点内 GPU 和 GPU 之间 | 每卡约 900 GB/s（双向） | TP、EP、SP |
| InfiniBand | 节点间 | 每张网卡 400 Gb/s，约 50 GB/s，一般每节点 8 张卡配 8 张网卡 | DP、PP、ZeRO、跨节点 EP |
| RoCE | 节点间，替代 IB | 和 IB 同量级 | 同 IB，成本更低 |
| PCIe | GPU 到网卡、GPU 到 CPU | 远低于 NVLink | GPUDirect RDMA 的路径 |

**RoCE 和 IB 的区别**：RoCE 是基于以太网的 RDMA，需要 PFC、ECN 配置成无损网络。规模大了以后拥塞控制、PFC 风暴、尾延迟比 IB 难调。

**通信瓶颈一般卡在哪**：
- **节点间带宽**：每卡 NVLink 和 IB 差了将近一个数量级，所以跨节点的 DP 梯度同步、ZeRO-3 的 all-gather、MoE 的跨节点 all-to-all 最容易成为瓶颈；
- **拓扑**：GPU 和网卡不在同一个 PCIe switch 或 NUMA 节点下，GPUDirect 走不通；
- **网络拥塞和尾延迟**：多个任务共享网络、非 rail-optimized 组网；
- **小消息延迟**：Ring 算法在大规模下延迟项变大。

排查工具：`nccl-tests` 的 `all_reduce_perf` 看 busbw 是否接近理论值，`NCCL_DEBUG=INFO` 看走的是哪条路径。

### 7.8 Checkpoint 保存频率和续训

**频率怎么定**：在"保存开销"和"故障时丢失的进度"之间权衡。经典的 Young/Daly 公式（C 为单次保存耗时，MTBF 为平均故障间隔）：

$$
T_{opt} \approx \sqrt{2 \cdot C \cdot \text{MTBF}}
$$

集群越大 MTBF 越短，千卡以上几个小时出一次故障很常见，所以保存要更频繁，同时要把 C 压小。

| | 太密 | 太疏 |
|---|---|---|
| 坑 | 同步保存阻塞训练，几千个 rank 同时写，压垮共享文件系统，存储成本高 | 一次故障丢掉几小时的算力，大集群里反复丢进度 |

**降低保存开销**：
- **异步保存**：先拷到 CPU 内存，后台线程写盘，训练继续跑；
- **分片保存**：每个 rank 只写自己的分片，比如 `torch.distributed.checkpoint`；
- **内存级 checkpoint**：高频存到对端节点内存，低频再落盘；
- 只保留最近 K 个。

**必须保存的状态**：模型参数、优化器状态、LR scheduler、global step、所有 RNG 状态、dataloader 和 sampler 的位置、混合精度的 grad scaler。

**节点挂了怎么续训**：
1. 发现故障：NCCL timeout、健康检查、心跳；
2. 用备用节点替换，或者用弹性训练（TorchElastic、`torchrun --max-restarts`）重新组网；
3. 加载最新的**完整一致**的 checkpoint：先写临时目录，所有 rank 写完后再原子地更新 `latest` 标记，避免读到写了一半的；
4. world size 变了的话需要 reshard，DCP 支持加载时重新切分；
5. 恢复数据位置，避免重复或跳过数据，检查续训后 loss 曲线是否接上。

### 7.9 LoRA、QLoRA、全量微调

**LoRA 公式**：冻结 W，只训练低秩的 A、B：

$$
W' = W + \frac{\alpha}{r} BA, \quad B \in \mathbb{R}^{d_{out}\times r},\ A \in \mathbb{R}^{r\times d_{in}}
$$

每个矩阵的可训练参数是 r(d_in + d_out)，一般占总参数的 0.1% 到 1%。

**显存对比**（7B 模型，不算激活）：

| 方法 | 基座权重 | 梯度 + 优化器 | 大约总量 | 速度 |
|---|---|---|---|---|
| 全量微调 | BF16，14 GB | 16Φ 全算，约 112 GB | 100 GB 以上，需要多卡加 ZeRO | 基准 |
| LoRA | BF16 冻结，14 GB | 只有 LoRA 参数，很小 | 约 16 到 20 GB | 略快 |
| QLoRA | NF4 冻结，约 4 GB | 只有 LoRA 参数，加 paged optimizer | 约 6 到 10 GB | 更慢，有反量化开销 |

**效果上的取舍**：
- **指令微调、风格、格式、对齐**：LoRA 和全量基本接近，QLoRA 也接近 LoRA；
- **学新知识、大的领域迁移**（代码、数学的大规模继续训练）：LoRA 明显落后于全量；
- LoRA 遗忘更少，而且一个基座可以挂多个 adapter，部署方便。

**什么时候必须全量**：
- 继续预训练，或者有大规模领域数据要注入新知识；
- 新语言、扩词表或改 tokenizer，embedding 和 lm_head 必须动；
- 目标分布离基座很远，LoRA 的容量不够；
- 追求最高效果，并且算力充足。

## 第 8 章 基础知识速查（GPU 与推理）

> 前面各章默认读者已经掌握的基础概念，集中在这里补齐。新手可以先读本章再读面经。已经在前文展开的内容只给结论并注明位置。硬件数字以 H100 SXM 为例，取官方规格的量级，具体以所用硬件的规格书为准。

### 8.1 GPU 执行模型：SM、Warp、SIMT

**线程层级**：grid → cluster（Hopper 起，可选）→ block（CTA，最多 1024 线程）→ warp（32 线程）→ thread。

- 一个 block 只会被调度到一个 SM 上，从开始到结束都不迁移；一个 SM 可以同时驻留多个 block，个数受寄存器、Shared Memory、线程数和 block 数四项上限约束（Occupancy 的计算见 2.6 详解三）。
- 不同 block 之间没有执行顺序保证，也不能互相等待（除非用 cooperative launch 或 cluster），所以 block 之间的依赖只能靠拆成多个 kernel 或原子操作解决。

**SM 的构成**（H100 每个 SM）：4 个子分区，每个子分区有一个 warp 调度器、一份寄存器文件和一个 Tensor Core；整个 SM 共享 256 KB 的 L1 / Shared Memory。全卡 132 个 SM。

| 资源（H100，每个 SM） | 上限 |
|---|---|
| 驻留线程 / warp | 2048 / 64 |
| 驻留 block | 32 |
| 32 位寄存器 | 64K 个（256 KB），每线程最多 255 个 |
| Shared Memory | 最多 228 KB（与 L1 共用 256 KB） |

**延迟隐藏**：warp 的上下文常驻寄存器，切换没有开销。一个 warp 等访存时，调度器下一拍就发射另一个就绪 warp 的指令。所以 GPU 靠"足够多的 warp 或足够多的独立指令（ILP）"掩盖几百个周期的访存延迟，而不是靠大缓存。

**SIMT 与分支发散**：同一个 warp 的 32 个线程执行同一条指令。warp 内走不同分支时，两条路径依次执行，另一半线程被屏蔽，等于浪费了一半算力。Volta 起每个线程有独立的程序计数器（independent thread scheduling），发散后不保证自动重新汇合，所以 warp 级原语都要显式传入参与线程的掩码（`__shfl_sync(mask, ...)`、`__syncwarp(mask)`）。

**warp 级原语**：`__shfl_sync` 系列在寄存器之间交换数据，`__ballot_sync` / `__any_sync` 做投票，`__reduce_add_sync`（sm_80 起，整数）做归约。warp 内归约用 shuffle 不需要 Shared Memory 和 `__syncthreads`，代码示例见 2.3 详解 4、6.10。

### 8.2 存储层次与数量级

| 层级 | 作用范围 | 容量（H100） | 延迟（量级） | 说明 |
|---|---|---|---|---|
| 寄存器 | 线程私有 | 每 SM 256 KB | 约 1 个周期 | 用超了会溢出到 Local Memory |
| Shared Memory / L1 | block 共享 / SM | 每 SM 256 KB | 约 20～30 个周期 | Shared Memory 由程序显式管理，有 bank conflict（见 2.4 二面） |
| Tensor Memory | SM（Blackwell 数据中心卡） | 每 SM 256 KB | — | 存 MMA 累加器（见 3.5 一） |
| L2 | 全卡共享 | 50 MB | 约 200 个周期 | 所有 SM 的全局访存都经过 L2 |
| HBM（Global Memory） | 全卡 | 80 GB，3.35 TB/s | 数百个周期 | 权重、激活、KV Cache 都在这里 |
| Local Memory | 线程私有 | 在 HBM 上 | 同 HBM | 名字叫 local，实际在片外；寄存器溢出和动态索引的局部数组会落到这里 |
| Constant Memory | 全卡只读 | 64 KB | 有缓存 | warp 内所有线程读同一地址时一次广播 |

**两条规律**：越靠近计算单元，容量越小、带宽越高、延迟越低；优化的本质是让数据在靠近计算单元的层级被**尽量多次复用**（GEMM 的多级分块就是这个思路，见 1.6 Q1）。

### 8.3 合并访存与向量化

- **粒度**：全局访存以 32 字节的 sector 为单位，L1 cache line 是 128 字节（4 个 sector）。一个 warp 的一条访存指令，实际搬运的是它触及的所有 sector。
- **理想情况**：32 个线程依次读连续的 4 字节，正好 128 字节、4 个 sector，利用率 100%。
- **跨步访问**：线程 i 读 `a[2i]` 时要搬 8 个 sector，只用到一半；步长不小于 8 个 float 时每个线程各占一个 sector，利用率只有 12.5%。
- **不对齐**：起始地址偏移一个元素，就会多触及一个 sector。
- **AoS 与 SoA**：结构体数组（AoS）里同一字段在内存中不连续，相邻线程读同一字段就是跨步访问；改成数组结构体（SoA）即可合并。
- **向量化**：每个线程一次读 16 字节（`float4`、`uint4`），同样的数据量指令数减为四分之一，也更容易保持足够多的在途请求。前提是地址 16 字节对齐，长度不整除时要有尾部处理。
- **只读数据**：加 `const __restrict__`，编译器可以走只读缓存路径（`__ldg`）。
- **怎么检查**：Nsight Compute 的 sectors per request（每线程 4 字节时理想值是 4）和 L1 / L2 命中率（见 6.7）。

### 8.4 同步、原子操作与内存可见性

| 范围 | 手段 | 注意 |
|---|---|---|
| warp 内 | `__syncwarp(mask)`、`*_sync` 原语 | 掩码要覆盖所有参与的线程 |
| block 内 | `__syncthreads()` | 必须被 block 内所有线程执行到，放在发散分支里会死锁或出现未定义行为 |
| 异步拷贝 | mbarrier、`cp.async.wait_group` | 见 2.6 详解二 |
| 全卡 | kernel 结束（下一个 kernel 开始） | 最常用的"全局屏障"；需要 kernel 内全局同步时用 cooperative launch 的 `grid.sync()` |

**原子操作**：`atomicAdd`、`atomicCAS` 等在 Shared Memory 或全局内存上做读-改-写。很多线程争同一个地址时会串行化，所以归约的标准做法是分层：warp 内 shuffle → block 内 Shared Memory → 每个 block 只做一次全局原子（或写出部分和，再起一个 kernel 归约）。浮点 `atomicAdd` 的累加顺序不固定，结果不能逐位复现，这是推理结果非确定性的常见来源之一（见 3.6 Q3）。

**内存可见性**：一个线程写全局内存后，其他 block 何时看到是不保证的。`__threadfence()` 保证本线程在它之前的写对全卡可见后才继续。典型用法是"最后一个 block 做收尾"：每个 block 写完部分和 → `__threadfence()` → 原子计数器加一 → 拿到最后一个计数的 block 读取所有部分和。

### 8.5 Stream、Event 与 CUDA Graph

- **Stream**：一个按顺序执行的命令队列。不同 stream 上的工作可以重叠，例如拷贝引擎搬数据的同时 SM 在计算，但不一定真的并行（见 2.6 详解三）。异步拷贝要用 pinned memory 才真正异步（见 2.3 详解 1）。
- **默认 stream**：传统的默认 stream 会与其他所有阻塞 stream 隐式同步，常常意外地把并发打断；编译时加 `--default-stream per-thread`，或显式创建非阻塞 stream。
- **Event**：`cudaEventRecord` 在 stream 中打一个时间点，既能计时，也能用 `cudaStreamWaitEvent` 让另一个 stream 等它，实现跨 stream 依赖而不阻塞 CPU。
- **CUDA Graph**：把一串 kernel 启动录制成一张图，之后一次调用整体重放。
  - **为什么推理需要它**：每次 kernel 启动在 CPU 侧要几微秒。decode 一层有十几个 kernel，每个只跑几微秒到几十微秒，整个模型每个 token 要启动几百个 kernel，CPU 下发跟不上，GPU 就会空等。重放一张图只需一次启动，batch 小时提速明显。
  - **限制**：图里固化了 kernel 参数，包括张量的形状和地址，所以输入必须先拷进固定地址的缓冲区；录制期间不能有 CPU 同步，也不能有依赖数据的 CPU 分支。推理引擎因此按一组 batch 大小（如 1、2、4、8……）分别录制，运行时把 batch 补齐到最近的一档。
  - **PyTorch 写法**：

```python
g = torch.cuda.CUDAGraph()
static_x = torch.zeros(B, D, device="cuda")          # 输入放在固定地址

s = torch.cuda.Stream()                               # 先在旁路 stream 上热身几次
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        model(static_x)
torch.cuda.current_stream().wait_stream(s)

with torch.cuda.graph(g):                             # 录制
    static_y = model(static_x)

static_x.copy_(x_new)                                 # 每步：拷入新输入，重放
g.replay()
y = static_y.clone()
```

### 8.6 浮点格式基础

| 格式 | 符号 / 指数 / 尾数 | 最大值 | 最小正规数 | 相对精度 ε（1 附近的间距） | 典型用途 |
|---|---|---|---|---|---|
| FP32 | 1 / 8 / 23 | 3.4×10³⁸ | 1.2×10⁻³⁸ | 2⁻²³ ≈ 1.2×10⁻⁷ | 累加器、优化器主参数 |
| TF32 | 1 / 8 / 10 | 同 FP32 | 同 FP32 | 2⁻¹⁰ ≈ 9.8×10⁻⁴ | Ampere 起 Tensor Core 做 FP32 矩阵乘时的输入格式 |
| BF16 | 1 / 8 / 7 | 3.4×10³⁸ | 1.2×10⁻³⁸ | 2⁻⁷ ≈ 7.8×10⁻³ | 训练和推理的主流格式 |
| FP16 | 1 / 5 / 10 | 65504 | 6.1×10⁻⁵ | 2⁻¹⁰ ≈ 9.8×10⁻⁴ | 推理；训练要配合 loss scaling |
| FP8 E4M3 | 1 / 4 / 3 | 448 | 2⁻⁶ ≈ 0.016 | 2⁻³ = 0.125 | 前向的权重与激活 |
| FP8 E5M2 | 1 / 5 / 2 | 57344 | 2⁻¹⁴ ≈ 6.1×10⁻⁵ | 2⁻² = 0.25 | 梯度（需要更大的范围） |
| FP4 E2M1 | 1 / 2 / 1 | 6 | 1 | 2⁻¹ = 0.5 | 只能表示 0、0.5、1、1.5、2、3、4、6 及其负数，必须配块级 scale |
| INT8 | — | 127 | — | 均匀间隔 | 权重 / 激活量化 |

- **指数位决定范围，尾数位决定精度**。BF16 与 FP32 指数位相同，范围一样大，训练时一般不需要 loss scaling；FP16 精度更高，但最大只有 65504，未缩放的 logits 或平方和容易溢出（见 4.4 Q11）。
- **次正规数**：比最小正规数还小的值用"指数为 0、尾数非零"表示，有效位逐渐减少（渐进下溢），再小就变成 0。FP8 的次正规区间很窄，scale 选得过大时大量小值会被冲成 0。
- **累加要用高精度**：低精度乘、FP32 累加是 Tensor Core 的标准做法。长求和若用 BF16 累加，每次加法只有约 8 位有效位，大数加小数时小数直接被吞掉。
- **舍入**：默认就近舍入，恰好在中间时取偶（round-to-nearest-even）。实现量化时取偶规则写错，常常导致与参考实现差一个 ULP。
- 带块级 scale 的格式（MXFP8、MXFP4、NVFP4、block-wise FP8）见 3.7。

### 8.7 峰值算力、Roofline 与性能估算

**峰值算力** = SM 数 × 每个 SM 每周期的 FLOPs × 时钟频率。H100 SXM 的稠密峰值约为 BF16 989 TFLOPS、FP8 1979 TFLOPS，HBM 带宽 3.35 TB/s。规格书里常列的"稀疏"算力是 2:4 结构化稀疏的数字，是稠密的 2 倍，估算时要用稠密值。

**Ridge point** = 峰值算力 / 峰值带宽。H100 BF16 约为 989 / 3.35 ≈ 295 FLOP/Byte。算术强度低于它就是 memory-bound，高于它是 compute-bound（Roofline 的用法见 2.3 详解 2）。

**decode 的算术强度约等于 batch**：BF16 权重乘 B 个 token，FLOPs 约 2·B·K·N，读权重约 2·K·N 字节，强度约为 B。所以在 H100 上，batch 到两三百之前，线性层都是访存瓶颈。Attention 读的是每条序列各自的 KV Cache，不能在请求之间共享，batch 再大也是访存瓶颈。

**常用估算公式**（N 为参数量）：

| 量 | 公式 |
|---|---|
| 每 token 前向 FLOPs | ≈ 2N（另加 attention 的 $4 \cdot L \cdot S \cdot d$，长上下文时才明显） |
| 每 token 训练 FLOPs | ≈ 6N（前向 2N + 反向 4N，见 4.4 Q13） |
| 权重显存 | N × 每参数字节数 |
| 每 token KV Cache | 2 × 层数 × KV head 数 × head_dim × 字节数（见 6.2） |
| batch 1 decode 速度上界 | 带宽 /（权重字节数 + 本步读取的 KV 字节数）（见 5.3.3） |
| prefill 耗时下界 | 2N × prompt 长度 /（峰值算力 × MFU） |

**例子：Llama-3-8B 在一张 H100 上，BF16**（32 层，hidden 4096，32 个 query head，8 个 KV head，head_dim 128，FFN 14336，词表 128256）：

1. **参数量**：每层 attention 约 4096 × (4096 + 2 × 1024) + 4096 × 4096 ≈ 41.9M，SwiGLU 约 3 × 4096 × 14336 ≈ 176.2M，32 层合计约 6.98B；embedding 与 lm_head 不共享，各 128256 × 4096 ≈ 0.53B。总计约 8.0B，权重约 16 GB。
2. **decode 上界**：16 GB / 3.35 TB/s ≈ 4.8 ms，即 batch 1 最多约 210 tok/s；实际能用到带宽的 70%～85%，大约 150～180 tok/s。
3. **KV Cache**：每 token 2 × 32 × 8 × 128 × 2 B = 128 KB；8K 上下文每条序列 1 GB。80 GB 显存扣掉权重和运行时开销，大约还能放五六十条 8K 序列，这就是并发上限。
4. **prefill**：2K token 的 prompt 约 2 × 8×10⁹ × 2048 ≈ 3.3×10¹³ FLOPs，attention 只多约 2×10¹² FLOPs；按 60% MFU 算约 55 ms，这是 TTFT 中计算部分的量级。

### 8.8 集合通信原语一览

N 张卡，每张卡数据量为 D，按 ring 算法统计每卡的发送量：

| 原语 | 做什么 | 每卡发送量 | 典型用途 |
|---|---|---|---|
| Broadcast | 一张卡的数据发给所有卡 | ≈ D | 初始化时分发权重 |
| Reduce | 求和到一张卡 | ≈ D | — |
| All-Reduce | 求和，每张卡都拿到完整结果 | 2(N−1)/N · D | DP 梯度同步，TP 行切后的输出 |
| Reduce-Scatter | 求和，每张卡只拿到 1/N | (N−1)/N · D | ZeRO / FSDP 的梯度，Sequence Parallel |
| All-Gather | 每张卡出 1/N，拼成完整数据给所有卡 | (N−1)/N · D | FSDP 取参数，Sequence Parallel |
| All-to-All | 每张卡给每张卡发一份不同的数据 | (N−1)/N · D | MoE 的 dispatch / combine，Ulysses |
| Send / Recv | 点对点 | D | PP 传激活，PD 分离传 KV |

- **All-Reduce = Reduce-Scatter + All-Gather**。Sequence Parallel、ZeRO 都是利用这个分解，把中间的计算放到"每卡只有 1/N"的状态下做（见 1.2 第 7 节、7.2）。
- **算法带宽与总线带宽**：nccl-tests 报两个数，algbw = 数据量 / 耗时，busbw 再乘上与算法相关的系数（All-Reduce 为 2(N−1)/N），可以直接与链路带宽比较，判断有没有跑满（见 7.7）。
- 延迟与带宽的权衡：ring 带宽最优但延迟随 N 线性增长，小消息用 tree 更好（见 7.3）。

### 8.9 LLM 推理一次前向与采样

**一次前向的流程**：

1. 文本经 tokenizer（BPE 等）变成 token id，套 chat template；
2. 查 embedding 表得到 hidden；
3. L 层 decoder，每层：RMSNorm → Attention（QKV 投影、RoPE、写入 KV Cache、计算 attention、O 投影）→ 残差加 → RMSNorm → MLP（SwiGLU）→ 残差加（RMSNorm 见 6.10，SwiGLU 见 6.14）；
4. 最后一层 RMSNorm → lm_head 得到词表大小的 logits（只需要最后一个位置的）；
5. 采样得到下一个 token，增量 detokenize 后流式返回。

**采样方法**：

| 方法 | 做法 |
|---|---|
| Greedy | 取 argmax，结果确定 |
| Temperature | logits 除以 T 再 softmax；T < 1 更集中，T > 1 更发散，T → 0 退化为 greedy |
| Top-k | 只在概率最高的 k 个 token 中采样 |
| Top-p（nucleus） | 按概率从高到低累加，取累计概率刚达到 p 的最小集合，在其中采样 |
| Min-p | 只保留概率不低于"最大概率 × p"的 token |
| 重复惩罚 | repetition / presence / frequency penalty，按 token 是否出现过、出现次数调低其 logits |
| Beam search | 保留多个候选序列；服务场景很少用，代价高 |

- **常见顺序**：先做惩罚 → 温度 → top-k / top-p / min-p 截断 → 归一化后采样。
- **工程问题**：词表十几万，top-p 需要排序，按朴素写法开销不小；FlashInfer 等用基于拒绝采样的免排序 kernel。投机解码的验证也依赖同一套采样分布（见 4.4 Q9）。
- **停止条件**：EOS、stop 字符串、最大长度。
- **增量 detokenize**：一个汉字或 emoji 可能被拆成多个 token，前几个 token 单独解码会得到半个 UTF-8 字符，要等凑齐再输出。
- **确定性**：即使 greedy，batch 大小不同时可能走不同的 kernel 或归约顺序，结果出现分叉（见 3.6 Q3、8.4）。

### 8.10 怎样正确地测性能

| 坑 | 后果 | 正确做法 |
|---|---|---|
| 不热身 | 首次运行包含 JIT 编译、cuBLAS 选算法、显存分配，耗时偏大 | 先跑若干次再计时；对比两个版本时，两边都要热身 |
| 用 `time.time()` 直接计时 | GPU 是异步的，只量到了 CPU 下发的时间 | 用 CUDA Event，或计时前后 `torch.cuda.synchronize()` |
| 只跑一次、只看平均值 | 被偶发抖动带偏 | 重复多次，报中位数和 p90 / p99；两组结果的差距必须明显大于各自的波动，否则是噪声 |
| L2 缓存是热的 | 小于 50 MB 的数据第二次就在 L2 里，带宽虚高 | 每次迭代前写一块大于 L2 的缓冲区把 L2 冲掉，或者用大于 L2 的数据 |
| 时钟不稳 | boost、温度降频、功耗墙让同一个 kernel 时快时慢 | 比较 kernel 时锁频（`nvidia-smi -lgc`），并记录频率；共享机器上先确认没有别的进程 |
| 微基准被编译器优化掉 | 结果没被使用，计算被消除，测出"超过峰值" | 把结果写回内存或参与后续计算；测出的值超过理论峰值，就说明测错了 |
| 用 Nsight Compute 的时间当真实耗时 | ncu 默认把时钟锁在基础频率并串行化 kernel | ncu 只用来看指标；要看真实耗时用 nsys 或 `--clock-control none` |
| 口径不清 | 结果无法复现、无法比较 | 写明硬件、驱动与 CUDA 版本、dtype、batch、序列长度、是否包含前后处理 |

```python
import torch

def bench(fn, iters=100, warmup=10):
    """返回 fn 的 GPU 耗时中位数（毫秒）。"""
    for _ in range(warmup):
        fn()
    flush = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="cuda")   # 大于 L2
    start = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush.zero_()                      # 冲掉 L2
        start[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize()
    t = sorted(s.elapsed_time(e) for s, e in zip(start, end))
    return t[len(t) // 2]
```

`triton.testing.do_bench` 的做法与此类似。端到端的服务压测还要固定请求分布（输入、输出长度）和并发数，在满足 SLO 的前提下比较吞吐（goodput），而不是只比峰值吞吐。

## 第 9 章 CUDA 手写题模板

> 面试手撕最常考的几个 kernel：归约、Softmax、前缀和、转置、分块 GEMM。每节给出思路、可以默写的代码和常见追问。本章的代码块按顺序拼起来就是一个完整的 `.cu` 文件，已在 RTX 5090（sm_120，CUDA 13.2）上编译，并与 CPU 参考结果对拍通过，测试覆盖了不整除、长度小于 32、含 `-inf` 等边界情况。文中的带宽和吞吐也是在这张卡上测的：数据都大于 L2，未锁频，取 21 次的中位数，p10 到 p90 的波动在 4% 以内。前文已有的写法不再重复：GEMV 见 2.3 详解 4，RMSNorm 见 6.10，超长一维向量的 Softmax 见 3.4 代码题，swizzle 转置见 2.5 六，FlashAttention 见 1.6 Q7。

### 9.1 通用骨架

后面各节都会用到下面这几样，手写时先把它们写出来：

- **错误检查**：kernel 启动后立刻 `cudaGetLastError()`，能查出启动参数错误；kernel 内部越界之类的执行错误是异步报告的，要到下一次同步才暴露，调试时在启动后加 `cudaDeviceSynchronize()`。
- **warp / block 归约**：用 `__shfl_xor_sync` 做蝶形交换，结束后 32 个 lane 都拿到结果；用 `__shfl_down_sync` 则只有 lane 0 的结果有效。block 归约先在 warp 内归约，再由各 warp 的 lane 0 写进 shared memory 做第二轮。

```cuda
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);         \
            exit(1);                                                       \
        }                                                                  \
    } while (0)
// 用法：kernel<<<grid, block>>>(...); CUDA_CHECK(cudaGetLastError());

struct Sum { __device__ float operator()(float a, float b) const { return a + b; } };
struct Max { __device__ float operator()(float a, float b) const { return fmaxf(a, b); } };

// warp 内归约：xor 蝶形交换，结束后 32 个 lane 都拿到结果
template <class Op>
__device__ __forceinline__ float warp_reduce(float v, Op op) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = op(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// block 内归约：要求 blockDim.x 是 32 的倍数，且 block 内所有线程都调用；结果广播给所有线程
template <class Op>
__device__ float block_reduce(float v, Op op, float init) {
    __shared__ float smem[32];                     // 一个 block 最多 32 个 warp
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_reduce(v, op);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = lane < (blockDim.x >> 5) ? smem[lane] : init;
    v = warp_reduce(v, op);                        // 每个 warp 都归约一遍，省掉一次广播
    __syncthreads();                               // 下一次调用会覆盖 smem，先等所有线程读完
    return v;
}
```

- **grid-stride 循环**：`for (i = 全局线程号; i < n; i += 总线程数)`。grid 大小与数据量解耦，可以只启动"一波"（SM 数 × 每个 SM 能驻留的 block 数），让每个线程多处理几个元素，摊薄归约之类的收尾开销。
- **block 大小**：一般取 128～256，必须是 32 的倍数。太小时每个 SM 先撞上驻留 block 数的上限，占用率上不去；太大时 `__syncthreads()` 要等的线程多。
- **索引**：大张量的地址用 `size_t` 计算，`int` 相乘会溢出（2.1 检查清单第 2 条）。
- **对拍**：CPU 上用 double 算参考值。浮点求和的顺序不同，结果本来就不会逐位相同，按相对误差比较，容差按数据类型和累加长度定（FP32 一般 1e-5～1e-4）；整数结果必须逐位一致。测试尺寸要包含 1、小于 32、不整除 block 大小的情况。

### 9.2 归约（Reduce）

**题目**：求长度为 n 的 float 数组之和（或最大值）。

**思路**：分层归约。每个线程先串行累加自己负责的元素，再 warp 内 shuffle，再 block 内经 shared memory 汇总，最后跨 block 合并。跨 block 有两种做法：每个 block 做一次 `atomicAdd`，或者写出部分和再归约一次。

```cuda
// 每个线程先串行累加自己负责的元素：grid-stride + float4 向量化
__device__ float thread_sum(const float* __restrict__ x, int n) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);    // 要求 x 按 16 字节对齐
    float s = 0.f;
    for (int i = tid; i < n / 4; i += stride) {
        float4 v = x4[i];
        s += (v.x + v.y) + (v.z + v.w);
    }
    for (int i = n / 4 * 4 + tid; i < n; i += stride)          // 尾部不足 4 个的元素
        s += x[i];
    return s;
}

// 写法一：每个 block 归约后做一次 atomicAdd。*out 需先清零；累加顺序不固定，结果不能逐位复现
__global__ void reduce_sum_atomic(const float* __restrict__ x, float* out, int n) {
    float s = block_reduce(thread_sum(x, n), Sum{}, 0.f);
    if (threadIdx.x == 0) atomicAdd(out, s);
}

// 写法二：每个 block 写出部分和，再用同一个 kernel、一个 block 归约部分和。grid 固定时结果确定
__global__ void reduce_sum_partial(const float* __restrict__ x, float* partial, int n) {
    float s = block_reduce(thread_sum(x, n), Sum{}, 0.f);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}
// 启动：nblk 取一波，如 SM 数 × 4
// reduce_sum_partial<<<nblk, 256>>>(x, partial, n);
// reduce_sum_partial<<<1, 1024>>>(partial, out, nblk);
```

**经典的七步优化**（NVIDIA 的 *Optimizing Parallel Reduction in CUDA*，面试常让你讲演进过程）：

| 版本 | 改动 | 解决了什么 |
|---|---|---|
| 1 交错寻址 | `if (tid % (2*s) == 0) sdata[tid] += sdata[tid + s]` | 基线。warp 内分支发散严重，`%` 也慢 |
| 2 交错寻址、连续线程 | 改成 `index = 2*s*tid` | 消除了发散，但引入 bank conflict |
| 3 顺序寻址 | `for (s = blockDim.x/2; s > 0; s >>= 1) if (tid < s) sdata[tid] += sdata[tid + s]` | 没有 bank conflict；但第一轮就有一半线程空闲 |
| 4 加载时先加一次 | 每个线程读两个元素，相加后再写 shared memory | block 数减半，空闲线程少一半 |
| 5 展开最后一个 warp | `s <= 32` 后不再 `__syncthreads()` | 省掉同步和循环开销 |
| 6 完全展开 | block 大小作模板参数，循环全部展开 | 省掉循环控制 |
| 7 每个线程处理多个元素 | grid-stride 累加，再做树形归约 | 线程内串行累加没有同步开销，收益最大 |

上面的模板就是"第 7 步 + 用 shuffle 代替 shared memory 树形归约"。

**常见追问**：

- **第 5 步的老写法在新卡上为什么有问题**：它用 `volatile` shared memory、不加同步，依赖"warp 内 32 个线程步调一致"。Volta 起 warp 内线程可以独立调度（8.1），这个假设不成立，要加 `__syncwarp()`，或者直接用 shuffle。
- **求最大值 / argmax**：求最大值把 `Sum` 换成 `Max`、初值换成 `-INFINITY`。argmax 要同时交换值和下标两个量，值相等时取较小的下标，结果才确定。
- **上限在哪**：归约读 4n 字节，几乎不算，是纯访存瓶颈，能跑到 HBM 带宽的九成左右就到头了。RTX 5090 上 6400 万个 float（256 MB）实测 1.64 TB/s，是峰值 1.79 TB/s 的 91%；同一张卡上 `cudaMemcpy` 设备内拷贝（一读一写）只有 1.52 TB/s，纯读比读写混合更容易跑满。两种写法速度相同，多一次 kernel 启动可以忽略。
- **结果为什么每次不一样**：浮点加法不满足结合律，`atomicAdd` 的到达顺序每次不同（8.4）。要逐位复现就用写法二，并固定 grid 大小。
- **实际工程**：直接用 `cub::DeviceReduce::Sum` 或 `torch.sum`；手写归约通常是为了融合进别的 kernel（如 RMSNorm、Softmax）。

### 9.3 Softmax（按行）

**题目**：对 [M, N] 矩阵逐行做 softmax（attention score、词表 logits）。

**思路**：

- **数值稳定**：先减去行最大值。朴素写法读三遍（求最大值、求指数和、写出）；online softmax 一遍同时得到最大值和指数和，第二遍写出，总共读两遍、写一遍。合并公式的推导见 1.6 Q6、4.4 Q1。
- **按 N 选线程映射**：N 在一两千以内，一个 warp 处理一行，归约只用 shuffle；N 更大（十几万的词表 logits）时一个 block 处理一行；M 很小而 N 极大时一行要多个 block 协作，见 3.4 代码题。

```cuda
// 合并两组 online softmax 统计量：(m, l) 表示最大值 m，以及以 m 为基准的指数和 l
__device__ __forceinline__ void online_merge(float& m, float& l, float m2, float l2) {
    float mn = fmaxf(m, m2);
    if (mn == -INFINITY) return;                   // 两边都为空：避免 -inf - (-inf) = NaN
    l = l * __expf(m - mn) + l2 * __expf(m2 - mn);
    m = mn;
}

// 写法一：一个 warp 处理一行，适合 N 在一两千以内。block = 256，即每个 block 处理 8 行
__global__ void softmax_warp_row(const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= M) return;                          // 整个 warp 一起退出，不影响 shuffle
    const float* xr = x + (size_t)row * N;
    float* yr = y + (size_t)row * N;
    float m = -INFINITY, l = 0.f;
    for (int i = lane; i < N; i += 32)             // 第一遍：每个元素看作 (x_i, 1) 合并进来
        online_merge(m, l, xr[i], 1.f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)         // warp 内合并 32 组 (m, l)
        online_merge(m, l, __shfl_xor_sync(0xffffffff, m, off),
                           __shfl_xor_sync(0xffffffff, l, off));
    const float inv = 1.f / l;
    for (int i = lane; i < N; i += 32)             // 第二遍：写出
        yr[i] = __expf(xr[i] - m) * inv;
}

// 写法二：一个 block 处理一行，适合 N 很大（如十几万的词表 logits）。block = 512 或 1024
__global__ void softmax_block_row(const float* __restrict__ x, float* __restrict__ y, int N) {
    const float* xr = x + (size_t)blockIdx.x * N;
    float* yr = y + (size_t)blockIdx.x * N;
    float m = -INFINITY, l = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        online_merge(m, l, xr[i], 1.f);
    const float gm = block_reduce(m, Max{}, -INFINITY);                          // 整行最大值
    const float gl = block_reduce(m == -INFINITY ? 0.f : l * __expf(m - gm), Sum{}, 0.f);
    const float inv = 1.f / gl;
    for (int i = threadIdx.x; i < N; i += blockDim.x)
        yr[i] = __expf(xr[i] - gm) * inv;
}
```

**常见追问**：

- **为什么要减最大值**：FP32 的 `exp(x)` 在 x > 88.7 时就溢出成 inf。减去最大值后每一项都不超过 1，且至少有一项等于 1，分母不小于 1，不会除以 0。
- **`__expf` 和 `expf`**：`__expf` 是硬件近似指令（一次乘法加 SFU 的 `ex2`），快，误差随 |x| 增大；softmax 的输入减过最大值后都不大于 0，误差可以接受。编译选项 `--use_fast_math` 会把所有 `expf` 都换成 `__expf`。
- **每个元素算两次 exp 是否浪费**：可以改成只在最大值更新时才重缩放（`v > m` 时 `l = l * exp(m - v) + 1`，否则 `l += exp(v - m)`），每个元素一次 exp。但要单独处理开头就是 `-inf` 的情况，否则会算出 `exp(NaN)`。这里是访存瓶颈，两次 exp 并不拖慢。
- **整行都是 `-inf`**（被 mask 掉的整行）：上面的写法会输出 NaN，实际实现要特判，输出全 0。
- **融合**：scale、mask、temperature 都可以在读入时一起做；attention 里进一步把 softmax 融进 FlashAttention，分数矩阵 S 不落 HBM。
- **第二遍读的代价**：RTX 5090 上 65536×1024 的 warp 版，按"两读一写"折算是 2.0 TB/s，超过了 HBM 峰值 1.79 TB/s。原因是一个 block 的 8 行只有 32 KB，第二遍读基本命中缓存，实际 HBM 流量接近一读一写。折算结果超过峰值，说明计数的假设错了（8.10），不是硬件更快。想保证只读一次 HBM，就把整行留在寄存器里（6.10 RMSNorm 的做法）。
- **LayerNorm**：骨架相同，做两次归约（均值、方差）。方差若用 E[x²] − E[x]²，均值远大于标准差时会因大数相减丢失精度；数据在寄存器里时，先求均值，再求 Σ(x − μ)² 即可。只能扫一遍时用 Welford 算法，两组统计量 (n_a, μ_a, M2_a) 与 (n_b, μ_b, M2_b) 的合并公式为：n = n_a + n_b，δ = μ_b − μ_a，μ = μ_a + δ·n_b / n，M2 = M2_a + M2_b + δ²·n_a·n_b / n，方差 = M2 / n。

### 9.4 前缀和（Scan）

**题目**：求数组的前缀和。inclusive：y_i = x_0 + … + x_i；exclusive：y_i = x_0 + … + x_{i−1}，y_0 = 0，等于 inclusive 结果减去 x_i。

**用途**（面试常问"scan 在推理里用在哪"）：

- **按条件过滤**（stream compaction）：对"是否保留"的 0/1 标志做 exclusive scan，结果就是每个保留元素在输出中的位置。
- **MoE 按 expert 重排 token**：先统计每个 expert 分到的 token 数，做 exclusive scan 得到每个 expert 在输出缓冲区里的起始偏移，再把 token 写到对应位置。
- **变长 batch 的 `cu_seqlens`**：各序列长度的 exclusive scan。
- **top-p 采样**：排序后概率的累加和。
- **基数排序**：每一轮的桶计数做 scan 得到写出位置。

**两种并行算法**：

| 算法 | 步数 | 总工作量 | 特点 |
|---|---|---|---|
| Hillis-Steele | log n | O(n log n) | 第 k 步每个元素加上左边距离 2^k 的值。写法简单，warp 内用 shuffle 正合适 |
| Blelloch（up-sweep + down-sweep） | 2 log n | O(n) | 工作量最优，适合在 shared memory 里处理大块数据；down-sweep 直接得到 exclusive 结果 |

GPU 上常用分层组合：warp 内用 Hillis-Steele（shuffle）→ block 内对各 warp 的总和再 scan 一次 → 跨 block 用三阶段。

```cuda
// warp 内 inclusive scan（Hillis-Steele）：第 k 步加上左边距离 2^k 的值
__device__ __forceinline__ int warp_inclusive_scan(int v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int t = __shfl_up_sync(0xffffffff, v, off);
        if (lane >= off) v += t;
    }
    return v;
}

// block 内 inclusive scan：要求 blockDim.x 是 32 的倍数；*total 返回整个 block 的总和
__device__ int block_inclusive_scan(int v, int* total) {
    __shared__ int warp_sum[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
    v = warp_inclusive_scan(v);                    // 1. 各 warp 内部 scan
    if (lane == 31) warp_sum[wid] = v;             //    lane 31 拿到的是本 warp 的总和
    __syncthreads();
    if (wid == 0) {                                // 2. 第一个 warp 对各 warp 的总和再 scan
        int s = lane < nwarp ? warp_sum[lane] : 0;
        warp_sum[lane] = warp_inclusive_scan(s);
    }
    __syncthreads();
    if (wid > 0) v += warp_sum[wid - 1];           // 3. 加上前面所有 warp 的总和
    *total = warp_sum[nwarp - 1];
    __syncthreads();                               // 再次调用前保证 warp_sum 已读完
    return v;
}

constexpr int SCAN_BLOCK = 1024;                   // 每个 block 处理 1024 个元素，每线程 1 个

// 阶段 1：块内 scan，并写出每块的总和
__global__ void scan_block(const int* in, int* out, int* block_sums, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total;
    int v = block_inclusive_scan(i < n ? in[i] : 0, &total);
    if (i < n) out[i] = v;
    if (threadIdx.x == 0) block_sums[blockIdx.x] = total;
}

// 阶段 3：每块加上前面所有块的总和
__global__ void add_block_offset(int* out, const int* block_scan, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x > 0 && i < n) out[i] += block_scan[blockIdx.x - 1];
}

// 任意长度的 inclusive scan，允许 in == out。tmp 至少 n / 1023 + 4 个 int
void inclusive_scan(const int* in, int* out, int n, int* tmp) {
    const int nb = (n + SCAN_BLOCK - 1) / SCAN_BLOCK;
    scan_block<<<nb, SCAN_BLOCK>>>(in, out, tmp, n);
    if (nb > 1) {
        inclusive_scan(tmp, tmp, nb, tmp + nb);    // 阶段 2：对各块总和递归做 scan（原地）
        add_block_offset<<<nb, SCAN_BLOCK>>>(out, tmp, n);
    }
}
```

**常见追问**：

- **为什么 `in == out` 也安全**：每个元素只被同一个线程读写，而且读在 `block_inclusive_scan` 的同步之前、写在之后。
- **还能怎么快**：这个三阶段写法读写全局内存各两遍（阶段 1、阶段 3），而下限是各一遍。改进有两步：一是每个线程处理多个连续元素（先在寄存器里串行 scan，再做 block scan）；二是单遍的 decoupled look-back（Merrill & Garland 2016，CUB 的 `DeviceScan` 用的就是它）：每个 block 算完自己的总和就发布出来，后面的 block 向前查看已发布的值来得到偏移，不必等全局阶段 2。RTX 5090 上 6400 万个 int，按"读一遍、写一遍"的最少字节数折算，本节写法 668 GB/s，CUB 1512 GB/s，快 2.3 倍，已经和 `cudaMemcpy` 设备内拷贝一样快。
- **浮点前缀和**：不同算法的加法顺序不同，结果会有舍入差异；累计概率这类场景最后一项不一定恰好等于 1，采样时要用最后一项作为总和，不要假设它是 1。

### 9.5 矩阵转置

**题目**：把行主序的 [rows, cols] 矩阵转置成 [cols, rows]。

**思路**：

- **朴素写法**：读合并则写跨步（反之亦然）。跨步的一侧，每个线程写 4 字节，却要占用一个 32 字节的 sector。
- **标准写法**：用 32×32 的 tile 经 shared memory 中转，从全局内存读和写回全局内存都按行合并。按列读 shared memory 会有 32 路 bank conflict，用 padding（`[32][33]`）或 swizzle 消除（swizzle 写法和 bank 的推导见 2.5 六）。
- **block 用 32×8 而不是 32×32**：每个线程搬 4 个元素，索引计算摊薄，每个线程也有更多独立的访存同时在途。

```cuda
// 朴素：读 A 合并，写 B 跨步
__global__ void transpose_naive(const float* __restrict__ A, float* __restrict__ B,
                                int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) B[(size_t)c * rows + r] = A[(size_t)r * cols + c];
}

// shared memory 分块 + padding。block = (32, 8)，grid = (ceil(cols/32), ceil(rows/32))
constexpr int TP_TILE = 32, TP_ROWS = 8;
__global__ void transpose_padded(const float* __restrict__ A, float* __restrict__ B,
                                 int rows, int cols) {
    __shared__ float tile[TP_TILE][TP_TILE + 1];   // 每行多 1 个，按列读时错开 bank
    const int bx = blockIdx.x * TP_TILE, by = blockIdx.y * TP_TILE;
    const int tx = threadIdx.x, ty = threadIdx.y;
    for (int k = 0; k < TP_TILE; k += TP_ROWS) {   // 按行合并读 A
        int r = by + ty + k, c = bx + tx;
        if (r < rows && c < cols) tile[ty + k][tx] = A[(size_t)r * cols + c];
    }
    __syncthreads();
    for (int k = 0; k < TP_TILE; k += TP_ROWS) {   // 按行合并写 B：B[r][c] = A[c][r]
        int r = bx + ty + k, c = by + tx;
        if (r < cols && c < rows) B[(size_t)r * rows + c] = tile[tx][ty + k];
    }
}
```

**RTX 5090 实测**（8192×8192 FP32，256 MB，有效带宽按读一遍加写一遍计算）：

| 写法 | 有效带宽 | 相对拷贝 |
|---|---|---|
| 拷贝（线程映射相同，但不转置，作为上限） | 1516 GB/s | 100% |
| 朴素 | 843 GB/s | 56% |
| shared memory + padding | 1443 GB/s | 95% |
| shared memory + swizzle（2.5 六） | 1442 GB/s | 95% |

padding 和 swizzle 在这里没有差别：转置每次只读写 4 字节，用不到 shared memory 的向量化访问，padding 破坏 16 字节对齐的缺点体现不出来。

**常见追问**：

- **能不能不搬数据**：PyTorch 的 `.t()`、`transpose` 只改 stride，不拷贝。真正要搬，是因为下游 kernel 要求连续布局；能融合时就让下游直接按转置方式读，例如 GEMM 本身支持转置输入（cuBLAS 的 `transa` / `transb`）。
- **padding 和 swizzle 选哪个**：padding 简单，但每行浪费一个元素，且行首不再 16 字节对齐，不便向量化；swizzle 不浪费空间，能保持向量化读写，CUTLASS 和 FlashAttention 都用 swizzle。

### 9.6 分块 GEMM（Shared Memory + 寄存器分块）

**题目**：手写 FP32 GEMM，C[M, N] = A[M, K] · B[K, N]，全部行主序。多级分块的原理见 1.6 Q1，不整除时的处理见 1.6 Q2。

**写法演进**（面试时先写朴素版保证正确，再逐步优化，每一步说清解决了什么瓶颈）：

| 版本 | 做法 | 每次乘加需要的访存 |
|---|---|---|
| 朴素 | 每个线程算 C 的一个元素 | 2 次全局内存读（靠 L1 / L2 缓存兜底） |
| shared memory 分块 | 32×32 的 tile 先搬进 shared memory | 2 次 shared memory 读 |
| 寄存器分块 | 每个线程算 8×8 个结果，沿 K 做外积 | (8 + 8) / 64 = 0.25 次 shared memory 读 |
| 向量化 + 多级缓冲 | `float4` 搬运，`cp.async` 预取下一块 | 掩盖全局内存延迟 |
| Tensor Core | `mma` / `wgmma` / `tcgen05` | 架构差异见 3.5 一 |

```cuda
// 朴素版：每个线程算 C 的一个元素。block = (16, 16)
__global__ void sgemm_naive(int M, int N, int K, const float* __restrict__ A,
                            const float* __restrict__ B, float* __restrict__ C) {
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M || c >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[(size_t)r * K + k] * B[(size_t)k * N + c];
    C[(size_t)r * N + c] = acc;
}

// 分块版：一个 block（256 线程）算 128×128 的 C 块，每个线程算 8×8 个元素
// 启动：grid = (ceil(N/128), ceil(M/128))，block = 256
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
__global__ void __launch_bounds__(256)
sgemm_tiled(int M, int N, int K, const float* __restrict__ A,
            const float* __restrict__ B, float* __restrict__ C) {
    __shared__ float As[BK][BM + 4];               // A 块转置存放；+4 让转置写入没有 bank conflict
    __shared__ float Bs[BK][BN];
    const int tid = threadIdx.x;
    const int ty = tid / (BN / TN), tx = tid % (BN / TN);   // 16 × 16 个线程
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float a[TM], b[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        // 1. 搬运 A[m0:m0+128, k0:k0+8] 和 B[k0:k0+8, n0:n0+128]，越界补 0
        for (int i = tid; i < BM * BK; i += blockDim.x) {
            int r = i / BK, c = i % BK, gr = m0 + r, gc = k0 + c;
            As[c][r] = (gr < M && gc < K) ? A[(size_t)gr * K + gc] : 0.f;
        }
        for (int i = tid; i < BK * BN; i += blockDim.x) {
            int r = i / BN, c = i % BN, gr = k0 + r, gc = n0 + c;
            Bs[r][c] = (gr < K && gc < N) ? B[(size_t)gr * N + gc] : 0.f;
        }
        __syncthreads();
        // 2. 沿 BK 做外积：每读 8 + 8 个数，做 64 次乘加
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[k][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + j * (BN / TN)];  // 列跨步分配，见下文
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();                           // 下一轮搬运会覆盖 As / Bs
    }
    // 3. 写回，带边界判断
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int r = m0 + ty * TM + i, c = n0 + tx + j * (BN / TN);
            if (r < M && c < N) C[(size_t)r * N + c] = acc[i][j];
        }
}
```

**RTX 5090 实测**（M = N = K = 4096，FP32，cuBLAS 设为不用 TF32）：

| 写法 | 吞吐 | 相对 cuBLAS |
|---|---|---|
| 朴素 | 6.8 TFLOPS | 10% |
| 分块（本节） | 39.1 TFLOPS | 59% |
| `cublasSgemm` | 66.3 TFLOPS | 100% |

**常见追问**：

- **为什么 A 块要转置存放**：计算时每个线程沿 m 方向取 8 个连续元素，转置后它们在 shared memory 里连续。
- **为什么 As 每行加 4 个元素**：搬运时一个 warp 的 32 个线程写 `As[c][r]`，c 取 8 个值、r 取 4 个值。不加 padding 时地址是 128c + r，bank 号只由 r 决定，32 个写入挤在 4 个 bank 上，是 8 路冲突；加 4 个元素后地址是 132c + r，bank 号变成 (4c + r) mod 32，正好错开。
- **为什么每个线程负责的列是跨步的**（`tx + j * 16`，而不是连续的 8 列）：连续分配时，同一个 warp 的 16 个 `tx` 访问 `tx * 8 + j`，每 4 个 `tx` 落在同一个 bank 上，是 4 路冲突；跨步分配后相邻 `tx` 访问相邻地址，没有冲突，写回 C 时也是合并的。
- **寄存器**：累加器 64 个，加上 a、b 各 8 个和索引，`-Xptxas -v` 报告每个线程 126 个寄存器，每个 SM 只能驻留 2 个 block。这类 kernel 靠每个线程内部的指令级并行掩盖延迟，占用率低一些没关系。`__launch_bounds__(256)` 告诉编译器 block 大小，编译器可以放心给每个线程分配更多寄存器。
- **离 cuBLAS 还差什么**：`float4` 向量化搬运；双缓冲或 `cp.async` 多级流水，让搬运与计算重叠；warp 级分块；按形状选 tile 大小和 split-K；FP16 / BF16 要用 Tensor Core。

### 9.7 手写题的答题顺序

1. 先说清数据布局（行主序还是列主序）和线程映射（一个线程、一个 warp、一个 block 各负责什么）；
2. 写出能跑对的朴素版，再逐步优化，每一步说清解决的是哪个瓶颈；
3. 检查边界、对齐和同步，代码缺陷的检查清单见 2.1；
4. 说明怎么验证（与 CPU 或 PyTorch 对拍，测试尺寸包含不整除的情况）和怎么测速（8.10），并用 roofline 估算上限，说明测出的结果离上限还有多远。

## 第 10 章 Python 与 C++ 基础

> 推理框架和算子岗的面试几乎都会问几道语言题：Python 考对象模型、内存管理和并发，C++ 考对象生命周期、多态、STL 和并发。前文已展开的不再重复：GIL、asyncio、装饰器见 3.1 Q8–Q12；inline 与宏、左值与右值、移动语义、智能指针、可变参数模板、怎么看编译产物见 1.6 Q8–Q12；LRU Cache 见 3.3；PyTorch 张量的 view 与拷贝见 1.2。本章代码和注释里写的输出都实际运行过（Python 3.13；g++ 9.4 与 g++ 11，`-std=c++17`；CUDA 片段用 nvcc 13.2；求值顺序和大小端另在 aarch64 的 g++ 13 上跑过），注明"编译错误"的写法也逐一确认过确实编译不过。五道 C++ 手写题都用 AddressSanitizer 和 UBSan 测过，其中涉及多线程的三道还用 ThreadSanitizer 跑过；memmove 与 `std::memmove` 用 20 万组随机的重叠区间对拍过。

### 10.1 Python

#### 对象模型与参数传递

- **变量是名字，不是盒子**：赋值只是把名字绑定到对象上，不拷贝对象。函数传参传的是对象引用：在函数里修改可变对象，调用方看得到；给形参重新赋值，调用方看不到。
- **可变与不可变**：list、dict、set、bytearray 和大多数自定义对象可变；int、float、str、tuple、frozenset、bytes 不可变。tuple 本身不可变，但它里面的 list 仍然可以改。
- **`is` 与 `==`**：`is` 比较是不是同一个对象，`==` 比较值（调用 `__eq__`）。和 None 比较用 `is`。CPython 缓存了 −5 到 256 的小整数，部分字符串也会被驻留，所以 `a is b` 有时恰好为 True，这是实现细节，不能依赖。

**易错题**（面试常让你说输出）：

```python
# 1. 默认参数只在 def 执行时求值一次，之后每次调用共用同一个 list
def append(x, buf=[]):
    buf.append(x)
    return buf
print(append(1), append(2))        # [1, 2] [1, 2]
# 正确写法：def append(x, buf=None): 然后 buf = [] if buf is None else buf

# 2. 列表乘法复制的是引用，三行是同一个 list
grid = [[0] * 3] * 3
grid[0][0] = 1
print(grid)                        # [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
# 正确写法：grid = [[0] * 3 for _ in range(3)]

# 3. 闭包延迟绑定：lambda 被调用时才去查 i，此时循环已结束
fs = [lambda: i for i in range(3)]
print([f() for f in fs])           # [2, 2, 2]
# 正确写法：[lambda i=i: i for i in range(3)]

# 4. list 的 += 是原地修改：tuple 里的 list 先被改成功，随后给 tuple 元素赋值时报错
t = ([1],)
try:
    t[0] += [2]
except TypeError:
    print(t)                       # ([1, 2],)

# 5. 函数里只要给 x 赋过值，x 在整个函数里都是局部变量
x = 10
def f():
    print(x)
    x = 20
try:
    f()
except UnboundLocalError:
    print("UnboundLocalError")     # 要改外层变量需声明 global x（嵌套函数里用 nonlocal）
```

#### 深拷贝与浅拷贝

- `b = a` 不拷贝，只是多一个名字。
- 浅拷贝（`copy.copy(a)`、`a[:]`、`list(a)`、`d.copy()`）只复制最外层容器，里面的元素仍然共享。
- 深拷贝（`copy.deepcopy`）递归复制所有层，用一个 memo 字典记录已复制的对象，所以能处理循环引用。复制整个模型（如 EMA 权重、投机解码的草稿模型初始化）用 `copy.deepcopy(model)`。
- PyTorch 里 `clone()` 拷贝数据，`detach()` 共享存储只断开计算图，`view` 和切片共享存储（见 1.2）。

#### 迭代器、生成器与上下文管理器

- **迭代协议**：可迭代对象实现 `__iter__` 返回迭代器，迭代器实现 `__next__`，取完时抛 `StopIteration`。for 循环就是在调这两个方法。
- **生成器**：含 `yield` 的函数，调用时不执行函数体，而是返回一个生成器；每次 `next` 运行到下一个 `yield`，局部变量和执行位置都保存在帧里。好处是惰性、省内存：`sum(x * x for x in range(10**8))` 不会先构造一个一亿个元素的列表。生成器只能遍历一遍；`yield from` 把迭代委托给子生成器。流式输出 token 的接口通常就是生成器。
- **上下文管理器**：`with` 进入时调用 `__enter__`，退出时（包括抛异常）调用 `__exit__(exc_type, exc, tb)`；`__exit__` 返回 True 会吞掉异常。用 `contextlib.contextmanager` 可以把只 `yield` 一次的生成器写成上下文管理器：

```python
import time
from contextlib import contextmanager

@contextmanager
def timer(name):
    t0 = time.perf_counter()
    try:
        yield
    finally:                       # with 块里抛异常也会执行
        print(f"{name}: {time.perf_counter() - t0:.3f}s")

with timer("load"):
    time.sleep(0.1)                # 打印 load: 0.100s（量 GPU 耗时还要先同步，见 8.10）
```

#### 内存管理与垃圾回收

- **引用计数为主**：每个对象记录有多少引用，归零立即释放。`sys.getrefcount(x)` 的结果比实际多 1，因为传参本身也是一次引用。
- **循环引用靠周期检测器**：a 引用 b、b 引用 a 时计数永远不归零，由分代的循环垃圾回收器定期扫描容器对象来回收。`gc.collect()` 手动触发；`gc.disable()` 只关掉这个检测器，引用计数照常工作。
- **`weakref`**：不增加引用计数，用来做缓存或观察者，避免把对象"拽住"。
- **`__del__`** 的调用时机不确定，不要用它释放关键资源，用 `with`。
- **PyTorch 显存为什么不降**：张量被释放后，显存还给 PyTorch 的缓存分配器（caching allocator），不还给驱动，所以 `nvidia-smi` 看到的占用不变；`torch.cuda.empty_cache()` 才把空闲块还回去。看真实占用用 `torch.cuda.memory_allocated()`（张量实际占用）和 `memory_reserved()`（分配器持有的总量）。
- **常见的显存泄漏**：把带计算图的张量存进列表，比如 `losses.append(loss)` 而不是 `loss.item()`，整张计算图连同所有中间激活都被留住。

#### 并发：线程、进程、协程

| 方式 | 适合 | 说明 |
|---|---|---|
| `threading` | I/O 密集；调用会释放 GIL 的 C 扩展（NumPy、PyTorch 的大多数算子） | 纯 Python 计算受 GIL 限制，不能并行 |
| `multiprocessing` | 纯 Python 的 CPU 密集任务 | 进程间不共享内存，参数和结果要 pickle 序列化，开销大 |
| `asyncio` | 大量并发的网络 I/O，如推理服务的 API 层 | 单线程协作式切换，一个阻塞调用就会卡住整个事件循环（见 3.1 Q8） |

- **无 GIL 的 Python**：3.13 起提供实验性的自由线程构建（PEP 703，可执行文件名为 `python3.13t`），3.14 转为正式支持，但仍不是默认构建，C 扩展需要适配。
- **multiprocessing 与 CUDA**：父进程初始化过 CUDA 后，fork 出来的子进程不能再用 CUDA，会报 `Cannot re-initialize CUDA in forked subprocess`，要改用 `spawn` 启动方式。Linux 上 3.13 及以前默认是 fork，3.14 起默认改为 forkserver。spawn 和 forkserver 都会在子进程里重新 import 主模块，所以入口代码必须放在 `if __name__ == "__main__":` 下面，否则子进程会再执行一遍顶层代码并报错。vLLM 的多进程引擎也受这条约束（见 11.6）。
- **DataLoader**：`num_workers > 0` 用多进程绕开 GIL 做数据预处理；`pin_memory=True` 把数据放进锁页内存，H2D 拷贝才能异步（8.5）。

#### 类与对象

- `__new__` 创建对象，`__init__` 初始化它。
- **MRO**：多继承时按 C3 线性化确定方法的查找顺序，用 `Cls.__mro__` 查看。`super()` 找的是 MRO 中的下一个类，不一定是直接父类。
- `@staticmethod` 不接收 self 或 cls；`@classmethod` 接收类本身，常用作备选构造函数（如 `from_pretrained`）；`@property` 把方法变成属性访问。
- **`__slots__`**：不再为每个实例创建 `__dict__`，省内存，属性访问也稍快；代价是不能再动态添加属性。
- **`__call__`**：`model(x)` 调用的是 `nn.Module.__call__`，它先跑注册的 hook 再调 `forward`，所以不要直接调 `forward`。
- **`__eq__` 与 `__hash__`**：只重写 `__eq__` 而不定义 `__hash__`，对象就变得不可哈希，不能放进 set 或当 dict 的键。

#### 常用数据结构的复杂度

| 操作 | 复杂度 | 说明 |
|---|---|---|
| list 下标访问、`append`、`pop()` | O(1)，`append` 为均摊 | 动态数组，容量不够时按比例多分配 |
| list 的 `insert(0, x)`、`pop(0)`、`x in lst` | O(n) | 当队列用要换成 `collections.deque`，两端操作 O(1) |
| dict、set 的查找、插入、删除 | 平均 O(1) | 哈希表；3.7 起 dict 保证按插入顺序遍历 |
| `heapq.heappush` / `heappop` | O(log n) | 小顶堆；取 top-k 用 `heapq.nlargest` |
| `sorted`、`list.sort` | O(n log n) | Timsort，稳定排序 |

#### Python 与 C++ / CUDA 的衔接

- **几种扩展方式**：ctypes / cffi 调用导出 C 接口的动态库；pybind11 / nanobind 写绑定；PyTorch 用 `torch.utils.cpp_extension`（`load_inline` 或 setup.py）编译自定义算子；Triton 直接用 Python 写 kernel。
- **释放 GIL**：C++ 扩展里做长时间计算时要释放 GIL（pybind11 的 `py::gil_scoped_release`），否则其他 Python 线程全被卡住。
- **与 torch.compile 配合**：自定义算子要注册成 custom op（`torch.library.custom_op` 或 C++ 的 `TORCH_LIBRARY`），并提供 fake 实现来推导输出形状，`torch.compile` 才会把它当成一个整体算子，而不是在这里断图。
- **ABI 不一致**：扩展和 PyTorch 本体编译时的 `_GLIBCXX_USE_CXX11_ABI` 不同，加载时会报 undefined symbol（`std::string` 等类型的符号名不同）。用 `torch.compiled_with_cxx11_abi()` 查看 PyTorch 用的是哪种。

### 10.2 C++

#### 指针、引用与数组

- **指针与引用**：
  - 引用是别名：必须在定义时初始化，之后不能改去引用别的对象，也没有"空引用"。
  - 指针可以为空、可以改指向，也可以有多级。
  - `sizeof` 作用于引用，得到的是被引用类型的大小（`sizeof(double&)` 是 8）。
  - 编译器通常用指针实现引用，所以按引用传参和传指针的开销一样。
  - 只读参数优先用 `const T&`，既不拷贝也不可能为空；可能为空或需要改指向时才用指针。
- **`nullptr` 与 `NULL`**：`NULL` 是整数 0（g++ 里是内置的 `__null`）；`nullptr` 的类型是 `std::nullptr_t`，只能转换成指针。有 `f(int)` 和 `f(char*)` 两个重载时：
  - `f(nullptr)` 调用 `f(char*)`；
  - `f(NULL)` 在 g++ 下直接报 `call of overloaded 'f(NULL)' is ambiguous`；
  - 在把 `NULL` 定义成 `0` 的编译器上，`f(NULL)` 会调到 `f(int)`。
- **野指针与悬空指针**：
  - 野指针是没有初始化的指针，指向随机地址。
  - 悬空指针指向的对象已经释放，常见于 `delete` 之后、返回局部变量的地址或引用，以及 vector 扩容后仍拿着旧元素的指针。
  - 两种指针解引用都是未定义行为。
  - 对策：声明时就初始化，`delete` 后置为 `nullptr`；更根本的是用智能指针和容器，不手动管理内存。
- **数组退化**：数组作为函数参数时退化成指针，长度信息丢失。

```cpp
size_t g(int a[10]) { return sizeof(a); }   // 返回 8：形参 a 的类型就是 int*（g++ 给 -Wsizeof-array-argument 警告）
int a[10];                                  // sizeof(a) = 40
char s[] = "hello";                         // sizeof(s) = 6（含结尾的 '\0'），strlen(s) = 5
const char* p = "hello";                    // sizeof(p) = 8，是指针本身的大小

template <class T, size_t N>
constexpr size_t len(T (&)[N]) { return N; }   // 按引用传数组，长度留在类型里；std::size 就是这样实现的
```

- **怎么传数组**：用 `std::array`（定长）、`std::vector`，或者传 `std::span`（C++20）；也可以传指针加长度。
- **复杂声明**：从变量名开始，先往右读、再往左读。
  - `int* p[10]`：10 个 `int*` 组成的数组（指针数组）。
  - `int (*p)[10]`：指向"10 个 int 的数组"的指针（数组指针）。
  - `int (*f)(int)`：函数指针。
  - `int* f(int)`：返回 `int*` 的函数。
  - 函数指针类型难读，一般用 `using Fn = int (*)(int);` 起别名。

#### 类的基础

- **struct 与 class**：唯一的区别是默认访问权限和默认继承方式，struct 默认 public，class 默认 private。习惯上，只装数据、没有不变量要维护的类型用 struct。
- **编译器会自动生成的成员**：默认构造（类里没有声明任何构造函数时）、析构、拷贝构造、拷贝赋值、移动构造、移动赋值，都在用到时才生成。
  - 它们之间的相互抑制规则见下一节"对象的生命周期"。
  - `= default` 显式要求生成，`= delete` 禁止生成（比如禁止拷贝）。
- **必须用初始化列表的情况**：const 成员、引用成员、没有默认构造函数的成员或基类。
  - 其他成员也可以在构造函数体里赋值，但那是先默认构造、再赋值，对 string、vector 这类成员多做了一次工作。
  - C++11 起也可以在成员声明处直接写默认值（`int n = 0;`）。
- **拷贝构造函数的参数为什么必须是引用**：如果按值传，传参本身就要调用拷贝构造，会无限递归。
  - 编译器直接拒绝：g++ 报 `invalid constructor; you probably meant 'A (const A&)'`。
  - 参数加 const，是为了能从 const 对象和临时对象拷贝。
- **深拷贝与浅拷贝**：编译器生成的拷贝构造逐个成员拷贝，指针成员只拷贝地址（浅拷贝）。
  - 两个对象析构时会 `delete` 同一块内存，即 double free：glibc 报 `free(): double free detected`，AddressSanitizer 报 `attempting double-free`。
  - 类里用裸指针管理资源时，要自己写深拷贝（手写题三）。
  - 更好的做法是成员直接用 `std::string`、`std::vector`、`unique_ptr`（零法则）。
- **`explicit`**：只有一个参数（或其余参数都有默认值）的构造函数，可以充当隐式类型转换。

```cpp
struct Buf { explicit Buf(size_t n); };
void use(Buf b);
use(1024);   // 有 explicit：编译错误；去掉 explicit：1024 被悄悄构造成一个 Buf
```

单参数构造函数默认都加 explicit，除非确实需要隐式转换（比如 `std::string` 可以从 `const char*` 隐式构造）。

- **列表初始化 `{}`**：
  - **禁止窄化转换**：`int x{3.5};` 是编译错误。标准规定从变量窄化也是错误，但 g++ 对 `int y{d};` 这种只给 `-Wnarrowing` 警告。
  - **优先匹配 `initializer_list` 构造函数**：

```cpp
std::vector<int> v1(3, 1);   // 3 个 1：{1, 1, 1}
std::vector<int> v2{3, 1};   // 两个元素：{3, 1}
```

- **`this` 指针与静态成员函数**：非静态成员函数有一个隐含的 `this` 参数，指向调用它的对象。静态成员函数没有 this，所以不能访问非静态成员，也不能是 virtual 或 const。
- **友元**：`friend` 让指定的函数或类访问私有成员。友元关系不传递、不继承，也不是双向的。
- **运算符重载**：
  - `::`、`.`、`.*`、`?:`、`sizeof` 不能重载。
  - 赋值运算符返回 `T&`，才能写 `a = b = c`。
  - `operator<<` 要写成非成员函数（常声明为友元），因为左操作数是 `ostream`。
  - 前置和后置自增的写法：

```cpp
struct It {
    int* p;
    It& operator++() { ++p; return *this; }                   // 前置 ++it：修改自己，返回引用
    It operator++(int) { It old = *this; ++p; return old; }   // 后置 it++：int 是区分用的哑参数，多拷贝一次旧值
};
```

所以对迭代器这类类类型，循环里写 `++it` 比 `it++` 省一次拷贝；对 int，编译器优化后两者没有区别。

#### 对象的生命周期

- **构造顺序**：基类 → 成员（按声明顺序，而不是初始化列表的书写顺序）→ 构造函数体。析构顺序完全相反。

```cpp
struct A {
    int b_, a_;                           // b_ 先声明
    A(int x) : a_(x), b_(a_ + 1) {}       // 实际先初始化 b_，此时 a_ 还未初始化：b_ 是垃圾值
};                                        // g++ -Wall 会给出 -Wreorder 警告
```

- **三 / 五 / 零法则**：自定义了析构、拷贝构造、拷贝赋值中的一个（通常因为类直接管理资源），三个都要定义；C++11 再加上移动构造和移动赋值，共五个。最好的做法是零法则：资源交给 RAII 成员（`unique_ptr`、`vector`），类本身一个都不写。
- **自动生成规则**：声明了拷贝操作或析构函数，编译器就不再自动生成移动操作，传右值时会退回拷贝；声明了移动操作，拷贝操作被定义为删除。
- **拷贝省略**：C++17 起，用纯右值初始化（如 `return T(...)`）保证既不拷贝也不移动；返回具名局部变量时编译器通常也会省略（NRVO），省略不了就自动按右值移动。所以不要写 `return std::move(local);`，它反而会阻止 NRVO。
- **RAII**：构造时获取资源、析构时释放，异常和提前 return 都能保证释放。`lock_guard`、`unique_ptr`，以及封装 CUDA stream、event、显存的类都是这个思路。

#### 多态与虚函数

- **实现**：含虚函数的类有一张虚函数表（vtable），每个对象多一个指向它的指针（vptr，64 位平台 8 字节）。虚调用就是取 vptr、查表、间接跳转，本身只多几条指令，主要代价是不能内联。
- **基类析构函数要声明为 virtual**：否则通过基类指针 `delete` 派生类对象是未定义行为，通常表现为只调了基类析构，派生类的资源泄漏。
- **构造和析构函数里调用虚函数不会分派到派生类**：基类构造时派生类部分还不存在，vptr 指向的是基类的表。
- **`override` 与 `final`**：`override` 让编译器检查确实覆盖了基类的虚函数，签名写错会报错；`final` 禁止再被覆盖或继承。
- **纯虚函数**（`= 0`）让类成为抽象类，不能实例化。
- **对象切片**：派生类对象按值赋给基类对象时，派生部分被切掉，多态失效；多态要通过指针或引用。
- **静态多态**：用模板在编译期分派（如 CRTP：基类模板以派生类为模板参数），可以内联，没有 vtable。高性能库倾向于这种写法。

```cpp
struct E {};                              // sizeof(E) = 1：空类也要有唯一的地址
struct V { virtual ~V() {} int x; };      // sizeof(V) = 16：vptr 8 + int 4 + 对齐填充 4
```

#### 重载、覆盖、隐藏与多继承

| | 重载（overload） | 覆盖 / 重写（override） | 隐藏（hide） |
|---|---|---|---|
| 发生在哪 | 同一个作用域 | 基类与派生类之间 | 基类与派生类之间 |
| 参数列表 | 必须不同（只有返回值不同不算重载） | 必须相同 | 相同或不同都会隐藏 |
| 是否要求 virtual | 无关 | 基类函数必须是虚函数 | 基类函数不是虚函数，或者参数不同 |
| 什么时候决定调用哪个 | 编译期 | 运行时（通过指针或引用调用时） | 编译期 |

- **隐藏最容易出错**：派生类里只要出现一个同名函数，基类里所有同名的重载就都看不见了。

```cpp
struct B { void f(int); };
struct D : B { void f(const char*); };
D d;
d.f(1);   // 编译错误：invalid conversion from 'int' to 'const char*'，B::f(int) 被隐藏了
          // 在 D 里加一行 using B::f; 就能编译，两个 f 构成重载
```

- **虚函数的默认参数是静态绑定的**：函数体按对象的动态类型选，默认参数却按指针的静态类型取。所以覆盖虚函数时不要改默认参数。

```cpp
struct B { virtual void f(int x = 1) { printf("B %d\n", x); } virtual ~B() = default; };
struct D : B { void f(int x = 2) override { printf("D %d\n", x); } };
B* p = new D;
p->f();   // 打印 D 1：调用的是 D::f，默认参数却取了 B 的 1
```

- **构造函数不能是虚函数**：
  - 虚调用要通过 vptr 查表，而 vptr 正是在构造过程中才设置好的。
  - 创建对象时必须写出确切的类型，本来就没有"按动态类型构造"的需求。
  - g++ 对 `virtual A();` 报 `constructors cannot be declared 'virtual'`。
  - 需要多态地创建或复制对象时，用工厂函数或者虚的 `clone()`。
- **虚函数能不能内联**：
  - 通过对象直接调用，或者编译器能确定动态类型时（比如类或函数标了 `final`，这种优化叫去虚化），可以内联。
  - 通过基类指针或引用做多态调用时，不能内联。
- **纯虚析构函数**：可以写 `virtual ~A() = 0;` 让类成为抽象类，但必须在类外给出定义。派生类析构时一定会调用它，不定义就会链接报错。
- **菱形继承与虚继承**：
  - B、C 都继承 A，D 同时继承 B 和 C，D 里就有两份 A，访问 `d.a` 有二义性。
  - 把 B、C 改成 `virtual public A`，D 里就只剩一份 A，由最底层的 D 直接负责构造它。
  - 代价是每个虚继承的子对象多一个指针，访问虚基类的成员要多一次间接寻址。

```cpp
struct A { int a; };
struct B : A {};          struct C : A {};          struct D : B, C {};      // sizeof(D) = 8：两份 A
struct VB : virtual A {}; struct VC : virtual A {}; struct VD : VB, VC {};   // sizeof(VB) = 16，sizeof(VD) = 24
```

VD 的 24 字节 = VB 部分的指针 8 + VC 部分的指针 8 + 一份 A 的 4 + 对齐填充 4。

- **多继承下的指针调整**：

```cpp
struct X { virtual ~X() = default; int x; };   // sizeof(X) = 16
struct Y { virtual ~Y() = default; int y; };
struct Z : X, Y {};                             // sizeof(Z) = 32：两个子对象各带一个 vptr
Z z;
X* px = &z;   // 和 &z 地址相同
Y* py = &z;   // 比 &z 大 16 字节：指向 Z 里的 Y 子对象
```

编译器在类型转换时自动加减偏移，`static_cast<Z*>(py)` 能还原回 `&z`。用 `reinterpret_cast`，或者中途转成 `void*` 再转回来，就不会做这个调整，得到的地址是错的。

#### const、static 与链接

- **const 与指针**：`const int* p` 不能通过 p 修改所指的值；`int* const p` 是 p 本身不能改指向。看 const 在 `*` 的哪一边。
- **const 成员函数**承诺不修改对象；被声明为 `mutable` 的成员（如缓存、互斥锁）例外。
- **`constexpr` 与 `const`**：`constexpr` 变量必须在编译期求值，`constexpr` 函数可以在编译期求值；`const` 只表示只读，值可以到运行时才确定。
- **static 的三种含义**：函数内的静态局部变量，第一次执行到时初始化，C++11 起保证线程安全，可以用来写单例；类的静态成员，所有对象共享一份；命名空间作用域的 static 变量或函数，只在本文件内可见（内部链接）。
- **`extern "C"`**：按 C 的规则生成符号名，不做 C++ 的名字修饰，供 C 代码、ctypes、`dlsym` 调用。
- **ODR（单一定义规则）**：非 inline 的函数和变量在整个程序中只能定义一次。头文件里定义函数要加 inline（模板除外），C++17 起变量也可以声明为 inline。
- **静态库与动态库**：静态库在链接时拷进可执行文件；动态库在运行时加载，多个进程共享一份，可以单独更新。用 `ldd` 查依赖（见 1.6 Q12）。

#### 从源码到进程：编译、链接与内存布局

- **编译的四个阶段**：
  1. **预处理**（`g++ -E`）：展开 `#include` 和宏，处理条件编译，得到一个完整的翻译单元。
  2. **编译**（`g++ -S`）：语法和语义分析、优化，生成汇编，模板也在这一步实例化。
  3. **汇编**（`g++ -c`）：生成目标文件 `.o`，其中引用的外部符号还没有地址。
  4. **链接**：合并多个 `.o` 和库，解析符号、重定位地址，生成可执行文件或 `.so`。动态库里的符号要到加载时（或第一次调用时）才由动态链接器解析。
- **头文件保护**：`#ifndef X_H` / `#define X_H` / `#endif`，或者 `#pragma once`，防止同一个翻译单元重复包含同一个头文件。它管不了多个 .cpp 各自包含后产生的重复定义，那要靠 inline（见上一节的 ODR）。
- **前向声明**：只用到某个类的指针或引用时，写 `class Foo;` 而不包含它的头文件，可以减少编译依赖、加快编译。把实现细节藏进 .cpp 的 pimpl 写法也基于这一点。
- **常见的链接错误**：
  - `undefined reference to ...`，可能的原因有：
    - 只声明没定义；
    - 忘了链接某个库或 .o；
    - 静态库顺序写反（GNU ld 从左到右解析，被依赖的库要写在后面）；
    - C 和 C++ 混合编译时没加 `extern "C"`；
    - 模板的定义写在 .cpp 里，其他文件实例化不到；
    - 纯虚析构函数没有给定义。
  - `multiple definition of ...`：头文件里定义了非 inline 的函数或全局变量，又被多个 .cpp 包含。
  - 运行时报 `undefined symbol`：通常是动态库版本或 ABI 不一致（见 10.1 的 `_GLIBCXX_USE_CXX11_ABI`）。
- **进程的内存布局**（Linux，地址从低到高）：

| 区域 | 放什么 |
|---|---|
| 代码段 `.text` | 机器指令，只读 |
| 只读数据 `.rodata` | 字符串字面量、部分 const 全局变量 |
| 数据段 `.data` | 有非零初始值的全局变量和静态变量 |
| BSS 段 `.bss` | 未初始化或初始化为 0 的全局变量和静态变量；可执行文件里只记录大小，加载时清零 |
| 堆 | `new` / `malloc` 分配的内存，向高地址增长 |
| 内存映射区 | 动态库、`mmap` 映射的文件；大块的 `malloc`（glibc 默认阈值 128 KB）也在这里分配 |
| 栈 | 局部变量、函数参数、返回地址，向低地址增长 |

```cpp
int g_data = 1;              // .data（nm 显示 D）
int g_bss;                   // .bss（nm 显示 B）
const char* g_str = "abc";   // 指针 g_str 在 .data，字符串 "abc" 在 .rodata
int counter() {
    static int cnt = 0;      // .bss（nm 显示小写 b：只在本文件内可见）
    int x = 0;               // 栈
    int* p = new int[4];     // p 在栈上，它指向的 16 字节在堆上
    delete[] p;
    return ++cnt + x;
}
```

- **字符串字面量不能修改**：
  - `char* p = "abc";` 从 C++11 起就是不合法的转换，但 g++ 只给 `-Wwrite-strings` 警告。
  - 通过 p 写入会段错误，因为字面量放在只读段。
  - `char s[] = "abc";` 是把字面量拷贝到栈上的数组里，可以修改。

#### 内存与对齐

- **栈与堆**：栈上分配和释放都很快，但大小有限（Linux 默认 8 MB），大数组放在栈上会栈溢出；堆用 new 或 malloc 分配，手动或用 RAII 管理。
- **new 与 malloc**：new 分配内存并调用构造函数，失败时抛 `std::bad_alloc`；malloc 只分配原始内存，失败返回空指针。`new[]` 必须配 `delete[]`，不能混用。
- **placement new**：在已经分配好的内存上构造对象，内存池里常用，析构函数要显式调用。
- **对齐与填充**：成员按自身大小对齐，结构体总大小是最大对齐的整数倍。

```cpp
struct S1 { char a; int b; char c; };   // sizeof = 12：a 后填 3 字节，c 后填 3 字节
struct S2 { int b; char a; char c; };   // sizeof = 8：成员从大到小排列，填充最少
```

- `alignas(16)` 指定对齐。CUDA 的 `float4` 等向量类型要求 16 字节对齐，`reinterpret_cast` 成 `float4*` 做向量化访存是 CUDA 的常见写法，但地址不对齐时运行时会报 misaligned address。
- **排查内存问题**：AddressSanitizer（`-fsanitize=address`）查越界、释放后使用和泄漏；CUDA 代码用 `compute-sanitizer`。

#### 智能指针的常见坑

三种智能指针的基本用法见 1.6 Q10，这里补充常被追问的细节。

- **不要用同一个裸指针构造两个 shared_ptr**：两个 shared_ptr 各有一个控制块，引用计数各算各的，最后会 delete 两次。
  - 成员函数里想拿到指向自己的 shared_ptr，不能写 `shared_ptr<T>(this)`。
  - 正确做法是让类继承 `std::enable_shared_from_this<T>`，再调用 `shared_from_this()`；前提是这个对象本身已经由 shared_ptr 管理。
  - 实测：前一种写法运行时报 `double free or corruption`；后一种得到的两个指针，`use_count()` 都是 2。
- **`make_shared` 的取舍**：
  - 好处：对象和控制块一次分配，少一次 malloc，局部性也更好。
  - 代价：只要还有 weak_ptr 活着，控制块就不能释放，和它分配在一起的对象内存也要等到那时才归还（析构函数仍会按时调用）。
  - 所以对象很大、weak_ptr 又活得久时，改用 `shared_ptr<T>(new T)` 分开分配。
- **大小**：`unique_ptr<T>` 是 8 字节，和裸指针一样；`shared_ptr<T>` 是 16 字节，存一个对象指针加一个控制块指针。
- **unique_ptr 不能拷贝**：`auto q = p;` 编译错误（use of deleted function），要写 `std::move(p)`。作为函数返回值没问题，返回时会自动移动。
- **自定义删除器**：用来管理不是 new 出来的资源，比如显存、文件句柄。删除器写成空的函数对象时，unique_ptr 的大小不变：

```cpp
struct CudaFree {
    void operator()(void* p) const { cudaFree(p); }
};
using DeviceBuf = std::unique_ptr<float, CudaFree>;   // sizeof(DeviceBuf) == sizeof(float*)

DeviceBuf alloc_device(size_t n) {
    float* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) return nullptr;
    return DeviceBuf(p);   // 离开作用域自动 cudaFree，中途 return 或抛异常也不会泄漏
}
```

改用函数指针做删除器（`std::unique_ptr<float, decltype(&cudaFree)>`）也能工作，但要多存一个函数指针，unique_ptr 变成 16 字节。

#### 异常

- **抛出异常时发生什么**：沿调用栈向上找匹配的 catch，途中逐层析构已经构造好的局部对象，这叫栈展开。RAII 能保证异常安全，靠的就是栈展开时会调用析构函数。
- **构造函数抛异常**：对象没有构造完，它自己的析构函数不会被调用，但已经构造好的成员和基类会被析构。

```cpp
struct M { ~M() { puts("~M"); } };
struct C { M m; C() { throw 1; } ~C() { puts("~C"); } };
try { C c; } catch (int) { puts("caught"); }   // 打印 ~M、caught，不打印 ~C
```

所以，如果构造函数里依次 new 了两个裸指针，第二个抛异常时第一个就泄漏了；成员改用 unique_ptr 就没有这个问题。

- **析构函数不要抛异常**：
  - C++11 起析构函数默认是 `noexcept`，从里面抛出异常会直接调用 `std::terminate`。g++ 编译时会警告 `throw will always call terminate`。
  - 即使把析构函数声明成 `noexcept(false)`，在栈展开过程中再抛出第二个异常，也会 terminate。
- **异常安全的三个级别**：
  - **基本保证**：出错后不泄漏资源，对象仍处于有效状态（但内容可能已经变了）。
  - **强保证**：要么完全成功，要么状态和调用前一样，像事务一样。常见做法是先在副本上修改，成功后再 swap（手写题三的赋值运算符就是这样）。
  - **不抛保证**：`noexcept`。析构函数、swap、移动操作都应该做到这一级。
- **`noexcept` 的作用**：告诉编译器和标准库这个函数不会抛异常。比如 vector 扩容时，只有元素的移动构造是 noexcept 的才用移动，否则为了维持强保证改用拷贝：

```cpp
struct S { S() = default; S(const S&) { puts("copy"); } S(S&&) { puts("move"); } };
std::vector<S> v(1);
v.emplace_back();   // 扩容时旧元素被拷贝，打印 copy；把移动构造声明为 noexcept 后打印 move
```

标了 noexcept 的函数如果还是抛出了异常，会直接 terminate，外层的 catch 接不住。

- **开销**：
  - 主流实现采用基于表的"零开销"模型：不抛异常时几乎没有运行时开销。
  - 一旦抛出，要查表、展开栈。实测（x86-64，g++ 9 / 11，`-O2`）一次 throw 加 catch 约 0.56 µs，普通返回约 0.65 ns，差三个数量级。所以异常不能当作常规的控制流。
  - CUDA 的 device 代码不支持异常。不少高性能代码库（如 Google 的 C++ 风格指南）也禁用异常，改用错误码或 `std::expected`（C++23）。

#### STL

- **vector**：连续存储，容量不够时按比例扩容（libstdc++ 是 2 倍，MSVC 是 1.5 倍），把旧元素移动或拷贝到新空间，所以 `push_back` 均摊 O(1)。已知大小时先 `reserve`。元素类型的移动构造声明为 `noexcept`，扩容时才会用移动而不是拷贝。
- **迭代器失效**：vector 扩容后所有迭代器、指针、引用都失效；在中间插入或删除后，该位置之后的失效。边遍历边删除要写 `it = v.erase(it)`。`unordered_map` 重新哈希后迭代器失效，但指向元素的指针和引用仍然有效；`map`、`list` 删除元素只影响被删的那一个。
- **`emplace_back` 与 `push_back`**：`emplace_back` 用参数直接在容器里构造；`push_back` 接收一个已构造好的对象再拷贝或移动进去。传入的本来就是现成对象时，两者没有区别。
- **map 与 unordered_map**：`map` 是红黑树，有序，操作 O(log n)；`unordered_map` 是哈希表，无序，平均 O(1)、最坏 O(n)。需要有序遍历或范围查询时用 `map`。
- **`std::sort`**：libstdc++ 用 introsort（快速排序，递归过深时换堆排序，小区间用插入排序），最坏 O(n log n)，不稳定；需要稳定排序用 `std::stable_sort`。
- **`string_view` 与 `span`**：只引用、不拥有数据，要保证被引用的对象活得比它长。

#### 容器的底层结构与常见坑

| 容器 | 底层结构 | 随机访问 | 插入与删除 | 说明 |
|---|---|---|---|---|
| `vector` | 动态数组 | O(1) | 尾部均摊 O(1)，中间 O(n) | 默认首选，连续存储，对缓存友好 |
| `deque` | 分段连续：一个中控数组指向多个固定大小的块 | O(1)，比 vector 多一次间接寻址 | 两端 O(1)，中间 O(n) | 两端插入不移动已有元素，所以元素的指针和引用不失效（迭代器会失效） |
| `list` | 双向链表 | 不支持 | 已知位置 O(1) | `splice` 用 O(1) 时间把节点移到另一个 list；每个节点多两个指针，对缓存不友好 |
| `map` / `set` | 红黑树 | 不支持 | O(log n) | 有序，支持 `lower_bound` 等范围查询 |
| `unordered_map` / `unordered_set` | 哈希表：桶数组，每个桶挂一条链表 | 不支持 | 平均 O(1)，最坏 O(n) | 元素数超过"桶数 × max_load_factor（默认 1.0）"时 rehash |
| `priority_queue` | 建在 vector 上的二叉堆 | 只能看堆顶 | O(log n) | 默认大顶堆 |
| `stack` / `queue` | 容器适配器，默认基于 deque | 不支持 | O(1) | 不提供迭代器 |

- **`map[key]` 会插入元素**：键不存在时，`[]` 先插入一个值初始化的元素，再返回它的引用。
  - 实测：在空 map 上读一次 `m["k"]`，`size()` 就变成 1。
  - 只查不插，用 `find`、`count`，或 C++20 的 `contains`。
  - const map 根本不能用 `[]`（编译错误），要用 `at`（键不存在时抛 `std::out_of_range`）或 `find`。
- **自定义类型做键**：
  - `map` 需要 `operator<`（或者传入比较器），而且必须满足严格弱序。
  - `unordered_map` 需要哈希函数和 `operator==`，两者必须一致：相等的对象，哈希值必须相同。
- **vector 的 size 与 capacity**：
  - `clear()` 只析构元素，不释放容量。实测 1000 个元素的 vector，clear 后 capacity 仍是 1000。
  - `shrink_to_fit()` 只是请求释放多余的容量，标准不强制执行；libstdc++ 会照做，实测降到 0。
  - C++11 之前的写法是 `std::vector<T>().swap(v)`。
- **erase-remove**：
  - `std::remove` 不删除元素，只把要保留的元素挪到前面，并返回新的结尾位置；要配合 `erase` 才真正删掉：`v.erase(std::remove(v.begin(), v.end(), x), v.end());`。
  - C++20 可以直接写 `std::erase(v, x)`。
- **`vector<bool>`**：它是按位存储的特化，`v[0]` 返回的是一个代理对象，不是 `bool&`。
  - 所以 `bool* p = &v[0];` 编译不过，`auto x = v[0];` 得到的也不是 bool。
  - 多个线程同时写相邻的元素会互相干扰，因为它们可能在同一个字节里。
  - 需要真正的 bool 数组，用 `vector<char>` 或 `std::deque<bool>`。
- **`std::string` 的短字符串优化（SSO）**：短字符串直接存在对象内部，不分配堆内存。
  - libstdc++ 的 `sizeof(std::string)` 是 32，内部缓冲区能放 15 个字符（空字符串的 `capacity()` 是 15）。
  - 所以移动一个短 string 其实是在拷贝字符，并不比拷贝快。
- **priority_queue 的比较器方向**：
  - 默认比较器是 `std::less`，堆顶是最大值（大顶堆）。
  - 小顶堆要写成 `std::priority_queue<int, std::vector<int>, std::greater<int>>`。
  - 方向和直觉相反，手写 top-k 时容易写反：取最大的 k 个，要用小顶堆。

#### 模板

- 模板在使用处实例化，编译器要看到完整定义，所以一般写在头文件里；或者在 .cpp 里对需要的类型显式实例化。
- **特化**：类模板可以全特化和偏特化；函数模板只能全特化，想要偏特化的效果就用重载。
- **SFINAE**（替换失败不是错误）配合 `std::enable_if`，按类型条件启用某个重载；C++17 的 `if constexpr`、C++20 的 concepts 写起来清楚得多。
- **非类型模板参数**：`template <int BM, int BN>` 把 tile 大小变成编译期常量，CUDA kernel 常用它让循环完全展开、局部数组留在寄存器里（6.10、9.6）。

#### 类型推导、引用折叠与完美转发

```cpp
const int ci = 0;
const int& cr = ci;
int x = 0;
auto a = cr;           // int：按值推导时，引用和顶层 const 都被去掉
auto& b = cr;          // const int&
auto&& c = ci;         // const int&：auto&& 是万能引用，绑定左值时推导成左值引用
auto&& d = 1;          // int&&
decltype(ci) e = 0;    // const int：decltype 作用于变量名，得到它声明时的类型
decltype(x) f = 0;     // int
decltype((x)) g = x;   // int&：加了括号就成了表达式，左值表达式得到左值引用
```

（以上每一行的类型都用 `static_assert(std::is_same_v<...>)` 核对过。）

- **auto 的推导规则**和模板参数推导一样。
  - 常见的坑：`for (auto s : vec_of_strings)` 每轮都拷贝一个 string，应该写 `const auto&`。
  - `auto x = v[0];` 对 `vector<bool>` 得到的是代理对象，不是 bool。
- **`decltype(auto)`**（C++14）：按 decltype 的规则推导返回类型，用于原样转发返回值，引用不会丢。
- **引用折叠**：在模板推导或类型别名中出现"引用的引用"时，只要有一个是左值引用，结果就是左值引用；两个都是右值引用，结果才是右值引用。即 `& &`、`& &&`、`&& &` 折叠为 `&`，`&& &&` 折叠为 `&&`。
- **万能引用（转发引用）**：`template <class T> void f(T&& x)` 中：
  - 传左值时，T 推导为 `U&`，`T&&` 折叠成 `U&`；
  - 传右值时，T 推导为 `U`，`T&&` 就是 `U&&`。
  - 只有 T 是当场被推导的模板参数时才是万能引用；`std::vector<T>&&`、类模板成员函数里的 `T&&` 都只是普通的右值引用。
- **std::move 与 std::forward 的实现**（简化版，用途见 1.6 Q9）：

```cpp
namespace my {
template <class T>
constexpr std::remove_reference_t<T>&& move(T&& t) noexcept {
    return static_cast<std::remove_reference_t<T>&&>(t);   // 不管传进来什么，都转成右值引用
}
template <class T>
constexpr T&& forward(std::remove_reference_t<T>& t) noexcept {
    return static_cast<T&&>(t);   // T 为 U& 时折叠成 U&（保持左值），T 为 U 时得到 U&&
}
}  // namespace my

void sink(const std::string&);   // ①
void sink(std::string&&);        // ②
template <class T> void relay(T&& x) { sink(my::forward<T>(x)); }

std::string s = "x";
relay(s);                  // 调用 ①
relay(std::string("y"));   // 调用 ②；如果 relay 里直接写 sink(x)，两次都调用 ①，因为有名字的 x 本身是左值
```

- **被移动之后的对象**：处于"有效但未指定"的状态，只应该析构或重新赋值，不要再读它的值。标准只对少数类型规定了移动后的状态，比如 `unique_ptr`、`shared_ptr` 移动后一定为空。
- **对 const 对象调用 std::move 没有效果**：
  - `std::move(cs)` 得到的是 `const string&&`，绑定不到移动构造函数的 `string&&` 参数，只能匹配拷贝构造的 `const string&`，于是悄悄退化成拷贝。
  - 实测：move 之后 cs 的内容还在。

#### 并发

- **`std::thread`**：析构前必须 `join` 或 `detach`，否则程序直接 terminate；C++20 的 `std::jthread` 析构时自动 join。
- **互斥锁**：`std::mutex` 配 `lock_guard`（作用域内一直持有）或 `unique_lock`（可以中途解锁，条件变量需要它）。同时锁多个互斥量用 `std::scoped_lock`，它内部按避免死锁的方式加锁。
- **条件变量**：`wait` 一定要带谓词，如 `cv.wait(lk, [&] { return !q.empty(); })`。存在虚假唤醒，而且被唤醒时条件也可能已经被别的线程改掉。
- **原子操作与内存序**：`std::atomic` 保证单个变量的读改写是原子的。`relaxed` 只保证原子性，不保证与其他内存操作的顺序，适合计数器；`release` 写与 `acquire` 读配对使用，读到该值的线程一定能看到写之前的所有写入，用于发布数据和实现锁；默认的 `seq_cst` 最强也最慢。CUDA 的 `__threadfence` 与 acquire / release 是同一套思想（8.4）。
- **`volatile` 不能用来做线程同步**：它既不保证原子性，也不保证线程间的顺序。
- **伪共享**：两个线程频繁写的变量落在同一条 64 字节的 cache line 上，会互相让对方的缓存失效，用 `alignas(64)` 把它们隔开。
- **死锁**的四个必要条件：互斥、持有并等待、不可抢占、循环等待。工程上通常靠统一加锁顺序打破循环等待。

#### 未定义行为与类型转换

- **常见的未定义行为**：有符号整数溢出、数组越界、解引用空指针或悬空指针、读未初始化的变量、数据竞争、违反严格别名规则（把 `float*` 用 `reinterpret_cast` 转成 `int*` 再读写；要按位转换就用 `memcpy` 或 C++20 的 `std::bit_cast`）。
- **后果不只是"结果不对"**：编译器可以假设未定义行为不会发生并据此优化，比如认为 `i + 1 > i` 对有符号 int 恒为真，直接删掉判断。
- **四种转换**：`static_cast` 是编译期检查的常规转换；`dynamic_cast` 在运行时检查向下转换，需要 RTTI，指针转换失败返回空指针；`const_cast` 去掉 const，但修改一个本身就是 const 的对象仍是未定义行为；`reinterpret_cast` 按位重新解释，最危险。

#### 整数、浮点、求值顺序与位运算

- **整数除法和取模**：
  - C++11 起整数除法向零截断：`-7 / 2 == -3`，`-7 % 2 == -1`，余数的符号跟被除数一致。
  - Python 是向下取整：`-7 // 2 == -4`，`-7 % 2 == 1`。
  - 所以在 C++ 里算环形下标，要写 `((i % n) + n) % n`。
- **有符号数和无符号数混用**：比较时有符号数会先转成无符号数。
  - `-1 < 1u` 的结果是 false（g++ 的 `-Wall` 给 `-Wsign-compare` 警告）。
  - `for (size_t i = n - 1; i >= 0; --i)` 是死循环，因为无符号数永远 ≥ 0（`-Wextra` 给 `-Wtype-limits` 警告）。
  - `n == 0` 时 `n - 1` 会变成一个极大的数，`v.size() - 1` 在 v 为空时也一样。
- **溢出**：有符号整数溢出是未定义行为（见上一节）；无符号整数溢出按 2ⁿ 取模，是有定义的。
- **求值顺序**：函数参数之间的求值顺序是未指定的。

```cpp
int next() { static int c = 0; return ++c; }
printf("%d %d\n", next(), next());   // 实测：x86-64 上 g++ 9 / 11 打印 2 1，aarch64 上 g++ 13 打印 1 2
```

所以不要在同一个表达式里依赖副作用的先后。`i++ + i++` 对同一个变量做了两次无序的修改，是未定义行为。C++17 规定了一部分顺序（`<<` 和 `>>` 先算左边，赋值先算右边，`a[b]` 先算 a，函数调用先确定调用的是哪个函数），但函数参数之间仍然不确定。

- **sizeof 在编译期求值**：操作数不会被执行，`sizeof(i++)` 之后 i 不变（实测）。
- **浮点比较**：
  - `0.1 + 0.2 == 0.3` 为 false，浮点数要按误差比较：`fabs(a - b) <= atol + rtol * fabs(b)`，`torch.allclose` 用的就是这个公式。
  - NaN 和任何值（包括它自己）都不相等，所以 `x != x` 可以判断 NaN。
  - 开了 `-ffast-math` 后，编译器假设不存在 NaN。实测 g++ 11 下，`x != x` 和 `std::isnan(x)` 对真正的 NaN 都返回 false。
- **大小端**：

```cpp
uint32_t x = 0x01020304;
unsigned char b;
std::memcpy(&b, &x, 1);                // 取最低地址上的那个字节
puts(b == 0x04 ? "little" : "big");    // x86-64 和 aarch64（Jetson Thor）上实测都是 little
```

网络字节序是大端，收发数据时用 `htonl` / `ntohl` 转换；C++20 可以直接查 `std::endian::native`。用 union 写一个成员、再读另一个成员来判断，在 C 里合法，在 C++ 里严格说是未定义行为，只是主流编译器都支持。

- **常用位运算**（例子中 x = 12，即 0b1100）：

| 写法 | 作用 | 例子 |
|---|---|---|
| `x & (x - 1)` | 清掉最低位的 1 | 8 |
| `x & -x` | 只保留最低位的 1（树状数组的 lowbit） | 4 |
| `x && !(x & (x - 1))` | 是不是 2 的幂 | 12 不是，16 是 |
| `__builtin_popcount(x)`，C++20 的 `std::popcount` | 二进制里 1 的个数 | 2 |
| `(n + a - 1) & ~(a - 1)` | 把 n 向上对齐到 a 的倍数（a 是 2 的幂） | n = 1000、a = 256 时得 1024 |
| `(n + a - 1) / a` | 向上取整的除法，CUDA 里算 grid 大小的常用写法 | |

#### lambda 与 std::function

- **捕获**：`[=]` 按值、`[&]` 按引用、`[x, &y]` 逐个指定。按引用捕获局部变量后把 lambda 存起来异步执行，局部变量销毁后就是悬空引用。成员函数里的 `[=]` 捕获的是 `this` 指针，而不是成员的拷贝（C++20 起不建议这样隐式捕获 `this`）。
- 按值捕获的变量默认不能修改，要修改得把 lambda 声明为 `mutable`。
- 每个 lambda 都是一个独立的匿名类型，调用可以内联；`std::function` 做类型擦除，调用是间接的，较大的可调用对象还会在堆上分配。热路径上用模板参数接收可调用对象。

#### C++11 到 C++23 的主要新特性

| 标准 | 语言特性 | 标准库 |
|---|---|---|
| C++11 | auto、decltype、nullptr、右值引用与移动语义、lambda、范围 for、列表初始化、constexpr、`= default` / `= delete`、override / final、可变参数模板、enum class、static_assert、委托构造、`using` 别名模板、noexcept、thread_local | unique_ptr / shared_ptr / weak_ptr，thread / mutex / condition_variable / atomic，unordered 容器，array、tuple、function、chrono、random |
| C++14 | 泛型 lambda（参数写 auto）、lambda 初始化捕获（`[p = std::move(p)]`）、函数返回类型推导、constexpr 函数可以有循环和局部变量、数字分隔符 `1'000'000` | make_unique、exchange |
| C++17 | 结构化绑定（`auto [k, v] = *it;`）、if constexpr、折叠表达式、带初始化语句的 if / switch、inline 变量、类模板参数推导（`std::vector v{1, 2};`）、保证的拷贝省略、嵌套命名空间 `namespace a::b`、`[[nodiscard]]` | optional、variant、any、string_view、filesystem、并行算法、shared_mutex、std::size |
| C++20 | concepts、协程、模块、三路比较 `<=>`、consteval / constinit、指定初始化（`{.x = 1}`） | ranges、span、jthread、format、`atomic<shared_ptr>`、bit_cast、`<bit>`（popcount 等）、map 的 contains、std::erase |
| C++23 | 显式 this 参数（deducing this）、`if consteval`、多维下标 `a[i, j]` | expected、print、mdspan、flat_map、`import std;` |

- **被问"用过哪些新特性"**：挑实际用过的讲清楚用途，比背列表有用。比如：
  - 用结构化绑定遍历 map；
  - 用 optional 表示可能查不到的结果；
  - 用 if constexpr 在模板里按类型分支；
  - 用 string_view 解析文本时避免拷贝子串。
- **enum class 与 enum 的区别**：
  - enum class 的枚举值有作用域，要写成 `Color::Red`；
  - 不会隐式转换成 int；
  - 可以指定底层类型，如 `enum class Dtype : uint8_t`；
  - 可以直接前向声明（普通 enum 要指定了底层类型才能前向声明）。

#### 手写题一：简化版 shared_ptr

```cpp
#include <atomic>
#include <utility>

template <class T>
class SharedPtr {
public:
    SharedPtr() = default;
    explicit SharedPtr(T* p) : ptr_(p), cnt_(p ? new std::atomic<long>(1) : nullptr) {}
    SharedPtr(const SharedPtr& o) : ptr_(o.ptr_), cnt_(o.cnt_) {
        if (cnt_) cnt_->fetch_add(1, std::memory_order_relaxed);   // 增加计数不需要同步其他数据
    }
    SharedPtr(SharedPtr&& o) noexcept
        : ptr_(std::exchange(o.ptr_, nullptr)), cnt_(std::exchange(o.cnt_, nullptr)) {}
    // 按值传参 + 交换：一个函数同时实现拷贝赋值和移动赋值，自赋值也安全
    SharedPtr& operator=(SharedPtr o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(cnt_, o.cnt_);
        return *this;                                               // 旧资源随 o 析构而释放
    }
    ~SharedPtr() {
        // acq_rel：最后一个持有者 delete 之前，要能看到其他线程对对象的所有写入
        if (cnt_ && cnt_->fetch_sub(1, std::memory_order_acq_rel) == 1) {
            delete ptr_;
            delete cnt_;
        }
    }
    T* get() const { return ptr_; }
    T& operator*() const { return *ptr_; }
    T* operator->() const { return ptr_; }
    long use_count() const { return cnt_ ? cnt_->load(std::memory_order_relaxed) : 0; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    std::atomic<long>* cnt_ = nullptr;
};
```

**追问**：

- **和 `std::shared_ptr` 的差别**：标准库的控制块里还有弱引用计数（支持 `weak_ptr`）、自定义删除器和分配器；`make_shared` 把对象和控制块放在一次分配里。
- **线程安全到什么程度**：只有引用计数是原子的。多个线程读写同一个 `shared_ptr` 变量本身（让它指向别的对象）仍然要加锁，或者用 `std::atomic<std::shared_ptr<T>>`（C++20）。
- **构造函数的异常安全**：`new std::atomic<long>` 抛异常时 p 会泄漏，标准库的实现会在这种情况下先释放 p 再把异常抛出去。

#### 手写题二：线程安全的有界阻塞队列

```cpp
#include <condition_variable>
#include <mutex>
#include <optional>
#include <queue>

template <class T>
class BlockingQueue {
public:
    explicit BlockingQueue(size_t cap) : cap_(cap) {}

    // 队列满时阻塞；队列已关闭则返回 false
    bool push(T v) {
        std::unique_lock<std::mutex> lk(mu_);
        not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });
        if (closed_) return false;
        q_.push(std::move(v));
        lk.unlock();                      // 先解锁再通知，被唤醒的线程不必再等这把锁
        not_empty_.notify_one();
        return true;
    }

    // 队列空时阻塞；关闭且已取空时返回 nullopt
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lk(mu_);
        not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return std::nullopt;
        T v = std::move(q_.front());
        q_.pop();
        lk.unlock();
        not_full_.notify_one();
        return v;
    }

    // 关闭队列并唤醒所有等待者，让生产者和消费者都能退出
    void close() {
        { std::lock_guard<std::mutex> lk(mu_); closed_ = true; }
        not_full_.notify_all();
        not_empty_.notify_all();
    }

private:
    std::mutex mu_;
    std::condition_variable not_full_, not_empty_;
    std::queue<T> q_;
    size_t cap_;
    bool closed_ = false;
};
```

**追问**：

- **为什么用两个条件变量**：生产者只需要唤醒消费者，消费者只需要唤醒生产者，分开以后不会唤醒一个等不到条件的线程。
- **关闭的语义**：关闭后 `push` 立即失败，`pop` 仍然能把剩余元素取完，取空后才返回 nullopt，这样消费者不会丢数据。
- **无锁队列**：单生产者单消费者可以用环形缓冲区加两个原子下标（写下标用 release 发布、读下标用 acquire 读取）实现；多生产者多消费者的无锁队列复杂得多，一般直接用现成的库。
- **用在哪**：推理服务里 API 层把请求交给调度器、tokenizer 线程与引擎之间传数据，都是这种生产者-消费者结构。

#### 手写题三：管理资源的 String 类（五法则）

```cpp
#include <cstddef>
#include <cstring>
#include <utility>

class String {
public:
    String(const char* s = "") : size_(std::strlen(s)), data_(new char[size_ + 1]) {
        std::memcpy(data_, s, size_ + 1);
    }
    String(const String& o) : size_(o.size_), data_(new char[size_ + 1]) {   // 深拷贝
        std::memcpy(data_, o.data_, size_ + 1);
    }
    String(String&& o) noexcept
        : size_(std::exchange(o.size_, 0)), data_(std::exchange(o.data_, nullptr)) {}
    // 拷贝并交换：参数按值传入，拷贝还是移动在构造 o 时就决定了
    String& operator=(String o) noexcept {
        swap(o);
        return *this;                               // 旧数据随 o 析构而释放
    }
    ~String() { delete[] data_; }

    void swap(String& o) noexcept {
        std::swap(size_, o.size_);
        std::swap(data_, o.data_);
    }
    size_t size() const { return size_; }
    const char* c_str() const { return data_ ? data_ : ""; }   // 被移动过的对象 data_ 为空

private:
    size_t size_;   // 成员按声明顺序初始化：data_ 的初始化用到 size_，所以 size_ 必须先声明
    char* data_;
};
```

**追问**：

- **赋值运算符为什么按值传参**：
  - 一个函数同时实现拷贝赋值和移动赋值：实参是左值时拷贝构造出 o，是右值时移动构造出 o。
  - 自赋值不需要特判。
  - 新数据先在 o 里准备好再交换，new 失败时 `*this` 不受影响，达到了强异常安全。
  - 代价是不能复用已有的缓冲区：即使原来的空间足够大，拷贝赋值也要重新分配一次。`std::string`、`std::vector` 为了性能会复用缓冲区，所以没有采用这种写法。
- **移动构造为什么要标 noexcept**：否则 `vector<String>` 扩容时会退回拷贝（见"异常"一节）。可以用 `static_assert(std::is_nothrow_move_constructible_v<String>)` 检查。
- **不写拷贝构造会怎样**：编译器生成的版本只复制指针，两个对象析构时 delete[] 同一块内存（见"类的基础"中的深拷贝与浅拷贝）。
- **成员的声明顺序**：data_ 的初始化用到了 size_，所以 size_ 必须先声明，否则 new 的长度是垃圾值（见"对象的生命周期"）。
- **被移动过的对象**：data_ 为空，`c_str()` 返回空串而不是空指针，析构时 `delete[] nullptr` 是安全的；重新赋值之后可以正常使用。

#### 手写题四：线程安全的单例

```cpp
class Config {
public:
    static Config& instance() {
        static Config inst;   // C++11 起局部静态变量的初始化是线程安全的，只执行一次
        return inst;
    }
    Config(const Config&) = delete;
    Config& operator=(const Config&) = delete;

private:
    Config() = default;
};
```

**追问**：

- **为什么是线程安全的**：C++11 规定，多个线程同时第一次执行到局部静态变量的定义时，只有一个线程做初始化，其他线程等它完成。
  - g++ 用 `__cxa_guard_acquire` 实现，初始化完成之后的调用只多一次检查。
  - 这种写法叫 Meyers 单例。
- **饿汉与懒汉**：
  - 饿汉：把实例定义成全局或类的静态对象，程序启动时就构造，没有线程问题。但不同 .cpp 中全局对象的初始化顺序不确定（static initialization order fiasco）：一个全局对象的构造函数用到另一个文件里的单例时，可能用到还没构造的对象。
  - 懒汉：局部静态变量第一次使用时才构造，避开了这个问题。
- **双重检查锁**：C++11 之前常见"先判空、加锁、再判空"的写法，在没有内存模型的年代是错的：另一个线程可能看到指针已经非空，但对象还没有构造完。
  - 现在要这样写，指针要用 `std::atomic`，读用 acquire、写用 release；或者直接用 `std::call_once`。
  - 有了线程安全的局部静态变量，一般用不着这样写。
- **析构顺序**：局部静态对象在 main 返回后，按构造的逆序析构。如果另一个静态对象的析构函数还会用到这个单例，就可能访问已经析构的对象；这时可以故意 new 一个永不释放的实例。

#### 手写题五：memmove（处理重叠区间）

```cpp
void* my_memmove(void* dst, const void* src, size_t n) {
    auto* d = static_cast<unsigned char*>(dst);
    auto* s = static_cast<const unsigned char*>(src);
    if (d < s) {
        for (size_t i = 0; i < n; ++i) d[i] = s[i];           // 目标在前：从前往后拷，不会覆盖还没读的源
    } else if (d > s) {
        for (size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];   // 目标在后：从后往前拷
    }
    return dst;
}
```

**追问**：

- **memcpy 与 memmove 的区别**：
  - memcpy 假设源和目标不重叠，重叠时行为未定义，实现可以按任意顺序、任意宽度拷贝。
  - memmove 保证区间重叠时结果也正确。
  - 上面的写法：目标在源前面时从前往后拷，目标在源后面时从后往前拷，这样不会在读取之前就覆盖掉还没拷贝的源数据。
- **库里的实现怎么优化**：先逐字节拷到对齐边界，中间按 8 字节或 SIMD 寄存器的宽度整块拷贝，最后处理尾部；很大的拷贝还会用非临时存储指令绕过缓存。CUDA 里用 float4 做向量化拷贝也是同样的思路（8.3）。
- **指针比较的细节**：严格来说，比较两个不属于同一个数组的指针，结果在标准里是未指定的。库实现可以依赖平台行为；自己写时，可以先转成 `uintptr_t` 再比较。

## 第 11 章 推理引擎对比：vLLM、SGLang、TensorRT-LLM、llama.cpp

> 面试常问"用过哪些推理框架、有什么区别、怎么选"。本章是这类问题的主讲位置；前文已展开的机制只给结论：PagedAttention 与组 batch 见 3.1 Q7、6.3，vLLM 调度器见 4.3，SGLang 的 radix cache 与多级缓存见 3.3，PD 分离见 3.2，路由打分见 3.5 二，熟悉程度怎么答见 3.6 Q5。文中 vLLM 和 SGLang 的默认值，对照 5090 服务器上安装的 vLLM 0.15.1 与 SGLang 0.5.23 源码核对过。这几个项目迭代很快，面试前以官方文档为准。

### 11.1 一张表看懂

| | vLLM | SGLang | TensorRT-LLM | llama.cpp |
|---|---|---|---|---|
| 出身 | UC Berkeley，现为社区项目 | LMSYS / UC Berkeley，现为社区项目 | NVIDIA | 社区（ggml） |
| 主要语言 | Python，kernel 用 CUDA / Triton | Python，kernel 用 CUDA / Triton | 早期是 TensorRT engine 加 C++ runtime，现在默认 PyTorch 后端 | C / C++，无 Python 依赖 |
| 定位 | 通用的高吞吐推理服务 | 高吞吐推理服务，擅长前缀复用和大规模 MoE 部署 | NVIDIA GPU 上追求极致性能 | 本地、单用户、边缘设备、CPU 与 Apple Silicon |
| KV Cache 管理 | 分页（默认 16 token 一块），按块哈希做前缀缓存 | 分页加 radix tree，可以按 token 粒度匹配前缀 | 分页，支持块复用 | 一块统一的 KV 缓冲区，每个位置标记属于哪条序列 |
| 硬件 | NVIDIA、AMD、TPU、CPU 等，加上各家插件 | NVIDIA、AMD、昇腾等 | 只支持 NVIDIA | CPU、CUDA、Metal、Vulkan、ROCm 等几乎所有平台 |
| 典型场景 | 线上服务，模型和硬件覆盖最广 | 多轮对话、Agent、共享长系统提示词；DeepSeek 类 MoE 的大规模部署 | NVIDIA 卡上要最低延迟、最高吞吐，愿意投入工程 | 笔记本、个人电脑、低比特量化、显存不够时部分放 CPU |

其他常被提到的：LMDeploy（上海 AI Lab，C++ 的 TurboMind 引擎，4 bit 权重量化做得早）、MLC-LLM（基于 TVM 编译，面向手机和浏览器）、Ollama 与 LM Studio（桌面端封装，底层是 llama.cpp 的 ggml）。

### 11.2 vLLM

**架构**（V1 引擎，2025 年起成为默认）：

- **进程划分**：API server 进程负责 HTTP、tokenize 和 detokenize；EngineCore 是独立进程，里面跑调度器和 KV Cache 管理器的主循环；每张 GPU 一个 worker 进程执行模型。进程之间用 ZMQ 和共享内存传消息，这样 Python 侧的输入输出处理不会挡住 GPU。
- **统一调度**：不再区分 prefill 和 decode 两个阶段。每个请求记录已经算了多少 token，每一步在 token 预算（`max_num_batched_tokens`）内给每个请求分配本轮要算的 token 数。chunked prefill 默认开启，长 prompt 被切块，与 decode 混在一个 batch 里。显存不够时抢占请求，被抢占的请求释放 KV，之后重算。
- **前缀缓存**（默认开启）：只缓存填满的块。每个块的哈希由"父块哈希 + 本块的 token id + 额外信息（如 LoRA、多模态输入）"算出（默认 sha256），所以哈希相同就意味着从开头到这一块的内容完全相同。引用计数为 0 的块不立即清空，而是进入按 LRU 排序的空闲队列，被复用前仍可命中。
- **CPU 开销**：持久化的 batch 状态，每一步只把变化的部分发给 worker；异步调度（默认开启）让 CPU 准备第 n+1 步的同时 GPU 在算第 n 步。
- **CUDA Graph**：配合 `torch.compile`，默认模式是纯 decode 的 batch 整图录制，prefill 和混合 batch 用分段图（attention 不进图，其余部分进图）。按 batch 大小分档录制（8.5）。
- **其他**：TP / PP / DP / EP 并行；投机解码（n-gram、EAGLE / EAGLE-3、MTP 等）；结构化输出（xgrammar、guidance、outlines 等后端）；KV connector 接口，接 NIXL、LMCache、Mooncake 等做 PD 分离和 KV 卸载；platform plugin 机制让新硬件以插件形式接入（如 vllm-ascend）。

**优点**：模型覆盖最广，新模型通常首日支持；硬件和量化格式支持多；社区和生态最大。
**缺点**：代码量大、抽象层多，改核心逻辑的门槛较高；前缀缓存按整块匹配，没填满的最后一块要重算。

### 11.3 SGLang

**架构**：

- **进程划分**：TokenizerManager（HTTP 与 tokenize）→ Scheduler（每个 TP rank 一个进程，调度和模型执行在同一进程）→ DetokenizerManager，进程之间用 ZMQ 通信。
- **RadixAttention**：所有请求的 KV 组织成一棵 radix tree，边上是 token 序列。新请求沿树做最长前缀匹配，命中部分直接复用 KV，没命中的部分算完后挂到树上（细节见 3.3）。page 大小可配，取 1 时按 token 粒度匹配。驱逐策略默认 LRU，还可选 LFU 等。
- **调度策略**：默认先来先服务（fcfs）；可选按最长前缀匹配排序（`lpm`），让共享前缀的请求排在一起，提高缓存命中率。
- **Overlap 调度**（默认开启）：CPU 调度下一个 batch 与 GPU 执行当前 batch 重叠，把调度开销藏起来。
- **大规模部署**：DP attention（MLA 模型的 attention 按数据并行切，避免 TP 下 KV 头被重复存储）、配合 DeepEP 的大规模 EP、PD 分离（KV 传输默认用 Mooncake，也支持 NIXL）、分层 KV 缓存（HiCache，见 3.3）、按缓存命中率路由的 router。
- **其他**：结构化输出默认用 xgrammar；投机解码（EAGLE 系列、MTP）；kernel 主要来自 FlashInfer、FlashAttention 和自己的 sgl-kernel。早期论文里的前端 DSL（`gen`、`select`、`fork`）现在用得不多，主要用法是 OpenAI 兼容的服务接口。

**优点**：前缀复用场景（多轮对话、Agent、few-shot、共享长系统提示词）收益明显；调度开销小；DeepSeek 类 MoE 的大规模部署方案成熟。
**缺点**：模型和硬件覆盖面比 vLLM 窄一些；版本迭代快，参数和默认值变化频繁。

### 11.4 TensorRT-LLM

- **两代流程**：早期先用 TensorRT-LLM 的 Python API 定义模型，构建出针对特定 GPU、最大 batch 和最大长度的 TensorRT engine，再由 C++ runtime 执行；换卡或改最大尺寸都要重新构建。现在默认走 PyTorch 后端：模型用 PyTorch 定义，kernel 仍是 TensorRT-LLM 自己的，用法接近 vLLM（`LLM` API 和 `trtllm-serve`）。
- **性能来源**：NVIDIA 针对自家每代架构调优的 kernel（decode 阶段的 MQA / GQA 专用 kernel、融合的 MoE kernel、FP8 和 Blackwell 的 NVFP4 GEMM）、in-flight batching（即 continuous batching）、分页 KV Cache、多种投机解码（Medusa、EAGLE、MTP 等）。
- **生态**：作为 Triton Inference Server 的后端，与 NVIDIA Dynamo（分布式推理与 PD 分离框架）配合使用。

**优点**：在 NVIDIA 新卡上，尤其是低精度和低延迟场景，通常能拿到最好的性能，新硬件特性最先支持。
**缺点**：只支持 NVIDIA；新模型支持比 vLLM 和 SGLang 慢；engine 流程调试成本高。

### 11.5 llama.cpp

- **ggml 与 GGUF**：ggml 是它自带的张量库；GGUF 是单文件格式，把权重、超参数、tokenizer 和 chat template 打包在一起，用 mmap 加载，启动快。
- **量化格式**：早期的 Q4_0 / Q8_0 每 32 个权重一个 scale；K-quant（Q2_K～Q6_K）以 256 个权重为超块，块内再分小块各带 scale，`Q4_K_M` 这类后缀表示对敏感张量用更高精度的混合方案；I-quant（IQ1～IQ4）用码本做极低比特，配合校准数据算出的重要性矩阵（imatrix）效果更好。kernel 在计算时现场反量化，本质就是 W4A16 这类 weight-only 思路（6.4）。
- **CPU 与 GPU 混合**：`-ngl` 指定放到 GPU 上的层数，其余层在 CPU 上算；MoE 模型可以把专家权重留在 CPU 内存（`--n-cpu-moe` 或 `-ot`），只把 attention 和共享部分放进显存，这样显存不够也能跑大 MoE。
- **服务**：`llama-server` 提供 OpenAI 兼容接口，`-np` 指定并发槽位数，支持连续批处理和投机解码（草稿模型或 n-gram）。

**优点**：部署最简单，一个二进制文件即可运行，不依赖 Python；跑在几乎所有硬件上，Apple Silicon 和纯 CPU 支持最好；量化格式丰富。
**缺点**：为单用户、小 batch 优化，高并发吞吐远低于 vLLM 和 SGLang；PD 分离、大规模 EP 这类服务端特性基本没有。

### 11.6 怎么选，怎么公平地比

**选型**：

| 场景 | 首选 |
|---|---|
| 通用线上服务，模型多、换得勤 | vLLM |
| 多轮对话、Agent，前缀复用多 | SGLang（vLLM 开前缀缓存也能吃到大部分收益，最好拿自己的流量实测） |
| DeepSeek 类大 MoE 的多机部署（PD 分离、大规模 EP） | SGLang 或 vLLM，配合各自的 PD 分离方案；NVIDIA 全栈可考虑 TensorRT-LLM 加 Dynamo |
| NVIDIA 新卡上追求极致延迟或 FP4 | TensorRT-LLM |
| 本地、单用户、CPU 或 Mac、显存不够 | llama.cpp（或封装它的 Ollama） |
| 国产卡 | 厂商维护的 vLLM / SGLang 插件或分支（3.6 Q2） |

**公平对比**（通用方法见 8.10）：

- **配置对齐**：同一份权重、同样的 dtype 和量化格式、同样的最大并发和最大长度；前缀缓存要么都开、要么都关。
- **负载对齐**：固定输入和输出长度（随机 prompt 加 `ignore_eos`），或者用同一份真实流量回放。工具用 `vllm bench serve`、`python -m sglang.bench_serving`。
- **按并发扫描**：在多个并发或请求速率下分别报告吞吐、TTFT 与 TPOT 的 p50 / p99，比较的是"满足 SLO 时的吞吐"（goodput），而不是单点峰值。
- **热身要充分**：首次出现的每种 batch 形状都要编译和录制 CUDA Graph，这部分时间不能落进计时；但热身和计时也不能用同一个 prompt，否则前缀缓存命中，prefill 快得不真实。
- **自检**：用 roofline 估算上限（8.7），测出来超过上限一定是测错了。

**部署时常踩的坑**：

- **容器里 TP > 2 时 NCCL 报 "unhandled system error"**：Docker 默认 `/dev/shm` 只有 64 MB，放不下 NCCL 的进程间缓冲区。启动容器时加 `--shm-size=16g` 或 `--ipc=host`。
- **离线脚本报 "start a new process before the current process has finished its bootstrapping phase"**：vLLM 默认用 fork 启动 worker，但父进程已经初始化过 CUDA（比如创建引擎前先调用了 `torch.cuda`）时会强制改用 spawn，这时脚本缺少 `if __name__ == "__main__":` 就会报这个错（10.1）。
- **报错信息不指向真正原因**：多进程引擎的日志里，最后一条往往是 `BrokenPipeError` 之类的连带错误，要往前找第一个报错。
- **量化 MoE 的 TP 不是想切几份就切几份**：专家的中间维度切分后要满足 kernel 的分块对齐，切不开时换量化格式或降低 TP。

### 11.7 常见面试问答

**vLLM 和 SGLang 的核心区别是什么？**

最初的区别是 PagedAttention 与 RadixAttention，现在两边的特性已经高度趋同：都有分页 KV、前缀缓存、chunked prefill、CUDA Graph、CPU 与 GPU 重叠的调度、投机解码和 PD 分离。真正的差别在于：

1. **前缀缓存的数据结构**：vLLM 用块哈希表，只匹配整块；SGLang 用 radix tree，page 为 1 时按 token 匹配，可选按前缀命中排序的调度策略。
2. **工程侧重**：vLLM 覆盖的模型、硬件和插件生态最广；SGLang 调度器更精简，在大规模 MoE 部署上投入较早。
3. **最终以实测为准**：在自己的模型、硬件和流量分布上测，用上一节的方法。

**为什么调度器的 CPU 开销这么重要？**

小模型或小 batch 的 decode，一步只要几毫秒甚至更短；而调度、准备输入、采样后处理都在 CPU 上，可能要零点几到一两毫秒，这段时间 GPU 是空闲的。解决办法是让 CPU 准备第 n+1 步的同时 GPU 在算第 n 步（vLLM 的异步调度、SGLang 的 overlap 调度）。难点在于第 n+1 步的 batch 组成依赖第 n 步的结果，比如哪些请求已经结束，要等结果出来才知道。通常的处理是先按"都没结束"来准备，结果出来后再修正，已结束的请求可能多算一个 token 然后丢弃。

**新模型怎么接入推理框架？**（以 vLLM 为例）

1. 用框架提供的并行层（如 `QKVParallelLinear`、`RowParallelLinear`）和 attention 层写模型类；
2. 写权重加载的名字映射，处理 QKV、gate / up 合并后的切分；
3. 注册模型架构名，确认 tokenizer 和 chat template；
4. 与 Hugging Face transformers 的参考实现对拍：同 dtype、greedy 解码，先比第一层输出，再比最终 logits。对不上时逐层二分定位。常见的坑是 RoPE 变体、归一化的写法（如 `(1 + w)` 形式的 RMSNorm）、attention 的 head 排布。

**TensorRT-LLM 为什么快，为什么很多团队还是选 vLLM 或 SGLang？**

快在 NVIDIA 针对每代架构手工调优的 kernel 和低精度支持。不选它的原因是新模型支持慢、只支持 NVIDIA、定制和调试的成本高；而 vLLM 和 SGLang 也在大量引入 FlashInfer、CUTLASS、DeepGEMM 等高性能 kernel，差距在缩小。

**llama.cpp 为什么能在 CPU 上跑大模型，为什么不适合线上高并发？**

batch 1 的 decode 是访存瓶颈，速度上限约等于内存带宽除以权重字节数（8.7）。4 bit 量化把权重压到 BF16 的约四分之一，CPU 的内存带宽就能跑出可用的速度；MoE 每个 token 只激活一小部分专家，读的权重更少。但它的 kernel 主要为小 batch 优化，调度和 KV 管理也比较简单，高并发下吞吐远不如为服务端设计的引擎。

**自研芯片怎么接入 vLLM？**

走 platform plugin：实现平台接口（设备、通信、内存）、attention 后端和关键算子，尽量不改 vLLM 主干代码。社区里昇腾的 vllm-ascend 就是这个模式。权衡见 3.6 Q2，更多接入方式见附录 A 第 9 篇。

## 附录 A 来源链接

原稿列出的延伸阅读（原稿多数只保留了标题与作者）：

1. 字节跳动 AI Infra 面试一百题（十八）—— birdcage
2. 分享｜英伟达 AI Infra 五面面经 —— 小玖不想打工
3. 小鹏 AI Infra 部署一面 —— 噔噔笑笑果
4. 小鹏 AI Infra 部署二面（凉）—— 噔噔笑笑果
5. 摩尔线程 AI Infra 三轮技术面实录，硬核 —— 程序员峰哥
6. AI Infra 字节三面面经 —— 星星大王
7. 美团 AI Infra 一面（贼难）—— 程序员面试
8. AI Infra 记录 15 —— 77
9. 漫谈 NPU 接入 vLLM 的各种姿势 —— 刘景初（知乎）：<https://zhuanlan.zhihu.com/p/2101793226646733401>

## 附录 B 原稿截图说明

原稿附有 17 张截图（图 1–14 按顺序单独排列，图 15–17 并列展示）。图片没有随文本导出，这里只保留说明，需要时请对照原始文档查看。
