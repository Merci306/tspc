---
name: moe-routing-amplifies
description: MoE 的离散路由会把 1e-2 的数值噪声放大成不同文本;对拍基准必须选同一套算法
type: project
---

CuTe-LLM 给 MoE 接 CUDA Graph 时实测(2026-08-17,5090)。

`graph_decode._decode_forward` 与 `model.Qwen3.forward` **本来就不是同一套算法**:
前者为了形状静态,attention **每步算满 max_seq 再用 -inf mask**,后者按实际长度算。
两者 logits 差 ~1e-2(浮点求和顺序不同,谁也不比谁"更对")。

- **dense**:这只是噪声,32/32 token 稳过
- **MoE**:同一个 1e-2 会**翻掉 top-4 里的一个 expert**,输出立刻变 25%,
  逐步 rel 从 1.4e-2 涨到 1.1e-1,第 9 步 token 分家(gap 0.047 < rel 0.078),
  之后 rel 到 1.26 完全跑偏 -> **9/32**

**Why:** 路由是**离散**的。连续的小扰动经过 topk 变成离散翻转,再经 48 层放大。
这是 MoE 特有的,dense 不会。

**How to apply:**
1. 验「图捕获有没有改变行为」时,参照必须是**同一份 `_decode_forward` 不捕获**,
   不能拿 `model.forward`。换对基准后立刻 32/32。
2. 面向用户的后果:**同一个 MoE 模型,graph decode 和 eager `model.forward`
   会生成不同的文本**。不是 bug,但两条路不能混用、也不能互相当参照。
3. token 一致率对 MoE **必要但不充分** —— 路由被冻结只在路由变化时才暴露。
   要直接探针:合成 gate 权重让路由成为 token id 的闭式函数
   (embed 设正交基 + attention 输出清零 + gate[e][t]=1 iff e∈S(t)),
   逐步断言图内路由 == 闭式解。见 `verify_moe_graph.py` 的 D4-b。

相关:[moe-int8-fails](moe-int8-fails.md)(kernel 与量化路线)、[megakernel-vs-pdl](megakernel-vs-pdl.md)(launch 开销)。
