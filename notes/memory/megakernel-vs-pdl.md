---
name: megakernel-vs-pdl
description: 知乎「MegaKernel是创新还是传销？」实测拆解 —— Multistream+PDL 能吃到 MegaKernel 九成收益
type: reference
---

知乎问题 https://www.zhihu.com/question/2013258505231050695 下某位答主的回答
(answer/2071314457918183125)。知乎对 WebFetch 返回 403，要经 `https://r.jina.ai/<url>` 抓。

作者在 B300 上跑 GLM-5.2-FP8，把「消除 GPU 空转」的四条路拆开逐条计时
(单层 80 us 起步)：kernel fusion 23%、Multistream 27.9%、PDL 12%、
Multistream+PDL 叠加共 40% (61.6 → 37.0 us)；自研 MegaKernel (MegaRTP) 只到
44.3 us，**反而输给 Multistream+PDL**。另引另一位作者在 H100 的实验：81 个普通
kernel + PDL 达到 MegaKernel 吞吐的 97.4%。

关键机理：tile 级依赖只有在「producer 要跑多个 wave + GPU 有空闲硬件」时才有额外
overlap 窗口；decode 的 M=16、blockM=16 只有一个 tile，tile 级 event 退化成 kernel
级依赖，收益归零。MegaRTP 还有 4.671 us 固定框架开销。

**Why:** 与 [int8-beats-fp4-e2e](int8-beats-fp4-e2e.md) 是同一条结论的两个方向 —— 那条说封装层吃掉 kernel
优势，这条说调度层的最后 5-10% 不值那个开发成本。

**How to apply:** CuTe-LLM 里 D 路线修完同步后仍 48.7% idle、3368 launch/step，
且 CuTeDSL 发在 legacy default stream 上导致 CUDA Graph 走不通 —— 按这篇的递阶，
下一步该试 Multistream + PDL 而不是自己写 MegaKernel。PDL 需要 CC 9.0+：
5090 (sm_120)、Thor (sm_110) 可用，Orin (sm_87) 不可用。
