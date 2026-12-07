---
name: cutlass-cross-precision-infeasible
description: "方案 B 不可行:CUTLASS sm_120 的 TiledMma 是编译期模板,单 kernel 跨精度 work stealing 不值得做"
type: project
---

2026-10-12 评估。ExpertPlex+DQ 方案 B（单 CUTLASS kernel 内跨精度 work stealing）不可行。

## 根因：MMA 精度 = 编译期模板参数

sm_120 grouped GEMM 的核心 mainloop（`sm120_mma_array_tma_blockwise_scaling.hpp` ~830 LOC）
使用 `TiledMma` 作为**编译期模板类型**。MMA atom 类型
（`SM120_16x8x32_TN<half,half,float>` vs `SM120_16x8x32_TN<e4m3,e4m3,float>`）
在 `cute::gemm(tiled_mma, ...)` 处被 baked into PTX。
无法在运行时按 group 切换精度。

## 改造成本

- Fork mainloop：~1500 LOC 新/改，跨 3-4 个 CUTLASS header
- 需要同时持有两套 `TiledMma` 的 register fragment + 两套 smem 布局
- FP16 用 K=64 tile，FP8 用 K=128 tile，smem allocation 完全不同
- FP8 需要 blockwise scaling 逻辑，FP16 不需要

## 为什么不值得

1. Dual-smem 会**砍半 occupancy**，抵消 2-4% 的 work stealing 收益
2. 方案 A（cuBLAS FP16 ∥ CUTLASS FP8 双流）已吃到理论上限的 **87%**
3. 每次 CUTLASS 更新都要 rebase fork

→ 方案 A 是正确选择。

**Why:** 用户考虑用单 kernel 做跨精度 work stealing 来消除双流方案的 SM 争抢。
实际分析发现编译期约束 + occupancy 损失使之不可行。

**How to apply:** ExpertPlex+DQ 在 5090 上走 cuBLAS FP16 + CUTLASS FP8 双流并发。
不要尝试修改 CUTLASS 做跨精度 kernel。Thor/B200 (sm_100) 上情况可能不同——
sm_100 用 wgmma（不是 mma.sync），需要另做评估。

相关：[5090-fp4-mma-reality](5090-fp4-mma-reality.md)、[moe-suits-thor](moe-suits-thor.md)
