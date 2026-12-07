---
name: 5090-fp4-mma-reality
description: 5090 (sm_120a) 有 FP4 E2M1 mma.sync 但吞吐=FP8、无 block_scale、cuBLASLt 不暴露
type: project
---

2026-10-08 实测。用户指出"5090 有他自己的 FP4"，触发深入探测。

## 结论：FP4 mma 存在但无性能收益

sm_120a 接受 `mma.sync.aligned.m16n8k32.row.col.f32.e2m1.e2m1.f32.kind::f8f6f4`，
**但 K=32 与 FP8 相同（Thor/B200 的 FP4 用 K=64）**，吞吐 100.7 vs FP8 102.2 TFLOPS。
没有独立 FP4 datapath——只是把 FP8 管道的 bit 重新解释为 E2M1。

## 编译要求

必须用 `-gencode arch=compute_120a,code=sm_120a`。
`-arch=sm_120`（nvcc 默认的 `compute_120`→`sm_120` 路径）会报
`Feature '.kind::f8f6f4' not supported on .target 'sm_120'`。
`sm_120a` 的 `a` 后缀是必需的。

## sm_120 不支持的指令（全 FAIL）

- `wgmma.*`（fence/commit/wait/mma_async 全部拒绝）
- `tcgen05.*`（alloc/dealloc/mma 全部拒绝）
- `.kind::mxf4nvf4`（Thor/B200 的 FP4 kind）
- `.block_scale`（任何精度都不行）
- K=64 的 FP4 mma

## cuBLASLt 为什么不给 FP4

穷举 42 种 cuBLASLt FP4 配置（7 种 scale mode × 2 种 layout × 3 种输出类型…），
全部返回 NOT_SUPPORTED(7) 或 INTERNAL_ERROR(15)。
原因：没有 block_scale → 裸 E2M1（最大 1.875，3 级精度）不可用于实际 GEMM；
没有 K-doubling → 性能不比 FP8 好 → NVIDIA 选择不暴露。

## 对 MoE 混合精度的影响

5090 上 ExpertPlex+DQ 应该用 **FP16 (hot) + FP8 (cold)**，不是 FP4。
FP8:FP16 = 2:1 的吞吐差仍然足够让 work stealing 有意义。

**Why:** 用户说"5090 有自己的 FP4"是对的——mma.sync 指令存在。但性能等于 FP8，
加上无 block scaling，完全不值得用。

**How to apply:** 做 5090 混合精度 MoE 用 FP8 不用 FP4。提到 FP4 时需区分
"硬件能力存在" vs "有实用价值"。Thor/B200 上 FP4 值得用（2× FP8 吞吐 + block_scale）。

⚠️ 修正 [fa-fp4-runs-on-thor](fa-fp4-runs-on-thor.md) 中的"5090 不要试"：FP4 mma 指令可以跑，
只是没有性能收益也没有 cuBLASLt 支持。
