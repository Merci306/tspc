---
name: moe-int8-fails
description: "MoE 上「逐 expert 一次 GEMM」全输,但 indexed grouped GEMV 能吃到 80% 带宽"
type: project
---

CuTe-LLM 加 MoE 支持(目标 Qwen3-30B-A3B)时的量化路线实测,2026-08-14~17,
5090 + Thor。脚本在 `<本机资料目录>/CuTe-LLM-三设备/`:`qwen36_shape_bench.py`
`qwen36_gemv_bench.py` `moe_bench.py` `verify_moe_c3.py`。

## 输的是「逐 expert 一次调用」,不是 int8 本身

- `torch._int_mm` 要求 M>16,而 MoE 单 expert 的真实 M = batch×top_k/E,
  batch 512 时只有 16 —— **永远落在失效区**。
- 单发 W8A16 GEMV(`quant_triton_int8`):6 个 MoE 形状 × 3 个 M × 2 设备
  = **12/12 全输**(0.39–0.76×)。根因是 ~14.5 µs 固定启动地板,
  BLOCK_N 扫 4→64 差异 <8%,**调参无效**。
- `torch._scaled_grouped_mm` 要求 CC ∈ [9.0, 10.0];5090 是 12.0、Thor 是 11.0,
  **两台都用不了**。`torch._grouped_mm` 只收 fp32/bf16/fp16,**不收 int8**。
- `_grouped_mm` 的耗时 **≈ 10 µs × expert 数,与工作量无关**(E=128 M/e=16
  是 1320 µs,工作量翻 4 倍到 M/e=64 仍是 1287 µs)。decode 用它是 447 ms/token。

## 赢的写法:indexed W8A16 grouped GEMV

`_gemv_w8a16` 加一个 expert 下标(`base = wq_ptr + e*N*K`,约 30 行),
权重按 `(E,N,K)` 存。**不 dequant、不排序、不 gather**,形状全静态可捕获。

    每层两步(w13+w2)   5090 34.2 µs -> 1.64 ms/token
                       Thor 155.5 µs -> 7.47 ms/token
    w13 有效带宽       5090 1432 GB/s(峰值 1792 的 80%)、Thor 256 GB/s
    比 grouped_mm 快   37×

**Why:** 把「每 expert 一次 launch」换成「一次 launch 内部按下标跳转」——
固定开销从 ×E 变成 ×1。与 [int8-beats-fp4-e2e](int8-beats-fp4-e2e.md)、[megakernel-vs-pdl](megakernel-vs-pdl.md) 同一个病:
不是 kernel 不够快,是启动开销。

**How to apply:** 整层实测 251 µs 里只有 34 µs 是 kernel,其余 ~218 µs 是
wrapper(sort/gather/combine 那 20 来个小 kernel)的 launch 开销 —— 那是
CUDA Graph 的活,调 tile 解决不了。另:MoE 量化的第一价值仍是**显存**
(60→30 GB,决定能否进 5090 的 32 GB)。

## 三个测量陷阱(都真踩过)

1. **L2 假热**:一次 decode 只读 8 个 expert = 25.2 MB,而 5090 有 100 MB L2、
   Thor 有 32 MB L2 —— 固定 eid 反复跑测的是 L2 不是 DRAM。第一版这么测,Thor
   报 411 GB/s 而它 DRAM 只有 232,「实达>峰值」是测错管道的反证(同
   [tc-peak-measurement](tc-peak-measurement.md))。改成每次迭代轮换 expert 后 Thor 120.9 → 155.5 µs,
   **虚报 29%**。
2. **eager 微基准高估图内优化 5 倍**:`_combine` 从 720 个小 kernel 换成 1 个融合
   kernel,eager 单测是 110.6 → 12.7 µs(48 层折算省 **4.7 ms**),端到端实测只省
   **0.95 ms**(10.84 → 9.89 ms/tok)。因为那些 kernel **本来就在 CUDA Graph 里**,
   图内 dispatch 成本远低于 CPU 侧 launch。**「减少 kernel 数」类优化的收益,
   必须在图内的端到端上量,eager 微基准只能用来排序、不能用来预测。**
3. **拿两个近似值互比,容差要由各自误差推出来**:验融合 combine 与 torch 回落
   一致时写了 `rel < 1e-3`,而两者对 fp64 的误差分别是 1.4e-3 / 2.2e-3 ——
   差 1.6e-3 完全正常,判据该用三角不等式(差 ≤ 各自误差之和)。
