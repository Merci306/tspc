---
name: tcgen05-sync-granularity
description: tcgen05 指令各自的执行粒度(warp/单线程/commit+mbarrier)与 Thor 上 DQ NVFP4 移植时踩过的坑;单次 MMA 的独立测试会掩盖错误
type: feedback
---

tcgen05 指令不能一概按 ".sync.aligned = 全 CTA 执行" 处理,粒度各不相同:
- alloc / dealloc / relinquish_alloc_permit:**一个 warp** 执行,每个 CTA 只让一个 warp 做。全 CTA 执行 = 4 次 alloc,只 dealloc 1 次 → 报 "tensor memory not completely freed"
- mma / cp / commit:**单线程发射**。128 个线程都发 = 同一累加器被累加 128 次
- MMA 完成只能通过 `tcgen05.commit` → mbarrier 观察;`tcgen05.wait::ld/st` 只等 tcgen05.ld/st,**不等 MMA**
- tcgen05.ld 地址 = `tmb + ((warp*32) << 16) + col`;warp w 只能访问 lane [32w, 32w+32),lane 内偏移由硬件处理
- 通用代理写的 SMEM 要先 `fence.proxy.async.shared::cta`,tensor core 才能看到

**Why:** 2026-10 把 DQ 的 NVFP4 MMQ 移植到 Thor 时连续踩了以上每一个坑。独立测试 tcgen05_v8.cu 显示 "PASS",但它只做一次 MMA 且 accumulate=0,128 次重复写入的结果一样,把错误全盖住了。
**How to apply:** 写 tcgen05 / TMEM 代码时按上面的粒度逐条核对;验证必须覆盖多个 K 块累加的情况,并用 nsys 确认实际 launch 的是目标 kernel。相关:[fa-fp4-runs-on-thor](fa-fp4-runs-on-thor.md)、[thor-sm-to-sm-dsmem](thor-sm-to-sm-dsmem.md)

端到端出乱码那次，根因不在 FP4，而是 CUDA 13.2 误编译 get_int_b2，见 [cuda132-get-int-b2-miscompile](cuda132-get-int-b2-miscompile.md)。修好之后，带 ODP 跑 tcgen05 预填充能正确输出 `Paris`；但在 1.2k–2.4k token 的 prompt 上，比不带 ODP 慢约 2 倍(2026-10-13)。nsys 拆分结果：慢在 kernel 本身，只有约 14 TFLOPS(每个 K=64 装数据→单条 MMA→等 mbarrier，全串行)；权重流式加载被计算掩盖，H2D 只占 0.56 s。用 nsys 抓 ODP 要用 `llama-perplexity`(支持 `--odp-blocks`)，llama-server 在 nsys 下退出时会崩，抓不到 kernel。
优化过程 (2026-10-13)：K=512 批量发 MMA，26.3 TFLOPS → 宽读取，43.1 → 双缓冲，46.1 TFLOPS。perplexity 每步都逐位不变 (3.9777)。拆开计时发现装数据占 kernel 时间 93–95%，MMA 只占 5–15%，所以宽读取 (逐字节 memcpy 改成 u32/uint4) 收益远大于双缓冲，应该先做。Thor 上 ncu 不可用 (`Profiling is not supported on device 0`)，只能自己写只装数据、只跑 MMA 的计时 kernel 来拆分。最终 ODP 在 ≥2048 token 时比不带 ODP 快 6–13%，1173 token 时慢 3%；剩下最明显的开销是 llama-odp.cpp:832 每个矩阵乘后面的 `ggml_scale`。
