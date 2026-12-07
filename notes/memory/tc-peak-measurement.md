---
name: tc-peak-measurement
description: "测 GPU Tensor Core 峰值的方法学 —— mma.sync 基准的五个陷阱,及\"实达超峰值\"如何反证测错了管道"
type: reference
---

给 CuTe-LLM 三设备项目补「占硬件峰值百分比」时写的纯 `mma.sync` 峰值基准
(`CuTe-LLM-三设备/tc_peak.cu`,README §2.1.0)。**五个陷阱有三个直接产出过错误数字**,
值得复用。相关 [int8-beats-fp4-e2e](int8-beats-fp4-e2e.md)、[gpu-test-servers](gpu-test-servers.md)。

**基准设计**:操作数/累加器全在寄存器、零内存流量、NACC 个独立累加器打断依赖链、
条件永假的写回阻止 DCE。**必须带一个已知理论值的对照项**(fp32 FFMA = 每 SM
每 clk 256 FLOP),否则无法判断数字是否可信。

**实测峰值**(2026-08-12):

| | Thor sm_110 (20 SM/1512MHz) | Orin sm_87 (16 SM/1300MHz) |
|---|---|---|
| bf16 | 63.9 TFLOPS (NACC=12) | 38.5 (NACC=1) |
| int8 | 123.3 TOPS (NACC=16) | 72.4 (NACC=2) |
| fp8 | 138.2 TFLOPS (NACC=12) | 无 |
| FFMA 对照 | 97% 规格 | 94% |

**五个陷阱:**

1. **循环被 DCE 会给出天文数字。** 报过 196416 TFLOPS。判据:`-Xptxas -v` 看
   寄存器数是否骤降(148 → 20)。已加自动守卫:每 SM 每 clk > 8192 FLOP 直接拒绝输出。
2. **NACC 不是越大越好,最优值逐设备逐精度不同。** Thor 2→12 涨 21%(等 latency),
   **Orin 1→3 反而掉 19%**(SM 少、寄存器压力大,occupancy 下降)。
   我第一版用统一 NACC,把 Orin bf16 低估 25%、Thor fp8 低估 18%。
3. **同一 NACC 对不同精度可能一个有效一个被 DCE** —— Thor NACC=16 时 bf16/int8
   正常、唯独 fp8 被删。守卫要逐精度判。
4. CUDA 13 删了 `cudaDeviceProp::clockRate`;Jetson 上 `nvidia-smi` 报 N/A。
   时钟读 `/sys/class/devfreq/gpu-gpc-0/cur_freq`(Thor)或 `17000000.gpu/cur_freq`(Orin)。
5. **共用机器上「数字稳定」≠「数字可信」。** 5090 三次跑出 223/224/226,稳得很,
   但别人的 ollama 占着 100% 利用率 —— 靠 FFMA 对照只有 62%(另两台 94-97%)才发现。

**最有价值的一条:「实达 > 峰值」是反证测错管道的信号,不是测量误差。**

Thor 实达 81.9 TFLOPS 却测出峰值 63.9(128%)。用 ncu 查 cuBLAS 发的什么指令:
kernel 名 `nvjet_tst_..._2cta_...`,`sm__inst_executed_pipe_tensor.sum=176128`,
反推**每条 tensor 指令 780336 FLOP = 190× 一条 mma.sync** —— 那是 `tcgen05`
异步 TC(整 tile 一条指令、累加器在 TMEM),不是 mma.sync。
**所以 mma.sync 基准在有 tcgen05 的设备(sm_100/sm_110)上测的是错的管道**;
Orin(sm_87,无 tcgen05)则自洽(实达 29.8 / 峰值 38.5 = 77%)。

副产品:借这次复测**推翻了 README 里 Orin 的三个旧数字** ——
fp16 19.2→27.8、bf16 13.3→29.8、int8 14.8→45.0 TOPS。
旧 int8 用 cuBLASLt 手写 col-major(吃不到 IMMA 快路径),新值用 `torch._int_mm`。
**这解决了挂很久的「Orin int8 反常慢于 fp16」悬案:不是 sm_87 的架构特性,
是调用方式**。与 `_int_mm` 的 B 必须传转置视图(contiguous 慢 3.2×)同源 ——
int8 TC 对布局极度敏感,布局不对就静默走慢路径。
