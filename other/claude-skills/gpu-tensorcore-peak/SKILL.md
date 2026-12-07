---
name: gpu-tensorcore-peak
description: Measure a GPU's real Tensor Core peak throughput (bf16/fp16/int8/fp8) with a pure mma.sync register-resident benchmark, to use as the denominator for "what % of hardware peak is my kernel hitting?". Use whenever the user asks for 峰值/peak TFLOPS/TOPS, 理论算力, "占峰值多少", "硬件上限", roofline denominators, or wants to know whether a slow GEMM is a bad kernel or a small GPU. Also use when an achieved throughput number looks impossibly high and you need to check it against a ceiling. Handles Jetson (Orin/Thor) and desktop cards; auto-sweeps accumulator count, auto-rejects dead-code-eliminated runs, and self-checks for GPU contention.
---

# GPU Tensor Core 峰值实测

**为什么需要这个**：只有实达吞吐没有峰值做分母，就分不清「kernel 写得好」和
「硬件本来就小」。有了峰值才能说「cuBLAS 已吃到 96%，别再手写 GEMM 了」
或者「只吃到 62%，还有余量」。

## 快速开始

```bash
cd <skill>/scripts
chmod +x run_peak.sh
./run_peak.sh                      # 自动探测 arch，扫 NACC=1..16
./run_peak.sh --quick              # 只跑 NACC=4，快速看一眼
./run_peak.sh --arch sm_110a       # 手动指定 arch
./run_peak.sh --nacc "1 2 4"       # 自定义 NACC 集合
```

远程机器上跑（本项目三台设备的用法）：

```bash
scp scripts/run_peak.sh scripts/tc_peak.cu <user>@<host>:/tmp/peak/
ssh <user>@<host> 'cd /tmp/peak && chmod +x run_peak.sh && ./run_peak.sh'
```

退出码：`0` 成功 / `1` 编译失败 / `2` **GPU 被占用，数据不可信** / `3` 全部被 DCE。

## 输出怎么读

```
=== 峰值汇总（各精度取扫描中的最大有效值）===
  精度                   峰值   最优 NACC
  bf16 m16n8k16              63.9   NACC=12
  int8 m16n8k32             123.3   NACC=16
  fp8 m16n8k32              138.2   NACC=12
  fp32 FFMA                   7.5   NACC=12

=== 可信度自检 ===
  fp32 FFMA 对照: 239.6 FLOP/SM/clk = 94% 规格(256)
  ✅ >= 90%，测量框架正常，峰值数字可用
```

**先看可信度自检，再看峰值。** FFMA 对照是已知理论值（每 SM 每 clk 256 FLOP
= 128 个 fp32 FMA 单元 × 2）。**下限按卡分档**：

| 卡型 | FFMA 下限 | 原因 |
|---|---|---|
| 数据中心 / Jetson（sm_87/110/100…） | **90%** | fp32 累加不砍 |
| GeForce（sm_120/89/86/75） | **55%** | **消费级把 fp32 累加吞吐砍半**，~62% 是正常值 |

低于下限时先查 `utilization.gpu`：**util 高 = 真被占用**，等空闲重跑；
**util = 0 = 只占显存不占算力**，重跑三次看一致性，一致就可用。

## ⚠️ 最重要的一条：本基准只测 `mma.sync` 管道

在有 **tcgen05**（异步 Tensor Core + TMEM）的设备上 —— **sm_100 (B200)、
sm_110 (Thor)** —— cuBLAS 走的不是 `mma.sync`，所以**实达吞吐会超过本基准
测出的"峰值"**。那不是测量误差，是**测错了管道**。

实测例子（Thor sm_110）：

| | 数值 |
|---|---|
| cuBLAS bf16 实达 4096³ | **81.9 TFLOPS** |
| 本基准 `mma.sync` 峰值 | 63.9 TFLOPS |
| 比值 | **128%** ← 矛盾 |

**「实达 > 峰值」是反证测错管道的信号。** 用 ncu 确认：

```bash
ncu --target-processes all --kernel-name-base function \
  -k "regex:gemm|Gemm|nvjet|cutlass" -c 1 \
  --metrics sm__inst_executed_pipe_tensor.sum,sm__cycles_elapsed.avg \
  python your_gemm.py
```

拿 `总 FLOP / sm__inst_executed_pipe_tensor.sum` 算每条 tensor 指令的 FLOP：

- **≈4096** → 是 `mma.sync.m16n8k16`，本基准的峰值就是真峰值
- **远大于 4096** → 是 tcgen05（整个 tile 一条指令）

Thor 实测 **780336 FLOP/指令 = 190× 一条 mma.sync**，kernel 名
`nvjet_tst_96x128_64x9_1x2_2cta_h_bz_NNN`（注意 `2cta`）。
真峰值应取 ncu 反推值（85.1，与实达 81.9 吻合 96%）。

**没有 tcgen05 的设备**（sm_87 Orin、sm_120 GeForce Blackwell）本基准即真峰值 ——
Orin 实测实达 29.8 / 峰值 37.9 = 79%，自洽。

## 五个测量陷阱（都实际踩到过，前三条产出过错误数字）

**1. 循环被 DCE 会给出天文数字。** 出现过 196416 TFLOPS。
`run_peak.sh` 已自动拒绝（>8192 FLOP/SM/clk 判为不可能）。
手动确认：`-Xptxas -v` 看寄存器数是否骤降（正常 148 → 被删后 20）。

**2. NACC 不是越大越好，最优值逐设备逐精度不同。**

| | Thor（20 SM） | Orin（16 SM） |
|---|---|---|
| bf16 最优 | NACC=12 | **NACC=1~2** |
| int8 最优 | NACC=16 | **NACC=2** |

Thor 上 NACC 2→12 涨 21%（小 NACC 时相邻 mma 串行等 latency）；
**Orin 上 1→3 反而掉 19%**（SM 少、寄存器压力大，occupancy 下降）。
用统一 NACC 会把 Orin bf16 低估 25%、Thor fp8 低估 18%。
`run_peak.sh` 默认扫一遍并逐精度取最大值，就是为了避免这个。

**3. 同一个 NACC 对不同精度可能一个有效一个被 DCE。**
Thor NACC=16 时 bf16/int8 正常、**唯独 fp8 被优化掉**。
所以守卫必须逐精度判，不能测一个就假定全体有效。

**4. Jetson 会降频，必须在负载中采样时钟。**
Thor 空闲 1575 MHz、跑起来掉到 1503 MHz。用空闲值当分母会算出
**「FFMA = 121% 规格」**这种超物理上限的荒谬值 —— 那不是超频，是分母错了。
`tc_peak.cu` 已改成在计时窗口内采样 8 次取最低。

另外 **CUDA 13 删掉了 `cudaDeviceProp::clockRate`**，且 Jetson 上
`nvidia-smi --query-gpu=clocks.max.sm` 报 `N/A`。时钟读这些路径：
- Thor：`/sys/class/devfreq/gpu-gpc-0/cur_freq`
- Orin：`/sys/class/devfreq/17000000.gpu/cur_freq`

**5. 判断「被占用」要看 utilization，不是 memory.used。**
5090 上 ollama 占着 22–29 GB 显存，一度判定数据被污染 —— 但
`utilization.gpu = 0%`，**它只占显存不占算力**，数字其实可用。
反过来，FFMA 只有 62% 也不是干扰，是 GeForce 砍 fp32 累加的正常值。

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
```
`run_peak.sh` 会自动查并在最后打印 util 快照。**不要 kill 别人的进程。**

**6. locale 会把小数点变成逗号，静默毁掉解析。**
某台机器 `LC_NUMERIC=id_ID.UTF-8`，awk 的 `printf` 输出 `223,0` 而非 `223.0`，
后续解析全部错位、数值被截断成整数。**这种 bug 只在特定机器上出现，
本地怎么测都测不出来。** `run_peak.sh` 已 `export LC_ALL=C`；
自己写解析脚本时也要记得锁。

**7. 交叉验证比重复更有说服力。**
同一套基准跑三次一致，只能证明没有随机噪声；**两套独立实现收敛，
才能排除系统性偏差**。本项目两套独立基准在三台设备上多数差异 ±5% 以内
（Thor int8 123.1 vs 123.3、Orin bf16 37.6 vs 37.9），峰值才算立住。

## 已测出的参考值

`mma.sync` 管道峰值（2026-08-13 实测，MAXN）：

| | **5090** sm_120 | **Thor** sm_110 | **Orin** sm_87 |
|---|---|---|---|
| SM / 负载中时钟 | 170 / ~2467 MHz | 20 / ~1503 MHz | 16 / ~1300 MHz |
| bf16 | **222.4 TFLOPS** | **63.2 TFLOPS** | **37.9 TFLOPS** |
| fp16 | 244.2 | 63.9 | 37.9 |
| int8 | **994.0 TOPS** | **123.3 TOPS** | **72.3 TOPS** |
| fp8 | **506.4 TFLOPS** | **138.2 TFLOPS** | ❌ 无 fp8 |
| fp32 FFMA 对照 | 66.5（**62%**，GeForce 正常） | 7.5（94%） | 5.0（94%） |

> **Thor 的 bf16 真峰值应取 ≥82**（tcgen05 路径，见上文）；63.2 只是
> 同步 warp 级管道的上限。5090 / Orin 无 tcgen05，表里就是真峰值。

另一套独立实现的交叉验证（差异多在 ±5% 内）：
5090 int8 958.1 / fp8 488.5，Thor int8 123.1 / fp8 134.2，Orin bf16 37.6 / int8 78.5。
那套还测了 5090 的 **FP4 nvf4 m16n8k64 = 1766.6 TFLOPS**（本基准未覆盖 FP4）。

配套的实达值（同期实测，供算占比）：

| 设备 | 精度 | 实达 | 占峰值 |
|---|---|---|---|
| Thor | bf16 cuBLAS 4096³ | 81.9 TFLOPS | **96%**（对 tcgen05 峰值）|
| Thor | MXF4 blockscaled | 338 TFLOPS | tcgen05 + FP4 |
| Orin | bf16 cuBLAS | 29.8 | 79% |
| Orin | fp16 cuBLAS | 27.8 | 73% |
| Orin | int8 `_int_mm` | 45.0 TOPS | 62% |

## 加新精度/新架构

`tc_peak.cu` 用宏 `MK_F(名字, PTX指令, A初值, B初值)` 生成 float 累加型 kernel，
int 累加型见 `k_s8`。加一条新精度只要：

1. `MK_F(k_xxx, "mma.sync.aligned.mMnNkK.row.col.f32.<dt>.<dt>.f32", 初值, 初值)`
2. `main()` 里加一行 `BENCH(k_xxx, float*, <2*M*N*K>, "标签", "TFLOPS")`
3. 用 `nvcc -arch=<arch> -cubin` 先确认该 arch 支持这条指令

> ⚠️ **写 inline PTX 测能力时，操作数个数写错会伪装成「硬件不支持」。**
> 判据：拿一个已知支持的 arch 做对照，两边都报 NO 就是自己语法错了。
> 例：`m16n8k32.s8` 的 A 矩阵需要 **4 个寄存器**，写成 2 个会报错。

## 文件

- `scripts/run_peak.sh` — 驱动脚本：探测 arch、扫 NACC、汇总、可信度自检
- `scripts/tc_peak.cu` — 基准本体（零内存流量、多累加器、DCE 守卫、负载中采样时钟）

相关：CuTe-LLM 三设备项目 README 的 §2.1.0(该项目代码不在本仓库)
有完整的三设备实测记录和推导过程。
