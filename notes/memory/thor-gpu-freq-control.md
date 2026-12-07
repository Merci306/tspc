---
name: thor-gpu-freq-control
description: "Thor GPU 锁频/读频:cur_freq 是陈旧值必须读 target_freq,可选频率表,pin 的写入顺序"
type: reference
---

Jetson Thor(<Thor 主机>)的 GPU 频率控制在 `/sys/class/devfreq/gpu-gpc-0/`(**只有 gpc-0 是 SM 时钟**;`gpu-nvd-0` 是 NVDEC、`8188050000.vic` 是 VIC,都与 CUDA 算力无关)。

**可选频率:`54 + 9k` MHz,k=0..169,共 170 档,上限 1575 MHz**(= 之前实测的满频)。另两个同为 9 MHz 等差表但上限不同:vic 1107 MHz(118 档)、nvd 1692 MHz(183 档)。

**最大的坑:`cur_freq` 不更新,是陈旧值。** 2026-09-04 实测:min/max/target 全为 1107000000 时,`cur_freq` 仍读 1575000000,而 `clock64()`+cudaEvent 自校准测出真实 SM 频率 = **1107.0 MHz**(三次 623.315/623.319 ms 完全一致)。所以:

- 读当前频率 → **`min_freq`/`max_freq`**(你自己写进去的值,最可靠)+ **`gpuclk` 自校准**(地面真值)
- `target_freq` → ⚠️ **只在刚跑完负载时准;GPU 空闲时也会退化成陈旧值**(2026-09-11 实测:min=max=1107 钉死、gpuclk 三次 1107.0,空闲时 `target_freq` 却读 1575,跑完一次 kernel 立刻变回 1107)。比 `cur_freq` 好一点但不能单独依赖。
- `cur_freq` → ❌ 别信
- `nvidia-smi -q -d CLOCK` → ❌ Thor 上 Graphics/SM/Memory 全 `N/A`,Applications Clocks 是 deprecated
- `cudaDevAttrClockRate` → ❌ 1048576 KHz 假值(见 [gpu-test-servers](gpu-test-servers.md) 第 2 条)
- 地面真值 → `~/claude_fa_test/gpuclk`(源码 gpuclk.cu,`nvcc -O2 -arch=sm_110`,~2s 出 3 次读数)

**Why:** 做 cycle→ns 换算或频率扫描时,若信 `cur_freq` 会把 1107 MHz 的数据当成 1575 MHz 算,系统性偏 42%。

**How to apply:** 钉死某一档要 min 和 max 都写,且顺序不能错(内核强制 min ≤ max):降频先写 min 再写 max,升频先写 max 再写 min。只写 `min_freq` 只抬地板,podgov 仍会冲到 max。governor 默认 `nvhost_podgov`(polling 25ms),可选 tegra_wmark/userspace/performance/simple_ondemand。`trans_stat` 是 170×170 矩阵,`cat` 会报 `File too large` 读不了。SSH 跑 sudo 加 `-tt`。

**写入必须用 `bash -c`,`sh -c` 会静默失败**(2026-09-11):`echo <pw> | sudo -S sh -c "echo 1107000000 > $D/min_freq"` 那层嵌套引号被吃掉,**返回 rc=0 但 sysfs 纹丝不动**。用 `echo <pw> | sudo -S -p "" bash -c "echo N > $D/min_freq; echo N > $D/max_freq"`。

**只写 `min_freq` 不降频(实测)**:2026-09-11 实测 `min=1107, max=1575` 时,`gpuclk` 测出仍是 **1574.2~1575.0 MHz** —— podgov 有负载照样冲到 max。`min_freq` 只抬地板。**降频必须 min 和 max 都写。** 另外 `FREQ=... ` 赋值要写在 `echo $FREQ | tee` **之前**,否则往 sysfs 写空串报 `tee: Invalid argument` 而静默失败。

**1575 vs 1107 的实测缩放:平均只有 1.217,远小于纯频率比 1.423**(14 个模型/配置,2026-09-11)。说明这批模型不是纯 SM-bound。分布很分散:spconv 系列最吃算力(1.31~1.34,接近频率比),`<内部模型 C>` 只有 1.070、`<内部模型 D>` 1.097(**几乎不受频率影响,瓶颈不在算力**),TRT 插件模型 1.19~1.22。**不能用频率比去线性换算不同模型的延迟。** spconv 的 search 最优配置在两个频率下完全相同,调参结论不随频率变。

**锁频会在一长串实验中途掉回去,必须每次测量前复核 `target_freq`。** 2026-09-11 跑了一轮 1575→1107→999→918 扫频后又写回 1575,但几小时后 target 又变回 1107 —— 没查清是哪次写入残留还是 podgov 拉回的。教训:**别凭"我记得我设过 1575"就下结论**,每批测量前 `cat target_freq` + 跑一次 `gpuclk`,两者都对上再测。代价是真实的:同一个 engine 在 1575 是 4.684 ms、1107 是 5.727 ms(1.22×),足以让人误判成模型变慢了。
