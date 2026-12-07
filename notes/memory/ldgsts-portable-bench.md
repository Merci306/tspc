---
name: ldgsts-portable-bench
description: 把 microbench-blackwell 的 ldgsts(cp.async)延迟基准移植到 Orin/Thor 的改法与实测数据
type: project
---

2026-07-29 把 `microbench-blackwell` 的 `ldgsts_latency` 移植到 Jetson Orin(sm_87)和 Thor(sm_110)。原版硬编码 B200 参数,直接跑数字会 2 倍乱跳。可移植版在本机 scratchpad `ldgsts_lat_portable.cu`,设备上 `/tmp/lat87`、`/tmp/lat110`。

**原版所有硬编码 → 改成运行时查询:**
- `NUM_SMS = 148` → `p.multiProcessorCount`
- `L2_SIZE = 126.5MiB` → `p.l2CacheSize`(flush buffer 取 3 倍)
- shared mem **完全没检查** → 查 `p.sharedMemPerBlock`(**Orin/Thor 都只有 48KB 默认!** 尽管 per-SM 有 164/228KB),超了要 `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` opt-in,上限查 `cudaDevAttrMaxSharedMemoryPerBlockOptin`(163/227KB)
- 占用率靠假设 → 用 `maxThreadsPerMultiProcessor`(都是1536)、`maxBlocksPerMultiProcessor`(Orin 16 / Thor 24)、smem 三者取 min 来 clamp
- block 大小没校验 → 查 `maxThreadsPerBlock`(都是 1024)

**原版两个真实 bug(不只是参数问题):**
1. **线程共享缓存行**:slot 按 `LOAD_SIZE`(16B)间隔排布,128B 缓存行里挤 8 个线程 → 1 个 miss + 7 个 hit,测出的是混合值,这是数字乱跳的主因。改成**按 128B 缓存行间隔**,每线程独占一次 line fill。
2. **工作集小于 L2**:Orin 上默认配置数组只有 0.16MiB vs 4MiB L2,根本没碰 DRAM。改成**至少 4 倍 L2**。

**最关键的使用教训:并发度决定测的是什么**
- 1024 线程(16SM×64thr):测的是**内存控制器排队**,5 次重跑得 2965/663/5122/2932/2865,**完全不可复现**
- **32 线程(1 CTA×32thr):测的是纯延迟,稳定可复现** ← 要用这个
  - **Orin(Ampere sm_87)= 2472 cycles**(p10-p90 约 10%,10 次迭代 2200-2570)
  - **Thor(Blackwell sm_110)= 1051 cycles**(三次重跑 1060/1062/1085,p10-p90 仅 5%)
  - Thor 的 cp.async 延迟约为 Orin 的一半

**microbench-blackwell 各基准在 Orin(sm_87)可用性:**
- ✅ ldgsts_latency / ldgsts_throughput(`cp.async` 是 sm_80+ 特性)
- ⚠️ sm_l2_distance(cluster 仅用于 GPC 发现,降级后可跑,见 [dgna-r-design](dgna-r-design.md))
- ❌ TMA 系列、dsmem_throughput(需 sm_90+ 硬件单元)
- ❌ umma 系列、cutlass_gemm_mainloop(`tcgen05` 是 sm_100 独有,Thor 也跑不了)

**2026-07-30 完成全套 Jetson 移植(`make bench` 已开箱可用)**

三个可复用脚本(本机 scratchpad + 设备 `/tmp/`):`portable_geom.py`(改 .cu 的几何常量)、`portable_makefiles.py`(改 Makefile:ARCH/NVCC/NCU/指标)、`try_all.sh`(全量构建矩阵+失败归因)。源码备份在设备上 `*.cu.orig` / `Makefile.orig`。

**移植必改的四件事:**
1. **几何常量**:`NUM_SMS=148`、`L2_SIZE=126.5MiB` 写死在 **6 个** .cu 里(tma_throughput / tma2d_throughput / tma2dmcast_throughput / tma2d_latency / ldgsts_lat / ldgsts_tput)→ 全改成 `cudaDeviceProp` 运行时查询。**修正后 Thor 的 TMA bulk 带宽从 109 → 156 GB/s**(148 blocks 挤在 20 个 SM 上会严重压低数字)。
2. **ncu 版本**:Thor 的 `/usr/bin/ncu` 是 **2022.4.1,芯片列表只到 gh100,直接报 "Profiling is not supported on device 0"**。必须用 `/usr/local/cuda/bin/ncu`(→2026.1.0,支持 `gb10b`)。Orin 用 2024.3.1(支持 `ga10b`)。两台 `/usr/local/cuda/bin/ncu` 都是对的版本。
3. **指标**:Jetson 是统一内存 SoC,**所有 `dram__*` 一律返回 `n/a`**。实测可用的:`lts__t_bytes.sum.per_second`(L2)、`l1tex__t_bytes.sum.per_second`(L1)、`lts__t_sectors.sum.per_second`。映射 `dram__bytes*` → `lts__t_bytes*`。
4. **nvcc 不在 PATH**:Thor 非登录 shell 里裸 `nvcc` 找不到,Makefile 要用绝对路径。

另注:`make bench` 里的 `sudo` 需要 TTY,SSH 要加 `-tt`,或先 `echo <pw> | sudo -S -v` 预授权。

**Thor 实测带宽对比(几何修正后,20 blocks):**
| 搬运方式 | L2 带宽 |
|---|---|
| TMA bulk | **156~191 GB/s**(最快) |
| cp.async (ldgsts) | 47~65 GB/s |
| TMA 2D unicast | 75 GB/s |
| TMA 2D multicast | 26 GB/s |
Orin 的 ldgsts 只有 **18.4 GB/s**(约 Thor 的 1/3)。

**另一个上游 bug**:`sm_l2_distance` 的 `fopen("results/...")` 返回 NULL 未检查 → 跑完 5 轮才段错误、数据全丢(Makefile 里有 `mkdir -p results`,不走 Makefile 就崩)。建目录后正常,并独立复现 Thor 无 NUMA(intra-GPC 121.5 vs inter-GPC 127.5,差 6 cycles)。

注意:`AmpereComputing/ampere-pmu-profiler` 是 **Ampere 公司的 ARM 服务器 CPU** 工具,和 NVIDIA Ampere GPU 架构无关,同名不同物。相关:[gpu-test-servers](gpu-test-servers.md)、[jetson-numa-dgna](jetson-numa-dgna.md)。
