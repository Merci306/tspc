---
name: jetson-numa-dgna
description: 用 DGNA 论文方法在 Jetson Thor / Orin 上实测 GPU NUMA 的结论与踩坑(GPU 延迟测量方法学)
type: project
---

2026-07-28 复现 DGNA 论文(arXiv:2607.19922,NUS+港科广,"Dissecting GPU NUMA Architecture")的方法,在 Jetson Thor(<Thor 主机>,sm_110)和 Jetson AGX Orin(<Orin 主机>,sm_87,CUDA 12.6,用户 <user>)上实测。论文本身测了 A100/H100/RTX5090,没测过 Jetson。

**结论:Thor 和 Orin 都是单一 DRAM/L2 分区,无 NUMA。**
- **Thor**:DRAM ~**518 cycles**,20 个 SM 全部落在 504-524(极差 4%),GMM 单峰(k=1 的 BIC 1108 优于 k=2 的 1109,sd=7)。**即使 L2 有 32MB(接近 A100 的 40MB)也没分区**——推翻了「L2 大就会做 NUMA」的直觉。
- **Orin**:稳态 DRAM ~**233-365 cycles**(L2 仅 4MB)。per-SM 中位数看似分散(337~928),但**三次重跑完全不可复现**(同一 SM 得 530/215/700)→ 是运行时噪声,不是架构性 NUMA。
- **RTX 5090**(<5090 主机>,sm_120,**L2 = 96MB**):DRAM ~**600 cycles**,1GB 内 14 个窗口恒定 599-601,18 个采样 SM(共 170)落在 556-601 且**三次重跑完全一致**(SM0=600/600/600,SM169=556/556/557)→ 同样单分区无 NUMA。论文报 922,我们测 600,差异来自方法(我们是 chain walk 稳态,论文是单次访问)。
- 对比论文:A100 385/546、H100 554/728(都有 2 个 NUMA 节点);RTX5090 922 单分区。Jetson 与 5090 同属「单分区」阵营。**L2 大小与是否分区无关**:5090 有 96MB L2、Thor 32MB,都不分区;而 A100 只有 40MB 却分了 2 个节点。真正的分界是**独显多 die/HBM 多 stack(要分区)vs 统一内存 SoC 或单 die 消费卡(不分区)**。
- 注意 numa2.cu 的边界效应:**最后一个窗口的数值偏低**(5090 上 960MB 处得 374 而非 599),因为 chain 的 working set 靠近 buffer 末尾不完整、部分命中 L2。分析时要丢掉最后一个窗口。

**GPU 单次访存延迟测量的方法学坑(重要,以后测 latency 都适用):**
1. `clock64()` 夹一个 `volatile` load **测不出真实延迟**——第二次读时钟会在数据返回前退休,得到恒定的假值(Thor 34/49/84、Orin 57/72)。
2. 手写 PTX 想「制造依赖」也容易失败:`cvt` 结果没进依赖链就等于没写。
3. **正确做法 = pointer chasing**:`i = buf[i]`,每个 slot 存下一个 slot 的下标,地址生成必须等上一次数据返回。延迟 = 总周期/跳数。
4. **self-loop(同地址反复 load)是错的**:只有第一次 miss,后面全 L1 命中,reps 越大越被摊薄(Thor reps=2 得 415,reps=32 得 59)。必须**跨地址 chase 且 working set > L2**。
5. Orin 首次 pass ~940 cycles 是 **TLB/页表冷启动**(GPU 才 45°C,不是热节流),第二遍才是稳态 → 必须先 warm 再测。
6. 论文的 GMM 去噪确实有用,但要看第二个分量的权重和方差:minw<0.15 且 sd 很大 = 尾部噪声,不是真的第二个 NUMA 峰。

代码在本机 scratchpad:`numa2.cu`(chain walk,最终可用版)、`gmm.py`(纯 stdlib 1-D EM + BIC,Jetson 上没 sklearn 也能跑)。相关:[gpu-test-servers](gpu-test-servers.md)、[eagle-cuda-profiling](eagle-cuda-profiling.md)。
