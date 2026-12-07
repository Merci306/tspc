---
name: sol-latency-probe
description: "复现 arXiv:2607.16100 的 SoL 延迟分解,实测证明 __threadfence() 高估 L2 RTT 约 1.4-1.6 倍"
type: project
---

2026-08-11 复现论文 **arXiv:2607.16100《Every μs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives》**(ETH 的研究组 × NVIDIA,含一位 NCCL 作者;代码 github.com/ss16118/low-latency-nccl)的 SoL 测量方法,在 5090/Thor/Orin 上实测。

论文定义 `L_SoL = 2·L_L2RTT + L_remote_store`,GB200 上测得 0.306 / 0.792 → SoL = 1.404 μs,并声称其 kernel 距此下界仅 7%。**`L_L2RTT` 是用单个 `__threadfence()` 的延迟来近似的**(理由:该指令强制 SM 等未决访存落 L2)。

**核心发现:这个近似系统性高估 1.38–1.61 倍。** 三台机器一致。代码在本机 scratchpad `sol_probe.cu` + `clk_calib.cu`,设备上 `/tmp/sol_probe`。

| 设备 | 架构 | L2 | 校准频率 | store+fence(论文口径) | L2 chase(真 RTT) | 高估 | 跨SM单向 |
|---|---|---|---|---|---|---|---|
| RTX 5090 | sm_120 | 96MB | 2.553 GHz | 541 cyc = 0.212 μs | 350 cyc = 0.137 μs | 1.55× | 976 cyc = 0.382 μs |
| Thor | sm_110 | 32MB | 1.575 GHz | 400 cyc = 0.254 μs | 248 cyc = 0.158 μs | 1.61× | 756 cyc = 0.480 μs |
| Orin(锁频) | sm_87 | 4MB | 1.300 GHz | 271 cyc = 0.209 μs | 196 cyc = 0.151 μs | 1.38× | 507 cyc = 0.390 μs |
| RTX 3090 | sm_86 | 6MB | 1.980 GHz | 340 cyc = 0.172 μs | 252 cyc = 0.127 μs | 1.35× | 867 cyc = 0.438 μs |

**四条结论:**
1. **L2 命中 RTT 近似是架构常数 ~0.13–0.16 μs**,跨 Ampere(sm_86/87)→Blackwell(sm_110/120) 四种芯片、L2 容量差 24 倍(4MB vs 96MB)几乎不变。
2. 高估的根因是 **fence 自身开销**:无未决 store 时空跑一个 `__threadfence()` 仍要 180–300 cyc(5090 300 / Thor 282 / 3090 218 / Orin 180),这部分是流水线排空,与访存无关。而 `store only` 只要 23–29 cyc(store 是 fire-and-forget,印证论文"最后一次 store 不计入 SoL"的假设)。
3. **推论(外推,未在 GB200 上验证)**:若 GB200 同比例高估 1.5×,则真实 `L_L2RTT` ≈ 0.20 μs、真实 SoL ≈ **1.20 μs** 而非 1.404;论文实测值 ≈1.50 μs,距真实下界约 **25%** 而非其声称的 7%。即论文低估了自己离硬件极限的距离。
4. **跨卡没有想象中那么贵**:5090 卡内跨 SM 单向可见 0.382 μs,而论文跨 NVLink 到另一块卡 0.792 μs,只有 **2.07 倍**。说明 barrier 的成本主要来自"跨 SM 经 L2(PoC)的可见性同步"本身,而非"跨卡"。Orin 卡内跨 SM RTT 0.78 μs 已经和论文 GB200 上 2-GPU NCCL barrier(0.85 μs)同量级。

**`L_remote_store` 至今没测成**:5090/Thor/Orin 都是单卡;4×3090(<3090 主机>)虽有 4 卡,但 **GeForce PCIe P2P 被驱动禁用(canAccessPeer 全 0)**,退化到 mapped pinned host memory 的跨卡往返是 **2.60 μs**(单向 ~1.30 μs,约为论文 NVLink 单向 0.792 μs 的 1.64×,但语义不同:经主机 DRAM 而非 peer L2)。**要真正测这一项需要 NVLink 桥或数据中心卡。**

**顺带的实践结论**:论文那套 LL/sentinel/双缓冲全部依赖 **peer 可直写显存**,所以在无 P2P 的消费卡集群(如这台 4×3090)上根本无法落地,只能走 host staging 或 NCCL 的 PCIe 路径 —— 打算在 3090 上复现论文 kernel 会直接撞墙。

**其他限制**:跨 SM 实验取到的都是相邻 SM(0↔1 / 0↔2),未覆盖跨 GPC 的更远距离(5090 有 170 个 SM,跨 GPC 惩罚未知)。

方法学沿用 [jetson-numa-dgna](jetson-numa-dgna.md) 的教训(低并发测纯延迟、pointer chasing 造依赖、必须 warm-up),踩到的时钟/编译器坑记在 [gpu-test-servers](gpu-test-servers.md)。
