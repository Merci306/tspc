---
name: a800-8x-server
description: "8×A800 PCIe(<A800 主机>)的拓扑、测评报告位置,以及 TP4/TP8 挂死的归因尚未证实"
type: reference
---

**<A800 主机>**,用户 `<user>`,**只能用密码登录**(本机 ed25519 key 被拒,BatchMode 进不去)。
8× A800 80GB PCIe,驱动 580.126.09,Ubuntu 22.04,kernel 6.8。NVLink 只在 (0,1)/(2,3)/(4,5)/(6,7)
两两成对(NV8,实测 185 GB/s);**GPU4 跑在 Gen4 ×8**。vLLM 环境 `$DATA/envs/vllm`(0.11.0),
SGLang 环境 `$DATA/envs/sgl`(0.5.10.post1),缺的 nvcc 已从 TRT 25.01 镜像解出到 `$DATA/cuda-12.8/`。

测评报告:`<本机目录>\a800_benchmark_report.md`(09-29,中英两版)。
单卡吞吐与 [a100-7x-server](a100-7x-server.md) 相差 1-3%(同一颗 GA100),数据可信。

**跨 pair 的 P2P 拷贝只有 2.7 GB/s,且 PIX 对与 SYS 对完全相同** —— 与拓扑无关的均匀瓶颈,
物理上说不通(A100 那台 PCIe 同 switch 是 25 GB/s)。报告把 TP4/TP8/EP4 挂死归为「拓扑限制」,
但 MiMo TP8 有一格跑通且达到 TP2 的 89%,与「跨 pair 不可用」矛盾。
**我的假设(2026-10-15,未验证)**:PCIe switch 上 ACS 或 IOMMU 把 P2P 绕进 root complex。
待验证:`nvidia-smi topo -p2p r`、`lspci -vvv | grep ACSCtl`,以及用 `NCCL_P2P_LEVEL=NVL` 重跑 4-7 探针。
另:Qwen3-30B-A3B GPTQ 在 TP4/TP8 本来就会因 size_k 对齐失败,见 [vllm-container-tp-traps](vllm-container-tp-traps.md),与 NCCL 无关。
