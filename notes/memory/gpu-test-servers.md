---
name: gpu-test-servers
description: 用户的两台 GPU 测试服务器(5090 + Jetson Thor)的连接方式与环境
type: reference
---

用户有两台可 SSH 的 GPU 服务器,用户名 `<user>`(SSH 端口 22 开放,支持密码登录)。本机无 sshpass,用 OpenSSH 的 `SSH_ASKPASS`+`SSH_ASKPASS_REQUIRE=force` 无交互喂密码(密码只走环境变量不落盘)。

- **<5090 主机>** = RTX 5090:x86_64,170 SM,sm_120(Blackwell),32GB GDDR7 ~1792 GB/s,100MB L2,100KB smem/SM,~210 TFLOPS fp16 TC。CUDA 有 12.8 和 13.2(`/usr/local/cuda-13.2/bin/nvcc`),cuBLAS 12.8.3 与 13.3.0.5。装了 Miniforge(`~/miniforge3`,python 3.13)+ **PyTorch 2.11.0+cu128**(识别 sm_120)。系统 python 是 3.8(装不了新 torch)。
- **<Thor 主机>** = NVIDIA Jetson Thor:aarch64,20 SM,sm_110(Blackwell),统一 LPDDR5X 123GB,实测 232 GB/s,32MB L2,**228KB smem/SM**,fp16 TC 峰值 ~130 TFLOPS(cuBLAS 实测反推)。CUDA 13.2,cuBLAS 13.3.0.5。**PyTorch 2.9.1+cu130** 已装在 `~/.local`(系统 python 3.12,`torch.cuda` 正常识别 Thor)。

- **<Orin 主机>** = NVIDIA Jetson AGX Orin:aarch64,16 SM,sm_87(Ampere),4MB L2,CUDA 12.6,用户 `<user>`。主机名 `<Orin 主机名>`(另两台是 `<主机名 1>`/`<主机名 2>`)。
- **<3090 主机>** = **4× RTX 3090**(注意:**不同网段**,用户名也不同 —— `<user>`)。主机名 `<3090 主机名>`,x86_64,每卡 82 SM,sm_86(Ampere),6MB L2,驱动 570.133.07。CUDA 最高 **12.8**(`/usr/local/cuda-12.8/bin/nvcc`,另有 11.3/11.8/12.1)。**数据放 `$DATA/`**(7.3T 盘,5.2T 可用)。
  - 拓扑无 NVLink 桥:GPU0↔1 与 GPU2↔3 是 `PIX`(单 PCIe switch),跨组是 `NODE`(跨 host bridge)。
  - **`cudaDeviceCanAccessPeer` 四卡两两全 0** —— GeForce 卡的 PCIe P2P 被驱动禁用(产品分级,与 IOMMU 无关;该机 IOMMU 开着、`DmaRemapPeerMmio: 1`)。**任何需要 peer 直写显存的方案(NCCL 对称内存、NVSHMEM、论文的 LL push 模式)在这台上都跑不了**,只能走 host staging。经 mapped pinned host memory 的跨卡往返实测 **5148 cyc = 2.60 μs**。

**三个必须避开的坑(2026-08-11 实测):**
1. **5090 上裸 `nvcc` 是 CUDA 10.1**(`/usr/bin/nvcc`,2019 年的,不认 sm_120)。必须显式用 `/usr/local/cuda-13.2/bin/nvcc`。该机装了 11.3/12.8/12.9/13.0/13.2 五个版本。
2. **Thor 的 `cudaDevAttrClockRate` 返回假值** 1048576 KHz(= 2^20,占位值),**实测 1.5750 GHz**(差 1.5 倍)。`memoryClockRate` 返回 0。凡是 cycle→ns 换算都必须先自校准:跑 ~100ms 的依赖链 kernel,内部 `clock64()` 计 cycle、外部 `cudaEvent` 计墙钟,相除得真实频率。5090 报 2.467 实测 2.553 GHz(偏差 3.5%),Orin 报 1.300 实测 1.3003(准)。
3. **Orin 默认 DVFS 抖动 2 倍**(同一 kernel 实测 1.299/0.610/0.631/1.267/1.300 GHz),必须 `echo <pw> | sudo -S -p "" jetson_clocks` 锁频。锁频不只让 ns 可信,还把跨 SM 延迟测量本身改善了 15%(597→507 cyc)。SSH 跑 sudo 要加 `-tt`。

工作目录约定:`~/claude_fa_test/`。用 `LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64` 切 cuBLAS 版本。CUDA 13 移除了 `cudaDeviceProp::clockRate`/`memoryClockRate`(改用 `cudaDeviceGetAttribute`,但见上面第 2 条:attribute 也可能是假值)和 `demo_suite`(deviceQuery/bandwidthTest)。EAGLE profiling 交付物在本机 `<本机目录>/GPU资料/eagle_*`。相关工作见 [eagle-cuda-profiling](eagle-cuda-profiling.md)。
