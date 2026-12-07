---
name: nccl-extensions-build
description: 在 5090(<5090 主机>)上编译 NVIDIA/nccl-extensions(nccl_ep)的完整踩坑记录与可复用环境
type: project
---

NVIDIA/nccl-extensions = 建立在 NCCL device/host API 上的多 GPU 通信库。两个子项目:`nccl_ep/`(MoE dispatch/combine,LSA+GIN)、`nccl_m2n/`(跨组 tensor reshard,window API)。本质为多卡/多节点设计,单卡只能验证「编译 + init」,真实性能/GIN RDMA 需 8 卡 NVLink+IB 节点。要求 CUDA13+、NCCL2.29+、MPI、Hopper/Blackwell(sm_90+)。

2026-07-27 在 [gpu-test-servers](gpu-test-servers.md) 的 5090(<5090 主机>,sm_120)上验证:NCCL 2.30.7 + libnccl_ep + ep_test/ep_bench 全部编译成功。工作目录 `~/claude_fa_test/nccl-extensions/`。

**踩坑(照 README 会卡住):**
1. 服务器 git 有全局 insteadOf 指向失效镜像 `github.moeyy.xyz`,且 github.com 直连 403。用 `gh-proxy.com` 镜像 clone(codeload.github.com 通)。clone 完记得恢复 git config。
2. `make -C nccl_ep nccl-submodule` 会把 nccl_ep 的 `-include .../nccl_ep/config.h`(尚未生成)泄漏进 NCCL 子编译 → DOCA/GDAKI 那条自定义规则直接 `$(CXXFLAGS)` 先炸。改为直接 `make -C third_party/nccl -j24 src.build NVCC_GENCODE=...`。
3. **libstdc++ 冲突**:conda 的 openmpi 环境带老 libstdc++(GLIBCXX≤3.4.29),NCCL 需要 3.4.30 → link 报 undefined ref。**编译 NCCL/EP 必须用纯系统工具链**(g++-11,系统 libstdc++ 有 3.4.35),PATH 里不要带 conda。默认 `/usr/bin/nvcc` 是 CUDA10.1,必须显式 `/usr/local/cuda-13.2`。
4. 链接 `ep_test`/`ep_bench` 需要 MPI:conda 装 openmpi,但链接会拖进 EFA/libnl/libfabric 的版本化符号(`@libnl_3`/`@EFA_1.3`)→ 需把 conda lib 放进 `LDFLAGS="-L$MPI_HOME/lib -Wl,-rpath,$MPI_HOME/lib"`。
5. `ep_test` 硬性要求 `nRanks∈{2,4,8...}`(np=1 被拒),且 `ep_test.cu:424 cudaSetDevice(localRank)` → 单卡跑 np=2 时 rank1 抢 GPU1。打补丁加 `EP_FORCE_DEVICE` env 让两 rank 共享 GPU0(备份在 ep_test.cu.orig)。
6. 单卡实跑还需显存空闲(context init 就会 OOM);<5090 主机> 常有 vLLM 任务占满 32GB。

编译命令:`make -C nccl_ep MPI=1 NVCC_GENCODE="-gencode=arch=compute_120,code=sm_120"`(5090=sm_120)。产物在 `third_party/nccl/build/{lib,include,test/nccl_ep}`。环境脚本 env_build.sh(纯系统,编 NCCL)/ env_ep.sh(+MPI,编跑 EP)已存在服务器上。

**单卡实跑结论(2026-07-27):** np=2 挤一张卡需 `NCCL_MULTI_RANK_GPU_ENABLE=1`(NCCL 会 WARN 提示)+ `EP_FORCE_DEVICE=0`(我给 ep_test.cu:424 / ep_bench.cu:4612 打的补丁,备份 *.orig)。LL 流程 CreateGroup→Handle→Dispatch→Complete 全通,**`ep_bench --dispatch-only --validate` 的 Dispatch validation = PASSED,EXIT=0**(拿到带宽~2-3GB/s、延迟数字,但单卡同卡多 rank 数字无参考意义)。**LL Combine 的 JIT kernel 跑不了**:`cuFuncSetAttribute` 请求的动态 smem > 5090 的 opt-in 上限(`MaxSharedMemoryPerBlockOptin=99KB`,H100 是 228KB)→ `CUDA_ERROR_INVALID_VALUE` abort。不是 bug,是 kernel 按 Hopper smem 预算设计、5090(GeForce Blackwell,100KB smem/SM)装不下。降 hidden/experts 无效(kernel 名恒为 topk64)。真跑 combine 需 H100/数据中心 Blackwell(B200)。
