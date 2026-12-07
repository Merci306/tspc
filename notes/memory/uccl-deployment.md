---
name: uccl-deployment
description: uccl (GPU 集合通信库) 在 5090/<5090 主机> 与 Jetson Thor/<Thor 主机> 上的部署方式与使用要点
type: project
---

2026-07-16 在两台 GPU 服务器（见 [gpu-test-servers](gpu-test-servers.md)）部署了 uccl 0.1.1（https://github.com/uccl-project/uccl，源码在两台机器的 `~/uccl`，build.sh 在 docker 容器内构建 wheel）。

- **<5090 主机> (5090)**：`bash build.sh cu12 all --install`（PATH 前置 `~/miniforge3/bin`），装到 miniforge py3.13。运行需 `LD_LIBRARY_PATH=$HOME/miniforge3/lib`（系统 Ubuntu 20.04 的 libstdc++ 太旧，缺 GLIBCXX_3.4.29）；`uccl.ep` 需先 `import torch`。已 `sudo apt install libibverbs1 librdmacm1 ibverbs-providers`；已把 <user> 加入 docker 组。
- **<Thor 主机> (Thor)**：`bash build.sh cu13 all --install`，装到系统 py3.12 `~/.local`。容器内 apt 直连 ports.ubuntu.com 不通 → 已给 `~/uccl/docker/Dockerfile.gh` 打补丁换清华 ubuntu-ports 镜像（补丁在 repo 工作区，未提交）。torch 2.9.1+cu130 已在（ep 可用，无需 LD_LIBRARY_PATH）。注意 download.pytorch.org 从该网络极慢，装 torch 相关包时留意。
- 使用 NCCL 插件：`export NCCL_NET_PLUGIN=$(python -c "import uccl; print(uccl.nccl_plugin_path())")`。
- 两台均无 RDMA 网卡（`/sys/class/infiniband` 为空），uccl 的 RDMA 路径跑不了，只有插件/包本身可用。

**Why:** 环境坑多（网络、旧 glibc、代理），重装或升级时按上面命令可直接复现。

**How to apply:** 涉及这两台机器上 uccl / NCCL / 集合通信的任务时，直接用上述路径与环境变量；<5090 主机> 上 git clone GitHub 需先挪走 `~/.gitconfig`（里面有失效的 github.moeyy.xyz insteadOf 代理，git 2.25 不支持 GIT_CONFIG_GLOBAL）。
