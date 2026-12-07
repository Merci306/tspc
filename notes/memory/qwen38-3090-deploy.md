---
name: qwen38-3090-deploy
description: 4×3090 上 Qwen3.8-27B 的部署事实:内网代理、SGLang 而非 vLLM、TP=4 只快 20%
type: project
---

在 **<3090 主机>(4× RTX 3090)** 部署了 Qwen3.8-27B + Open WebUI,经 SSH 隧道用。
Windows 侧脚本 `<本机路径>\qwen-agent\qwen38-3090-{up,down}.ps1`,
文档 `README-3090-qwen38.md`(含 12 条踩坑记录)。服务端控制 `~/qwen38-ctl.sh`。
入口:界面 http://localhost:8080/,API http://localhost:30000/v1,模型名 `qwen3.8-27b-4bit`。

**这台机器出网靠内网代理 `<内网代理地址>`**(配在 `~/.condarc` 和 rootless docker 的
`docker.service.d/proxy.conf`)。裸 curl 不带代理到 pypi/HF/魔搭**全部 timeout** ——
我据此误判过"机器没有外网",别再犯。魔搭下 52G bf16 很快。

**必须用 SGLang,不能用最新 vLLM**:vLLM ≥0.22 的 torch 全是 CUDA 13 编译
(torch 2.11/2.13 依赖 `nvidia-cublas 13.x`),而驱动 570.133.07 只到 CUDA 12.8,
实测 `The NVIDIA driver on your system is too old (found version 12080)`。
**认识 `Qwen3_5ForConditionalGeneration` 的 vLLM 都在 cu13 一侧,配 570 的旧版(0.10.2)
又不认这个架构 —— 两边不重叠。** sglang 0.5.10 + torch 2.9.1+cu128 两个条件都满足。
vLLM 0.27.1 已装在 `envs/vllm_qwen38`,驱动升到 580+ 即可用(未升,需 sudo+重启共享机器)。

**实测:4bit 单卡 34.5 tok/s vs bf16 TP=4 41.2 tok/s —— 四张卡只换 20% 提速。**
因为 GeForce P2P 被禁,TP 每层 all-reduce 走主机内存。单卡效率是 TP=4 的 4.8 倍;
更划算的是 4 卡各跑一个独立实例(~138 tok/s 合计)。我原按 llama.cpp 的按层切分模型
估过 ~17 tok/s,被实测打脸 —— SGLang 是按张量切分,每卡只读 1/4 权重。
相关:[moe-quant-vs-prune-5090](moe-quant-vs-prune-5090.md)、[local-agent-5090](local-agent-5090.md)。

**根盘只有 ~19GB 可用(875G/98%)**,一切必须放 `/data`:模型、conda 环境(用绝对路径 `-p`,
别从变量派生)、以及**所有缓存**(`PIP_CACHE_DIR`/`HF_HOME`/`MODELSCOPE_CACHE`/
`XDG_CACHE_HOME`/`TRITON_CACHE_DIR`/**`TVM_FFI_CACHE_DIR`** —— 最后这个不认 XDG)。
<user> 在根盘只占 34G,清不出空间,810G 大头是别人的文件。

**Ubuntu 20.04 的 g++ 9.4 编不了 SGLang 的 C++20 JIT kernel**(`concepts` 缺失)。
conda 装 gcc/gxx 13 免 sudo 解决,**但必须在 `$ENV/bin` 补 `g++`/`c++` 软链** ——
conda 只给 `x86_64-conda-linux-gnu-g++`,JIT 按 `g++` 找,`CUDAHOSTCXX` 它不认。
另外用绝对路径调 `$ENV/bin/python` 不会把 `$ENV/bin` 加进 PATH,ninja 也会找不到。

**rootless Docker 可用且 GPU 透传 OK**(`no-cgroups = true` 已配,Docker Root Dir 已在
`$DATA/docker-data`),**但容器到不了宿主 loopback** —— `--network host` 和
`host.docker.internal` 实测都 Connection refused(RootlessKit 独立网络命名空间)。
所以 Open WebUI 装在宿主,不放容器。
