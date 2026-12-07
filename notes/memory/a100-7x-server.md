---
name: a100-7x-server
description: "7×A100 服务器(<A100 主机>)的接入方式、代理、GPU3 半宽链路,以及能跑通的 vLLM 配方"
type: reference
---

**<A100 主机>**(主机名 `<A100 主机名>`,用户 `<user>`)= **7× A100 80GB PCIe**,
sm_80,合计 **560 GB** 显存;2× Xeon 8368(152 线程,2 NUMA),**1007 GiB** 内存,Ubuntu 20.04,
驱动 **535.161.08**。本机 `nvcc` 是 9.1(2017 年的,别用)。数据放 `$DATA/`(5.2T 盘)。

**出网只能靠代理 `<代理地址>`** —— 这是最大的坑。宿主机裸 shell 到 pypi/HF **DNS 都解析不了**,
但**代理被烤进了 docker 镜像的环境变量**(`HTTP_PROXY`/`HTTPS_PROXY`),所以容器里自动能连网。
宿主机 `export http_proxy=<代理地址>` 后也能用。我一开始只查了 `~/.condarc`、`/etc/apt`
和网关端口,漏了「进容器看 env」这一步,误判成「机器没有外网」—— 和 [qwen38-3090-deploy](qwen38-3090-deploy.md) 同一个坑。

代理是**白名单**制:hf-mirror.com / pypi.tuna / download.pytorch.org / mirrors.ustc 通;
**huggingface.co、modelscope.cn、github.com、`cas-bridge.xethub.hf.co` 全封**。
**最后这个是致命的**:hf-mirror 的元数据能拿,但所有大文件都 302 跳到 xethub CDN,
所以**小文件(config/tokenizer)能下,4GB 的 shard 一个都过不去**;`HF_HUB_DISABLE_XET=1` 无效
(重定向是服务端发的)。判据:`curl` 返回 **403 = 代理放行**(服务器拒绝裸路径),**000 = 代理拦截**。

**从 5090 中转可行但慢**:<A100 主机> 到 <5090 主机> 实测 **355 ms RTT**(0% 丢包),两台所在网段
之间是广域链路,QoS 限速约 **1.9 MB/s**。**2026-09-17 实测单流 1.80 MB/s,
并发几乎无增益** —— 早先记的「单流 73 kB/s、8 流 674 kB/s」是压测触发限速后的值,不是常态。
**别加并发**:4 路让每个文件只拿 1/4 带宽,大 shard 反而永远传不完,见 [wan-weight-transfer-traps](wan-weight-transfer-traps.md)。
我压测 32 并发流触发了中间设备限速,**把 <A100 主机> 的 IP 封了**(<A100 主机>→5090 的 22 端口 refused,
我本机连 5090 仍正常)。别再压测那条路。

**能跑通的 vLLM 配方**(三个坑是连环的,每修一个冒出下一个):
底座用 `<内部镜像 A>`(torch 2.10.0+cu128,实测 258 TFLOPS bf16 = A100 峰值 83%),
`pip install --target $DATA/pylibs`,跑时 `-e PYTHONPATH=/w/pylibs`:
`vllm==0.11.0` + `transformers==4.57.1` + `numpy==2.2.6`(vLLM 自带的 torch 2.8.0+cu128 能用)。
1. **`<内部镜像 B>` 镜像自带 vLLM 0.11 但跑不了** —— 塞了 **570.124.06** 的 compat `libcuda`,
   比宿主 535 还新,forward-compat 不允许,报 `Error 304`。必须用 `<内部镜像 A>` 底座自己装。
2. pip 装 vLLM 会把 transformers 拉到 5.17,而 vLLM 0.11 用 4.x API(`all_special_tokens_extended` 5.x 删了)。
3. 降级 transformers 又把 numpy 顶到 2.5,而 **numba 只吃 ≤2.2**。
清华源上 **SGLang 最高只到 0.5.9**(报告用的 0.5.10.post1 拿不到),所以这台只能 vLLM。

**GPU3 跑在 PCIe 4.0 ×8,其余六张 ×16**(`pcie.link.width.current` 查)。
但 `nvidia-smi topo -m` 把它和别人一样标成 `PIX` —— **拓扑标签不等于实测带宽**,
和(一条未公开的记录)里「PIX ≠ P2P」是同一类教训。P2P 拷贝三档:
同 switch **25 GB/s**、含 GPU3 **13**、跨 NUMA **11.3**。
**反直觉:TP=4 该用 `0,1,2,3`(带瘸腿 GPU3,busbw 11.14)而不是换 GPU4(跨 NUMA,只有 8.80)** ——
跨 NUMA 的代价比半宽链路更大。

GPU 0/5/6 常被同事占着(各 60-80 GB),空闲的通常是 1/2/3/4。`/home` 是 NFS(读 ~50 MB/s,
加载 19GB 模型要 6 分钟),**先 `cp` 到 `/data` 本地盘**(1.9 GB/s,15 秒)再跑。
共享存储上**只有一个 LLM**:`<共享存储>/qwen--Qwen2.5-32B-Instruct-AWQ`(19 GB,
AWQ W4A16 g128,5 shard 完整),其余 `<共享数据目录>` 下全是自动驾驶数据集。

**`$DATA/models/` 下已落地**(2026-09-17,逐字节校验):`mimo-7b-rl`(15 GB)、
`qwen2.5-32b-awq`(19 GB,NFS 拷来的,§2 网格用的就是它)、`qwen3-30b-a3b-gptq`(16 GB,MoE)。
`llama3.3-70b-awq` 传输中,`qwen3-235b-gptq-int4`(116 GB)排队。
⚠ `qwen2.5-32b-int4/` **属主是 root**(容器内 hf download 建的),宿主机账号写不进去,
rsync 报 `Permission denied` —— 要传 GPTQ 版得换个目录名。
实测数据见 `<本机目录>\A100_vs_3090_对照_2026-09-16.md`。
