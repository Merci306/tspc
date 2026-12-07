# AI 编程助手记忆(脱敏副本)

这里是 AI 编程助手(Claude Code 和 WorkBuddy)跨会话记下的工作记忆的脱敏副本,共 44 条:做过的项目、用过的机器、得出的结论和踩过的坑。每条是写下时的快照,不是实时状态。按项目整理的交接说明见 [../交接文档.md](../交接文档.md)。

脱敏做了什么:IP、主机名、用户名、本机路径、服务器上带用户名的路径、代理地址、邮箱、人名、会话 ID 都换成了占位符(如 `<5090 主机>`、`<user>`、`~`、`$DATA`)或删掉,公司内部项目整条不公开,一条与工作无关的个人记录也不公开,其他记录里顺带提到的内部模型改成了泛称;技术内容和数字保持原文。

## 机器与环境

- [gpu-test-servers.md](gpu-test-servers.md):5090、Thor、Orin、3090 的连接方式、硬件和环境;5090 裸 nvcc 是 CUDA 10.1,Thor 的时钟属性返回假值,Orin 必须锁频。
- [ref_jetson_hosts_and_report.md](ref_jetson_hosts_and_report.md):Thor/Orin 的访问方式、ORT/nsys/ncu 版本与路径、带宽脚本的位置。
- [a100-7x-server.md](a100-7x-server.md):7×A100:白名单代理挡住 HF 大文件,权重只能从 5090 跨广域推;能跑通的 vLLM 0.11 配方;GPU3 是 PCIe ×8 半宽链路。
- [a800-8x-server.md](a800-8x-server.md):8×A800:跨 NVLink pair 的 P2P 只有 2.7 GB/s;TP4/TP8 挂死疑为 ACS/IOMMU,未验证。
- [workbuddy-MEMORY.md](workbuddy-MEMORY.md):WorkBuddy 的跨项目记忆:4×3090 的配置与推理坑、带宽/TC 峰值/吞吐基线、vLLM 0.17 批量结果、本地 CUDA 判题平台。

## 测量前检查与工作方法

- [thor-gpu-freq-control.md](thor-gpu-freq-control.md):Thor 读频/锁频:cur_freq 是陈旧值,170 档 9 MHz 等差表,min/max 的写入顺序;1575→1107 MHz 实测只慢 1.217×。
- [thor-uvm-holds-78gb.md](thor-uvm-holds-78gb.md):Thor 上 nvidia_uvm 攥着几十 GB 内存且不进 meminfo;`modprobe -r nvidia_uvm` 秒回收,drop_caches 无效。
- [thor-hung-process-timeslice.md](thor-hung-process-timeslice.md):挂死的 tcgen05 进程分时抢 GPU,同一 engine 慢 2.1×;看 gpuclk 的 MHz 发现不了,看 wall 能发现。
- [wan-weight-transfer-traps.md](wan-weight-transfer-traps.md):跨广域推权重:timeout 嵌套准点误杀,限速链路上并发是负收益,判据只能是逐字节比大小。
- [vllm-container-tp-traps.md](vllm-container-tp-traps.md):容器里跑 vLLM 多卡:shm 默认 64MB 让 TP>2 死在 NCCL,spawn 要 main guard,报错都不指真因。
- [vllm-bench-warmup-trap.md](vllm-bench-warmup-trap.md):vLLM 离线 bench:热身不足 decode 低估 12-20 倍,热身过头 prefill 虚高 6 倍,比值要远大于 spread 才可信。
- [pgrep-self-match.md](pgrep-self-match.md):`pgrep -f` 会匹配到自己,until 循环会永久空转;模式加方括号,盯文件不盯进程。
- [remote-long-jobs-nohup.md](remote-long-jobs-nohup.md):超过 5 分钟的远程任务用 nohup setsid 挂后台,再用 `timeout 570 tail --pid` 等完成。
- [language-preference.md](language-preference.md):始终用简体中文回复,禁止韩语;英文术语保留。
## GPU 微架构与 kernel 实测

- [jetson-numa-dgna.md](jetson-numa-dgna.md):用 DGNA 论文方法实测 Thor/Orin 没有 NUMA;GPU 访存延迟的测量方法学(pointer chasing、首遍必弃)。
- [dgna-r-design.md](dgna-r-design.md):改进版 NUMA 探测 DGNA-R(噪声基线 + first-touch 翻转 + 漂移检测),5090/Thor/Orin 统一判定无 NUMA。
- [ldgsts-portable-bench.md](ldgsts-portable-bench.md):microbench-blackwell 移植到 Orin/Thor;cp.async 纯延迟 Thor 1051 / Orin 2472 cycles。
- [sol-latency-probe.md](sol-latency-probe.md):复现 SoL 延迟分解,单个 `__threadfence()` 高估 L2 RTT 1.4-1.6 倍。
- [tc-peak-measurement.md](tc-peak-measurement.md):mma.sync TC 峰值基准的五个陷阱;Thor 实达超过 mma.sync 峰值,说明测错了管道。
- [fa-fp4-runs-on-thor.md](fa-fp4-runs-on-thor.md):flash-attention-fp4 声称只支持 B200,打三处白名单补丁后在 Thor 跑通;Thor 上 MXFP8 更快更准。
- [thor-sm-to-sm-dsmem.md](thor-sm-to-sm-dsmem.md):Thor cluster DSMEM:183 cycles 延迟与 cluster 大小无关,聚合带宽线性涨到 153 GB/s。
- [tcgen05-sync-granularity.md](tcgen05-sync-granularity.md):tcgen05 各指令的执行粒度;Thor 上 ODP 预填充 kernel 优化到 46.1 TFLOPS。
- [cuda132-get-int-b2-miscompile.md](cuda132-get-int-b2-miscompile.md):CUDA 13.2 误编译 llama.cpp 的 get_int_b2,IQ 量化在 GPU 上出乱码;一行 `__byte_perm` 修复。
- [5090-fp4-mma-reality.md](5090-fp4-mma-reality.md):5090(sm_120a)有 FP4 mma.sync,但吞吐等于 FP8、没有 block_scale、cuBLASLt 不暴露。
- [cutlass-cross-precision-infeasible.md](cutlass-cross-precision-infeasible.md):单 CUTLASS kernel 跨精度 work stealing 不可行(TiledMma 是编译期模板),采用双流方案。
- [megakernel-vs-pdl.md](megakernel-vs-pdl.md):知乎实测拆解:Multistream+PDL 吃到 MegaKernel 九成收益,自研 MegaKernel 反而更慢。
- [project_jetson_ddr_bandwidth.md](project_jetson_ddr_bandwidth.md):Thor/Orin DRAM 带宽实测与工具坑:tegrastats 要跑 ≥8 s,Thor 上 nsys 的 DRAM 指标被丢弃。

## 推理、量化与模型部署

- [eagle-cuda-profiling.md](eagle-cuda-profiling.md):EAGLE-7B 草稿头 CUDA 实现与 5090/Thor profiling:小 S 是访存瓶颈,权重量化是最大杠杆。
- [project_eagle3_arch.md](project_eagle3_arch.md):EAGLE3-LLaMA3.1-8B 结构确认(hook 层、RoPE theta=10000);5090 实测 1.57×。
- [nvfp4-quant-pitfalls.md](nvfp4-quant-pitfalls.md):NVFP4 激活量化的两个 1-ULP 陷阱(Triton 除法、E2M1 平局取偶)和逐字节验证方法。
- [int8-beats-fp4-e2e.md](int8-beats-fp4-e2e.md):int8 端到端反超 FP4,赢在封装薄而不是 kernel 快;CuTeDSL kernel 进不了 CUDA Graph。
- [moe-int8-fails.md](moe-int8-fails.md):MoE 上逐 expert 一次调用全输;indexed grouped GEMV 吃到 80% 带宽,比 grouped_mm 快 37×。
- [moe-routing-amplifies.md](moe-routing-amplifies.md):MoE 离散路由把 1e-2 的数值差放大成不同文本;对拍基准要用同一套算法。
- [moe-suits-thor.md](moe-suits-thor.md):MoE 拿访存换 kernel 数:Thor 上 30B-A3B 比 8B 稠密快 1.62×,5090 略亏。
- [qwen36-porting-facts.md](qwen36-porting-facts.md):Qwen3.6-35B-A3B 移植事实:RMSNorm 是 (1+w)、attn gate 按 head 交错、mRoPE 纯文本是恒等;int8 装不进 5090。
- [qwen38-cute-llm.md](qwen38-cute-llm.md):Qwen3.8-27B 是 qwen3_5 dense 变体;Thor 上 int8 7.6 tok/s,同精度比 vLLM 慢 1.8×。
- [qwen38-3090-deploy.md](qwen38-3090-deploy.md):4×3090 部署 Qwen3.8-27B:必须用 SGLang,TP=4 只比单卡快 20%,出网要走内网代理。
- [local-agent-5090.md](local-agent-5090.md):5090 上的离线编码 agent(OpenClaw + Ollama):入口、实测吞吐,"卡"的真因是换模型重载。
- [moe-quant-vs-prune-5090.md](moe-quant-vs-prune-5090.md):5090 上 80B MoE:MXFP4 比 Q4_K_M 更慢,剪专家到 40B 进显存提速 7.7 倍。
- [tp-pays-only-at-bandwidth-wall.md](tp-pays-only-at-bandwidth-wall.md):A100 上 36 格 TP 网格:多卡几乎总亏,只在单卡撞带宽墙时才赚;换 NVLink 结论不变。

## 通信库

- [uccl-deployment.md](uccl-deployment.md):uccl 0.1.1 在 5090 和 Thor 上的部署;两台都没有 RDMA 网卡,只有 NCCL 插件和包本身能用。
- [nccl-extensions-build.md](nccl-extensions-build.md):在 5090 上编译 nccl-extensions(nccl_ep)的踩坑记录;单卡 dispatch 校验通过,combine 受 smem 上限所限跑不了。

## 编译器与模拟器

- [tspc-groq-compiler.md](tspc-groq-compiler.md):本仓库 tspc(Groq 式 TSP 模拟器 + xDSL 编译器)的位置、运行方式、环境坑与各轮结论。
- [groq-isca22-scaleout.md](groq-isca22-scaleout.md):Groq ISCA'22 多芯片论文的链路实测参数(有效约 12.2 GB/s、722 ns/跳);tspc 默认值偏乐观。
