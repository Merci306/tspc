---
name: workbuddy-MEMORY
description: "WorkBuddy 的跨项目长期记忆:GPU 服务器清单、4×3090 的配置与推理坑、SSH 长任务做法、实测基线与硬件峰值、本地 CUDA 练习平台、vLLM 0.17 批量测量"
type: reference
---

# 长期记忆(跨项目)

## GPU 服务器清单

用户有多台 GPU 服务器,从 Windows 主机经 SSH 连接。Git Bash 下用
`SSH_ASKPASS` + `SSH_ASKPASS_REQUIRE=force` + `DISPLAY=:0` 无交互喂密码。

| 主机 | IP | 配置 / 用途 | 用户 |
|---|---|---|---|
| `<3090 主机名>` | <3090 主机> | **4×RTX 3090** 24GB(sm_86)— 大模型推理测评主力机 | `<user>` |
| — | <5090 主机> | RTX 5090 32GB(sm_120) | `<user>` |
| — | <Thor 主机> | Jetson Thor(sm_110a) | `<user>` |
| — | <Orin 主机> | Jetson Orin(sm_87) | `<user>` |

## 4×3090 服务器(<3090 主机>)关键配置

- 主机名 `<3090 主机名>`,驱动 570.133.07,磁盘 `/data` 约 4.8T 可用
- **拓扑**:GPU0↔1 = PIX(同 switch),GPU2↔3 = PIX,跨对 = NODE(穿 host bridge)
- **GeForce 卡 PCIe P2P 被驱动按产品分级禁用** → 所有跨卡流量走 GPU→主机内存→GPU。
  任何需要 peer 直写显存的方案(NCCL 对称内存、NVSHMEM、持久 kernel LL push)在这台上跑不了
- conda 根目录 `$DATA/anaconda3`;脚本与数据都在 `$DATA/`
- 环境:`sglang_bench`(sglang 0.5.10.post1)、`vllm_bench`(vllm 0.10.2)、
  `vllm_qwen38`(vllm 0.27.1)
- 已下载模型:Qwen2.5-32B-Instruct、Qwen2.5-7B-Instruct、Qwen3.8-27B、
  Qwen3.8-27B-W4A16-GPTQ、Qwen3-VL-2B/8B-Instruct
- 现成脚本:`bench_sglang.py`(测 OpenAI 端点 prefill/decode)、`batch_test.sh`、
  `candidates.txt`(已查证体积/总参的候选清单)

## 在这台上跑推理的已知坑

- **FlashInfer JIT 报 `FileNotFoundError: 'ninja'`**:用绝对路径调 python 时该 env 的
  `bin/` 不会进入子进程 PATH,所以 `subprocess` 找 ninja 失败(即使 env 里有 ninja
  且直接调用正常)。修复:
  `export PATH=$DATA/anaconda3/envs/<env>/bin:$PATH` 并改用 `python -m ...`。
  实测确认 2026-09-01(`sglang_bench` 内 ninja 1.13.0 存在,仅不在 PATH)。
  这是 `~/.claude/skills/ollama-gpu-profile/SKILL.md` 里已记录问题的复现。
- **PCIe link gen 空闲降频**:空闲时全卡报 Gen1,传输中才升 Gen3。必须传输中采样,
  拿空闲读数会把 Gen1 当硬约束写进分析。
- **"TP rank 0 could finish the model loading, but there are other ranks..." 是误导性错误**
  (2026-09-01 实锤):真实原因几乎总是**另一个 rank 崩溃**,不是超时也不是慢。
  排查时必须去看各 rank 的完整 traceback,别加 dist-timeout。
- **sglang 0.5.10 MoE-GPTQ TP>1 加载 bug**:fused_moe_triton/layer.py `_load_w2` 对
  GPTQ 打包 qweight 做 TP 切分时越界(`start(4)+length(4) exceeds dimension size(4)`,
  没算 pack factor)。MoE-GPTQ 权重在这版上 **TP>1 必崩**;`--ep-size` 走 EP 加载可绕过加载,
  但随后撞 marlin 断言(scale 硬编码 fp16 vs bf16 激活),强制 fp16 又撞 DeltaNet triton
  kernel 硬编码 bf16 初始状态 → 35B(带 DeltaNet 混合注意力)在此版本是死结,需升级引擎。
- **vllm_qwen38 环境(0.27.1)在本机跑不了**:torch 按 CUDA 13 编译,驱动 570 只到 12.8
  ("NVIDIA driver too old, found 12080")。要用新 vLLM 需重装 cu128 版。
  另:该 env 缺 libstdc++ ABI,须 `LD_PRELOAD=$E/lib/libstdc++.so.6`;
  V1 多进程要 `VLLM_WORKER_MULTIPROC_METHOD=spawn`(脚本需 `if __name__=="__main__"`)。
- **Qwen3-30B-A3B-GPTQ 已跑通**(tp_models/,16G):TP=1 单卡 + `--dtype float16` →
  decode **173.6 tok/s**、prefill 4243 tok/s(b=1 ISL=128,Graph 开),比 dense 27B 快 3.8×。
  Qwen3.5-35B-A3B-GPTQ 的 fp16 转换版在 `tp_models/qwen3.5-35b-a3b-gptq-fp16/`(待新引擎)。
- 孤立 all-reduce 延迟 ≠ 流水线边际成本:引擎开 CUDA Graph 后边际成本远低于孤立值
  (实测 4×3090:孤立 110 µs × 128 次推出 14 ms,但 TP=4 实测 decode 41 tok/s vs
  TP=1 零通信 38 tok/s,说明 14 ms 只是上界)。报告时必须标明是哪种。

## SSH 上跑长任务的做法

这台机器只能 SSH 到达(本机无 GPU),**SSH 断连会杀掉前台进程**。
防断连工具已确认齐全:`tmux 3.0a`、`screen`、`nohup`、`rsync` 均在 `/usr/bin`。

- 短任务(<1–2 分钟,如 `bench_one_batch` 冒烟):直接 `ssh -n ... 'cmd'` 即可。
- 长任务(批量测模型、下载权重、起 serve 跑 `bench_sglang.py`):
  用 `tmux new -d -s <name> 'cmd > log 2>&1'`,之后 `ssh` 轮询 `tmux ls` / `tail log`
  判断完成,别让任务挂在 SSH 会话上。
- 取回结果用 `scp` / `rsync`。

## 实测基线(2026-09-01,单卡 3090)

- Qwen2.5-7B-Instruct / sglang 0.5.10 / TP=1 / b=1 / ISL=128 / OSL=32:
  prefill ~3863 tok/s,decode 中位 **45.44 tok/s**

## 实测硬件峰值(2026-09-01,4×3090 单卡口径)

- **HBM 带宽**(自写 float4 kernel,512MB≫6MB L2,7 次取中位,4 卡一致 ±0.3%):
  read **915.8 GB/s**(97.8% of 936 标称)、write 866(92.6%)、copy 851(91%)。
  → roofline 用 936 标称做分母合理;可达上限 ~916。
- **Tensor Core 峰值**(gpu-tensorcore-peak tc_peak.cu,--arch sm_86,最优 NACC=2):
  bf16/fp16 **82.6 TFLOPS**、int8 **310.5 TOPS**、fp32 FFMA 38.4(276 FLOP/SM/clk=108% 规格,自检过)。
  ⚠️ 3090 官方 35.6 TFLOPS 是 **FP32 CUDA core** 标称,不是 TC 值;算力 roofline 分母应用 82.6。
- **真实负载利用率**(Qwen2.5-7B bf16 单卡,吞吐口径=字节×tok/s 反推):
  decode b=1:45.4×15.2GB ≈ **691 GB/s ≈ 75%** 实测峰值带宽(带宽受限);
  6.2K ctx 流式 decode ≈ 610 GB/s ≈ 67%;prefill ISL=128:3863×15.2GFLOP ≈ **58.7 TFLOPS ≈ 71%** bf16 峰值(算力受限)。
- **流式归约(float32 sum)实达带宽**(2026-09-02 实测,1 GiB 输入,两趟归约):
  3090 **846 GB/s**(≈92% 实测峰值 916)、5090 **1570 GB/s**(≈88% 标称 1792)。
  → 内存受限 kernel 的合理上限就是 ~90%,明显低于此说明访存没打满(未向量化/grid 太小/多余 pass)。
- **nvidia-smi utilization 口径陷阱**:utilization.gpu/memory 是"时间占比"不是"吞吐占比"
  (实测 SM busy 93%、Mem busy 57.8%,与真实带宽利用率 75% 对不上)。吞吐利用率必须反推。
- 工具:`3090-llm-feasibility\bw_peak.cu`(带宽)、`util_profile.sh`(serve+采样),
  服务器 $DATA/ 同名文件;tc_peak 用 `~/.claude/skills/gpu-tensorcore-peak/scripts/`。

## SSH 认证与 nvcc 补充(2026-09-01 实测)

- **5090(<5090 主机>)与 3090(<3090 主机>)已配密钥认证**:`~/.ssh/id_ed25519` 直连无需密码。
- **Thor(<Thor 主机>)与 Orin(<Orin 主机>)是 `<user>` 用户密码登录**。
- 各台 nvcc / 架构:
  | 设备 | arch | nvcc 路径(版本) | 备注 |
  |---|---|---|---|
  | 5090 | sm_120 | `/usr/local/cuda/bin/nvcc`(13.2) | `/usr/bin/nvcc` 是 10.1 旧 wrapper,勿用 |
  | 3090 | sm_86 | `/usr/local/cuda/bin/nvcc`(12.8) | 不在默认 PATH |
  | Thor | sm_110a | `/usr/local/cuda/bin/nvcc`(13.2) | torch 2.9.1+cu130、triton 3.5.1 |
  | Orin | sm_87 | `/usr/local/cuda/bin/nvcc`(12.6) | hostname=`<Orin 主机名>`,无 torch/triton |
- **Thor 上跑 triton 必须 `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`**:triton 自带 ptxas 不认识 sm_110a。
- triton `tl.dot` 默认 tf32,精度不足时加 `input_precision="ieee"` 强制 fp32。

## 项目:本地 CUDA 练习平台(2026-09-01)

在 `2026-09-01-17-43-09\cuda-platform\` 搭了 LeetGPU 风格本地判题平台(FastAPI + paramiko + Monaco),
浏览器写 CUDA/Triton/PyTorch,SSH 到上述 4 台设备真实编译运行判题计时。
- 启动:`python -m uvicorn server:app --host 127.0.0.1 --port 8000`(venv 用 .workbuddy/binaries/python/envs/default)
- 题库生成:`python problems_def.py`(56 题目录,已实现 25 CUDA + 13 triton + 13 torch)
- 判题约定:harness stdout 输出 `===RESULT_JSON===...===END_RESULT_JSON===`,后端据此解析 passed/tests/time_ms。

## 新引擎环境(vllm_new_venv,2026-09-01,跑通 35B MoE)

- 路径 `$DATA/vllm_new_venv`:**vllm 0.17.0 + torch 2.10.0+cu128 + transformers 5.16.1**。
  由 sglang_bench 的 python 3.12 `-m venv` 建,干净无 libstdc++ 问题。
- 安装教训:
  - PyPI 上 **sglang 止步 0.5.10.post1**,0.5.15 不存在于该源。
  - PyPI 上 **vllm 0.17+ 只有 sdist**(metadata 带 `+cu128` 不匹配);0.16.0 / 0.17.0 有默认
    wheel(cu128,装出 torch 2.9.1 / 2.10.0+cu128,驱动 570 可用)。0.20+ 的 wheel 在
    `wheels.vllm.ai`(S3 桶,目录索引受限,难直接 pip 用)。清华镜像直连不可达(网络策略)。
  - **qwen3_5_moe 需要 vllm≥0.17**(0.16 的 registry 没有该 arch)+ transformers≥5(4.57.6 不认识)。
    vllm pin transformers<5,但**强制装 5.16.1 实测可用**(QuantTrio 亦如此)。
- **Qwen3.5-35B-A3B-GPTQ 跑通**(tp_models/,23G 原始版):TP=2 + EP=2 +
  `disable_custom_all_reduce=True`,加载 23s / 10.6GiB 每卡,KV 池 206K tokens。
  吞吐:**bs=1 单流 ~6.4 tok/s(EP host-bounce 通信税,慢);bs=16 聚合 ~221 tok/s**。
  运行 env:`VLLM_WORKER_MULTIPROC_METHOD=spawn`(脚本需 `__main__` 保护)、
  `NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1`。

## vLLM 0.17 批量测量结果(2026-09-02,统一 bs1/8/16 decode + prefill)

工具:`$DATA/tmp/bench_vllm.py`(结果写 tsv,参数:model tp ep tag out max_len eager)、
`drive_vllm.py`(python driver 串行;shell driver 会莫名退出,别用 bash 循环)。
结果:`$DATA/vllm_bench_all.tsv`。

- Qwen2.5-7B TP1:42.5 / 319.9 / 606.8 / 2610
- qwen2.5-32b-gptq TP1(ML=1024 才够 KV):27.9 / 213.1 / 334.9 / 755
- llama3.3-70b-awq TP2:23.5 / 179.7 / 266.1 / 526
- mixtral-8x7b-awq TP2:125.6 / 578.8 / 823.6 / 2761
- qwen3-30b-a3b-gptq TP1:172.9 / 1061.8 / **1710.2** / 5811(与 sglang 173.6 吻合)
- 35B-A3B TP2+EP2 bs16 聚合 221(前测)
- **vLLM 0.17 在这台的坑**:TP=4 WorkerProc 初始化失败(32B/38B-BF16、72b);
  torch inductor 编译缓存损坏(module has no attribute triton_red_...,换新 TORCHINDUCTOR_CACHE_DIR 规避,
  72b 还需 TP=4 才有 KV 空间);dense+DeltaNet(38B-27B 系)gdn_attention_core 在 CUDA Graph 捕获
  断言失败(eager 也超时)—— DeltaNet dense 请用 sglang,MoE 用 vLLM。
- 机器 ssh 不稳(大 heredoc/长命令常断),脚本先写本地再 scp 上传,别用长 ssh heredoc。
