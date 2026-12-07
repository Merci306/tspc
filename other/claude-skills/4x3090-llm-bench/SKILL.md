---
name: 4x3090-llm-bench
description: 在 4×RTX 3090 服务器上用 sglang / vLLM 做大模型推理测评的完整工作流 —— 引擎选择、基准脚本、已知坑与排查路径。触发词:3090 测评、vllm 测速、sglang bench、引擎对比、MoE 跑不通、TP 超时、4x3090、模型跑不起来。本 skill 只给可执行流程。
---

# 4×3090 大模型推理测评工作流

## 机器与访问

- 服务器:4×RTX 3090 24GB(驱动 570.133.07 = CUDA 12.8),
  拓扑 GPU0↔1 / GPU2↔3 为 PIX、跨对 NODE;**GeForce P2P 被驱动禁用 → 跨卡流量走 host-bounce**。
- 本机 Windows 无 GPU,只能 SSH。**ssh 不稳定:大 heredoc / 长命令常断,脚本先写本地再 scp 上传,
  别用长 ssh heredoc**。无交互密码:SSH_ASKPASS + SSH_ASKPASS_REQUIRE=force + DISPLAY=:0。
- 下文 `$DATA` 指服务器数据盘上的工作目录。
- 环境:
  - `sglang_bench` = sglang 0.5.10.post1(PyPI 最新就是它,0.5.15 不存在于该源)
  - `vllm_new_venv`(`$DATA/vllm_new_venv`)= vllm 0.17.0 + torch 2.10.0+cu128 + transformers 5.16.1
    (qwen3_5_moe 需要 vllm≥0.17 + transformers≥5;vllm 0.16 的 registry 没有该架构)
  - 模型在 `$DATA/models/`(bf16)与 `$DATA/tp_models/`(GPTQ/AWQ)

## 基准脚本(在服务器 `$DATA/tmp/`,不在本仓库)

- `bench_vllm.py <model> <tp> <ep> <tag> <out.tsv> <max_len> <eager>`:进程内 LLM.generate,
  warmup 后测 decode bs=1/8/16(128 token)+ prefill(~1K),结果 append 到 tsv。max_len 参数化关键
  (19GB 级单卡权重 ML=8192 会 KV 不足)。
- `drive_vllm.py`:python driver 串行多模型(勿用 bash 循环 —— 会莫名退出)。
- vLLM 运行必需 env:`VLLM_WORKER_MULTIPROC_METHOD=spawn`(脚本要有 `if __name__=="__main__"`)、
  `NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1`、`disable_custom_all_reduce=True`(LLM 参数)。
- sglang 冒烟:`python -m sglang.bench_one_batch --model-path <p> --tp-size <n> --dtype float16
  --disable-custom-all-reduce`(注意 FlashInfer JIT 需 `export PATH=<env>/bin:$PATH`,否则 ninja not found)。
- 硬件测量:`bw_peak.cu`(HBM 带宽,3090 实测 read 915.8 GB/s=97.8% 标称)、
  `gpu-tensorcore-peak` skill 的 tc_peak.cu(bf16 82.6 TFLOPS,最优 NACC=2)、`util_profile.sh`(负载采样)。
- 每轮模型测完等显存释放(pkill vllm python + 轮询 nvidia-smi <3GB)再测下一个。

## 引擎选择(2026-09 实测速查)

| 模型类型 | 引擎 | 配置 | 参考吞吐(bs=16 聚合 / bs=1) |
|---|---|---|---|
| MoE GPTQ(30B-A3B/35B-A3B 等) | **vLLM 0.17** | TP=1,或 TP=2+EP=2 | 30B:1710 / 173;35B:221 / 6.4(EP 单流慢) |
| dense BF16/GPTQ/AWQ | vLLM 0.17 | TP=1~2 | 7B:607/42;70B-AWQ TP2:266/23;Mixtral TP2:824/126 |
| dense+DeltaNet(Qwen3.8-27B 系) | **sglang** | TP=1~4 | vLLM 0.17 的 gdn kernel 在 sm_86 有断言 bug |

## 已知坑(都实测踩过)

1. **"TP rank 0 could finish the model loading..." 是误导性错误** —— 真相是另一个 rank 崩溃
   (如 sglang 0.5.10 的 MoE-GPTQ w2 TP 切分越界 `start(4)+length(4) exceeds dimension size(4)`),
   不是超时。先看各 rank traceback。
2. **vLLM 0.17 别跑 TP=4**:32B/38B-BF16 的 WorkerProc 初始化失败;72B-GPTQ 还需 40 分钟级
   不间断首编译且中断会留坏缓存(复用报 `has no attribute 'call'`)—— 72B 直接放弃。
3. **torch inductor 编译缓存损坏**:`module has no attribute 'triton_red_...'`,换全新
   `TORCHINDUCTOR_CACHE_DIR` 规避(但别中断编译)。
4. **dense+DeltaNet(Qwen3_5ForConditionalGeneration 系)在 vLLM 0.17**:gdn_attention_core 在
   CUDA Graph 捕获断言失败,eager 也超时 → 用 sglang。
5. **19GB 级单卡权重必须降 max_model_len**(如 32B-GPTQ 需 1024 才有 KV)。
6. sglang 0.5.10:`--moe-runner-backend triton` 被 GPTQ 类拒绝(只许 auto/marlin);强制 fp16 撞
   DeltaNet bf16 硬编码状态,互锁。
7. vllm_qwen38 老环境(0.27.1)跑不了:torch 按 CUDA 13 编译,驱动只到 12.8。

## 参考

- 批量结果在服务器 `$DATA/vllm_bench_all.tsv`;完整数据矩阵与选型速查在单独的可行性报告里(不在本仓库)。
