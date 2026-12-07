---
name: moe-suits-thor
description: "MoE 拿访存换 kernel 数 —— 带宽受限的 Thor 净赚 1.62x,launch 受限的 5090 净亏"
type: project
---

2026-08-17,Qwen3-30B-A3B(48 层/128 experts/top-8)在 CuTe-LLM 上双设备实测。
脚本 `run_30b.py`,详见 README §5.1。

    模型                 5090 (1792 GB/s)   Thor (232 GB/s)
    8B 稠密 E+graph      99.9 tok/s          24.1 tok/s
    30B-A3B (int8)       92.2 tok/s          **39.2 tok/s**
    比值                 0.92x 略亏          **1.62x 净赚**

**Thor 跑 30B 比跑自己的 8B 还快**,参数量却是 3.75 倍 —— 这台机器第一次在大模型
上不吃亏。显存两台都是 ~30.97 GB(预测 30.9,误差 0.3%)。

## 机理:MoE 是拿「访存」换「kernel 数」

每 token 读的 int8 权重:30B-A3B **3.03 GB**(expert 1.81 + attention 0.91 +
lm_head 0.31)vs 8B 稠密 ~8.00 GB —— **少读 2.64x**。但多出路由/gather/combine
一堆小 kernel,带宽利用率必降:

                8B 利用率   30B 利用率   效率降    净效果
    5090         44.6%       15.6%      2.86x    0.92x
    Thor         83.1%       51.1%      1.63x    1.62x

5090 带宽富余、本来就 launch-bound(8B 才吃到 44.6%),多出的 kernel 吃掉收益;
Thor 带宽紧张(8B 已贴到 83.1%),收益压过开销。

**Why:** 判断一个模型适不适合某台机器,不能只看参数量或显存 —— 要看
**每 token 访存量 ÷ 该机带宽** 与 **kernel 数 × launch 开销** 哪个占优。

**How to apply:**
- Thor(以及一切大内存低带宽设备)应优先选**稀疏 MoE**,不是稠密小模型。
- 5090 上那 0.92x 可以翻正:`_combine` 的逐 expert bf16 累加循环占 768 次
  (每层 16 × 48 层),换成一次 `(buf*w).sum(1)` 即可 —— 代价是不再与 HF 逐位相同,
  但 fp32 累加器**反而更准**。
- ⚠️ Thor 的 `~/data` 是 **root 所有**,`<user>` 写不进去,新模型下到 `~/hf`。
- ⚠️ Thor 的 `mem_get_info` free 只报 4 GB 不是显存不够 —— 统一内存与 page cache 共享。

## Thor 上 vLLM 要用 NGC 容器,不能 pip(2026-08-18 实测,一度判断错误)

⚠️ 我先前写过「Thor 上 vLLM 架构层面走不通」—— **那是错的,已纠正。**
只有 **pip 装的**那个不行(`system vllm 0.13.0`,wheel 链 `libcudart.so.12` 与
CUDA 13 冲突)。**容器版完全可用**:
- Thor 上已拉好 `nvcr.io/nvidia/vllm:26.07-py3`(vLLM 0.24.0 / torch 2.13 / tf 5.6.1)、
  `26.01-py3`、`nvcr.io/nvidia/sglang:26.06-py3`。docker 29.2.1,nvidia 是默认 runtime。
- 容器内 `torch.cuda.is_available()=True Thor`,认 `Qwen3_5MoeForConditionalGeneration`。
- 首次 cuInit 会告警 `CUDA_ERROR_SYSTEM_DRIVER_MISMATCH` 但实际能用;
  加 NGC 推荐 flag `--ipc=host --ulimit memlock=-1 --ulimit stack=67108864` 就干净。
- 跑法:`docker run --runtime=nvidia --gpus all -v ~/hf:/hf -v <代码>:/work ...`。
- 唯一真限制:host 侧 nsys/ncu 进不去容器 PID namespace(profiling 要在容器内跑,
  见 ollama-gpu-profile 技能)。**推理本身没问题。**

**教训:「pip 装的不行」≠「这个工具不行」。下结论前把有记录的替代路径试完。**

相关:[moe-int8-fails](moe-int8-fails.md)(kernel 与量化路线)、[moe-routing-amplifies](moe-routing-amplifies.md)(对拍基准)、
[qwen36-porting-facts](qwen36-porting-facts.md)(Qwen3.5/3.6 移植)。
