---
name: qwen38-cute-llm
description: "Qwen3.8-27B 就是 qwen3_5 架构的 dense 变体;CuTe-LLM 靠 F1-F4 直接跑通,但 48 层 GDN 无融合 kernel 慢到 2.7 tok/s"
type: project
---

2026-08-20,在 Thor 上用 CuTe-LLM 跑 Qwen3.8-27B。

**关键:Qwen3.8-27B 不是新架构。**arch = `Qwen3_5ForConditionalGeneration`,
model_type `qwen3_5` —— 就是我们做 F1-F4 的那套(Qwen3.5/3.6)的 27B **dense** 变体:
  64 层 = 48 GDN(linear_attention) + 16 full attention
  hidden 5120, head_dim 256, dense MLP(experts=None), 独立 lm_head(tie=False)
  attn_gate=True, partial_rope=0.25, vocab 248320
  GDN Hv/Hk=3(key 16 heads / value 48 heads)

所以「实现」= 验证 + 补一块,不是从头写:
- F1(RMSNorm 1+w)/F2(partial RoPE)/F3(attn gate)/F4(GDN) 全部直接适用,0.8B 已 24/24 逐位。
- **唯一缺口 Hv/Hk>1 的 repeat_interleave**:0.8B 是 rep=1 测不到。用合成 rep=3 config
  补验(`verify_gdn_rep.py`):state 逐位、反证 repeat≠repeat_interleave rel 1.15。
- 端到端(`run_q38.py`):bf16 55.6G 在 Thor 装下(常驻 53.8 GB),生成文本正确切题。

## decode 2.5 tok/s 的真因:**访存受限,不是 kernel 数**(一度诊断错)

    权重 55.56 GB bf16,dense -> **每 token 必须读全部**
    Thor 232 GB/s -> 物理下限 **239 ms/token = 4.2 tok/s**
    实测 396 ms = 2.5 tok/s,**已达下限的 60%**

⚠️ **我先前判断错了**,写过「根因是 48 层 GDN 没融合 kernel / 量化解决显存不解决
launch」。实测:GDN 递推 183 µs/层 × 48 = 8.8 ms = **只占 396 ms 的 2.2%**。
我照 GDN 融合 kernel 写完(1.9× 快、数值全绿),端到端 2.7 -> 2.5 tok/s,**没有收益**。

根因是我把 **30B-A3B(MoE,launch-bound)** 的结论搬到了 **27B(dense,访存-bound)**:

    模型          每 token 读权重      瓶颈           GDN 融合  量化
    30B-A3B MoE   3.03 GB(只读激活)   launch(16.5%)  有用      有限
    3.8-27B dense **55.56 GB(全部)**  访存(已 60%)   **1.1%**  **2.1×**

MoE 每 token 只读一小部分权重 -> kernel 数是瓶颈;dense 27B 读全部 ->
贴着带宽墙,kernel 再快也动不了这条线。

**Why:** 「同一架构族」不代表「同一瓶颈」。判断瓶颈必须算 **每 token 访存量 ÷ 带宽**
再和实测比,不能套用别的模型的 profiling 结论。

## 结果:int8 拿到 3.0×,且贴着物理下限(2026-08-20 实测)

    方案    显存      访存下限    实测        达成率
    bf16    55.6 GB   4.2 tok/s   2.5 tok/s   60%
    int8    28.4 GB   8.2 tok/s   **7.6**     **93%**
    NVFP4   25.0 GB   9.3 tok/s   未做        精度差 17 倍,不值得

`run_q38.py 32 --backend E`。93% 达成率说明 kernel 层已无余量,瓶颈纯粹是权重字节。
(bf16 只到 60% 是因为 55.6 GB 的读取压力下 launch 开销还能藏一部分;int8 后字节减半,
kernel 效率暴露成主导且表现良好。)

⚠️ 要拿到这个数,**GDN 的 in_proj_qkv/z/out_proj 必须走 make_linear**(48 层合计
~11 GB bf16)。原来 `gdn.py` 用 register_buffer + F.linear 绕过了量化路径,
会吃掉一半收益。`in_proj_b/a` 保持 bf16 —— 它们喂 softplus/exp 门控,量化误差会被指数放大。

## NVFP4 vs int8:同 tensor 实测,int8 全面胜出

    int8 (per-channel)  39.94 dB   rel 1.0e-02   27.8 GB   已有实现
    NVFP4 (group_16)    15.51 dB   rel 1.6e-01   25.0 GB   要写 W4A16 kernel
    -> int8 好 24.4 dB = **17 倍误差比**,而 NVFP4 只快 12%

NVFP4 的 15.5 dB 不是解包错(错的组合给 -3 dB,区分度极强),是 **E2M1 固有精度**:
只有 8 个幅值级别(0/±.5/±1/±1.5/±2/±3/±4/±6)。印证 [int8-beats-fp4-e2e](int8-beats-fp4-e2e.md)。
modelopt 的打包顺序实测确定:**低 nibble 在前、符号在 bit3**(与项目 nvfp4.py 约定一致);
`probe_nvfp4_unpack.py` 用 bf16 原版当 ground truth 四种组合扫 SNR 定的。

## ⚠️ 同精度对比:vLLM 在 Thor 上比我们快 1.8×(2026-08-20,第一次干净对比)

    Qwen3.8-27B,Thor,batch=1,greedy,都读 55.6 GB bf16
    vLLM 0.24(容器,开图)   222.8 ms/tok = **4.5 tok/s**   贴带宽墙(≥90%)
    我们 bf16               396.0 ms/tok =   2.5 tok/s     ~57%
    我们 int8(28.4 GB)      131.7 ms/tok =   7.6 tok/s     不同精度,不可比

**我们的 7.6 > vLLM 的 4.5 是 int8 vs bf16,不是公平对比。**要公平得给 vLLM
FP8(`Qwen/Qwen3.8-27B-FP8`,30.9 GB,未下)。

**这校正了「四格对照」那轮的印象。**那次 5090 上我们 101 vs vLLM 33.6,我归因为
「我们赢在 CUDA Graph,vLLM 被 32GB 逼得关图」。现在 Thor 大内存让 vLLM 能开图,
我们就输 1.8× —— 所以那个「赢」很大程度是**vLLM 被显存墙限制**,不是我们 kernel 更强。
vLLM 有 `qwen_gdn_attention_core` 融合 kernel、torch.compile AOT、全覆盖 CUDA Graph。

## Thor 上让 vLLM 跑 GDN 混合模型:四道关

1. `Free memory ... less than desired` -> **drop page cache**(`echo 3 > drop_caches`),
   不是降 gpu_util。Thor 统一内存的 free 会被 cache 吃掉(实测 118 -> 41 GiB)。
2. ⚠️ **gpu_util 是预算上限,不是占用比例**。我把「free 不够」和「预算不够」当成同一个病,
   往下调了两次(0.9->0.6->0.48),结果 `No available memory`(权重 55.6 GiB 占满预算,
   KV cache 没空间)。**该往上调**:0.70 = 86 GiB,权重 + 30 GiB KV,一次过。
3. `max_num_seqs (256) exceeds available Mamba cache blocks (93)` ——
   **GDN 的 recurrent state 是 per-sequence 定长块**(vLLM 叫 Mamba cache),
   不像 KV cache 按 token 分配。batch=1 的基准设 `max_num_seqs=1`。
   (我们自己的 `GDNState(cfg, batch, ...)` 同理,只是 batch=1 从没撞到。)
4. 退出时的 `UnicodeDecodeError`(torch.library 清理)是次生噪声,忽略。

**How to apply:**
- **Qwen3.8-27B 用 int8(backend="E")**,7.6 tok/s,别去写 NVFP4。
- 但要知道**同精度下我们比 vLLM 慢 1.8×** —— 差距在 kernel 融合与调度,不在量化。
- GDN 融合 kernel 仍然值得留(`cute_llm/gdn.py` 的 `_gdn_decode_kernel`,BLOCK_DV=16
  num_warps=1 实测最优),它在 **MoE/小模型**(GDN 占比高)上才有意义。
- ⚠️ 融合 kernel 与纯 torch 差 1 个 fp32 ULP(归约顺序),GDN 递推会放大:实测前 7 步
  logits 逐位相同,第 8 步放大到 8e-3 > 当步 top1-top2 间距 -> argmax 翻,24/24 变 8/24。
  反证(给纯 torch 注入 1.2e-7 扰动 -> 逐步吻合的 8/24)证明是**模型固有敏感**不是 bug。
  **所以 GDN 上「token 逐个一致」不是可用判据**,逐位门要走纯 torch,融合路径用质量门。
- ⚠️ l2norm **不能**进 kernel:参照是在 bf16 上做 l2norm 再转 fp32,kernel 内用 fp32
  更准但偏离参照 2.4e-3。性能优化不能改数值语义。
- 没有 HF 逐位参照:Thor transformers 4.57 不认 qwen3_5,5090 认但 32G 装不下 55.6G。
  正确性靠 0.8B 的 24/24 + rep=3 逐位背书 + 与容器 vLLM 输出对比。
- 三个变体:bf16 55.6G、FP8 30.9G、NVFP4 26.4G(Inferact,modelopt group_size=16=C 路线格式)。
- 2.4T-A95B 那个是另一档超大 MoE,别混。

相关:[qwen36-porting-facts](qwen36-porting-facts.md)(F1-F4 细节)、[moe-suits-thor](moe-suits-thor.md)(Thor vLLM 容器路径)、
[moe-int8-fails](moe-int8-fails.md)(kernel launch 病根)。
