---
name: vllm-bench-warmup-trap
description: "vLLM 离线 bench 的三个陷阱:热身不足 decode 低估 12-20 倍、热身过头 prefill 虚高 6 倍、共享机器上小比值是噪声"
type: feedback
---

用 `LLM.generate()` 做离线吞吐 bench,**热身不足和热身过头会造出两个方向相反的假数**。
2026-09-02 在 4×3090 上把两个都踩了一遍。

## 陷阱一:热身不足 → decode 低估(35B 低 12-20 倍)

每个 batch 形状**首次**出现都要单独编译(vLLM 0.17 的 inductor + piecewise CUDA graph
按 batch 分桶),编译时间落进计时窗口。只在 bs=1 前热身一次是不够的。

Qwen3.5-35B-A3B-GPTQ(TP=2+EP=2,ML=8192)同配置两次:

| | bs=1 | bs=8 | bs=16 |
|---|---|---|---|
| 冷(单次热身) | 2.5 | 64.8 | 94.6 |
| 热(逐形状热身) | **135.0** | **737.6** | **1105.2** |

**但这个污染是逐模型的,不是普遍的。** 同机 Qwen3-30B-A3B-GPTQ 的 decode
**旧口径本来就对**(170.8 vs 旧 172.9,bs=16 1710.7 vs 1710.2)。
差别在编译量相对计时窗口的比值:35B 有 256 专家 + 30 层 DeltaNet + mRoPE,形状桶多得多。
**别因为一个模型被污染就宣布整批数据作废** —— 我犯过这个过度外推。

## 陷阱二:热身过头 → prefill 命中 prefix cache(30B 虚高 6 倍)

**vLLM 0.17 默认 `enable_prefix_caching=True`**(`vllm/config/cache.py`)。
给 prefill 加热身、且热身与计时用**同一个 prompt** → 第二次整段命中缓存,
量到的是缓存命中速度。30B ML=8192 报 **94646 tok/s**,反推 568 TFLOPS =
本机 bf16 TC 峰值(82.6)的 **6.9 倍**。旧数 5811 反推 34.9 TFLOPS = 42% 峰值,才是对的。

35B 没被影响 —— **40 层里 30 层是 linear attention,没有 KV 可复用,prefix cache 基本失效**。
这个"谁能吃到 cache"的差异,一度被我误解释成"prompt 长度做分母的差异"。

## 陷阱三:别人的任务在抢 SM 时,**比值未必比绝对值可信**(2026-09-17 加)

在 7×A100([a100-7x-server](a100-7x-server.md))上,同事任务占着全部 7 卡、实测干扰 32%。
我当时写「相对比较(TP1 vs TP2)不受影响 —— 两边受同样干扰」,**这句只对了一半**。
次日机器空闲重测同样的格子:

| 9-16 干扰下 | 9-17 空闲 | 判定 |
|---|---|---|
| 32B b=16,TP=2 **+20.2%** | **+20.2%** | ✅ 精确复现 |
| 32B b=1,TP=2 **+3.2%** | **+0.6%**(spread 0.5-0.9%) | ❌ 增益消失 |
| MiMo TP=1 = 53.10 tok/s | **71.15** | ❌ 绝对值低估 **34%** |

**干扰会等比例压低两边的绝对值(所以大比值保得住),但比值自身的噪声不会因此抵消。**
正确判据:**比值 ≫ spread 才可信**。20% vs spread 1% 可信;3% vs spread 1% 是噪声。

同一份数据里,一个比值真、一个比值假 —— **不能因为"都是相对比较"就整批采信**,
和陷阱一「别因为一个模型被污染就宣布整批作废」是同一个错误的两个方向:
**污染是逐格判断的,不是逐批判断的。**

MiMo 被低估最多,因为它每格只跑 2 秒(OSL=128、7B 模型),抢占占比最大 ——
窗口越短,干扰的相对影响越大。这条与文档 §9.7「延长测量窗口有效,增加采样次数无效」一致。

结论见 [tp-pays-only-at-bandwidth-wall](tp-pays-only-at-bandwidth-wall.md)。

## 修法

`~\3090-llm-feasibility\bench_vllm3.py` 三道防线:
① `enable_prefix_caching=False`;② 热身与计时用**内容不同**的等长 prompt;
③ **roofline 自检** —— 传入激活参数量,实达超过 `82.6 TFLOPS × tp` 就标 `SUSPECT`,
不让假数流进报告。(v2 `bench_vllm2.py` 只修了陷阱一,prefill 仍是错的。)

## 方法学教训(比数字本身重要)

- **实达超过硬件峰值 = 测错了管道**,先怀疑测量再找解释。这次我为 11 tok/s
  编过"延迟瓶颈"的解释、为 6 倍 prefill 编过"分母大小"的解释,两个都是给误差找理由。
  同 [tc-peak-measurement](tc-peak-measurement.md) 的教训。
- **跨配置比较前必须对齐缓存冷热**。inductor 缓存跨进程共享且按 world_size/形状做键,
  但 CUDA Graph 捕获每进程重做。我据此造出过"关 EP 快 4.4 倍"的假发现,
  热缓存复测后 EP 开关其实只差 1-4%。

相关:[qwen38-3090-deploy](qwen38-3090-deploy.md)、[tc-peak-measurement](tc-peak-measurement.md)、[moe-int8-fails](moe-int8-fails.md)。
