# 什么模型能全进显存 —— 选型查证手册

配套 `scripts/probe_models.py`。这份文档记录**方法**与**已查证的结果**,
避免在别的机器上重复踩同样的坑。

## 第一步:先定死"可行"的定义

「能不能跑」有两个完全不同的门槛,混在一起判就会得出互相矛盾的结论:

| 门槛 | 预算 | 适用 | 代价 |
|---|---|---|---|
| **全进显存** | 显存 × 0.8(余量给 KV cache) | vLLM / SGLang，TP | 快;超一点就直接不可行 |
| **允许 CPU 卸载** | 显存 + 可用内存 × 0.7 | llama.cpp / ollama | 装得下但 decode 会崩 |

**卸载的代价有实测值**:5090 上 51 GB 模型卸载 41% 到 CPU → decode **16.9 tok/s**;
同机全进显存的 28 GB 模型 → **131 tok/s**。**差 7.7 倍。**
所以「勉强装得下」在交互式场景里基本等于不可用 —— 先问清楚要哪个门槛。

## 第二步:精度路线由硬件决定,不由喜好决定

| 架构 | FP8 | FP4/NVFP4 | INT8 | INT4-Marlin | GGUF |
|---|---|---|---|---|---|
| sm_86 Ampere | ❌ | ❌ | ✅ | ✅ | ✅ |
| sm_120 Blackwell 消费级 | ✅ | ⚠️ 能跑但**更慢** | ✅ | ✅ | ✅ |
| sm_90 / sm_100 | ✅ | ✅ | ✅ | ✅ | ✅ |

两条容易搞反的:

- **GGUF 不需要 FP4/FP8 硬件**。它反量化成 fp16 再算,所以 `Q4_K_M`、`IQ2` 这些在
  Ampere 上照样跑。**官方只出 FP8 的模型,GGUF 社区版往往是老架构唯一的路。**
- **sm_120 上 MXFP4 比 Q4_K_M 慢 19%**(实测 13.7 vs 16.9 tok/s,而且 MXFP4 体积更小、
  卸载更少)。缺优化 kernel,赢体积输算力。**别把"有硬件支持"当成"更快"。**

## 第三步:名字里的 B 数常常是激活参数

**已查证**(HF `safetensors.total`,非估算):

| 名字暗示 | 真实总参 | 官方精度 | 权重体积 |
|---|---|---|---|
| DeepSeek V4 Flash "13B" | **290.9–304.2 B** | FP8 | 149–155 GB |
| DeepSeek V4 Pro | **1598.8–1650.5 B** | FP8 | 805–831 GB |
| DeepSeek V3 / V3.1 / V3.2 | **684.5–685.4 B** | FP8 | 641–642 GB |
| MiniMax M3 "23B" | **427.0 B** | BF16 | 795 GB |
| GLM 5.2 "40B" | **391.9–785.0 B** | FP8/FP4/INT4 | 352–441 GB |
| MiMo V2.5 "42B" | **310.8 B** | FP8 | 294 GB |
| MiMo V2.5 Pro | **1023.2 B** | FP8 | 962 GB |
| Kimi K3 "104B" | **1588.7–2779.5 B** | FP4 | 1533 GB |
| Qwen3.8-27B | 27.8 B（**稠密,名副其实**) | BF16 | 51.7 GB |

差 10–100 倍。**看到 MoE 就必须查总参。**

## 第四步:hub 上的仓库大半不是本体

`probe_models.py` 会排除这些,不排除就会选错:

- **投机解码草稿**:`drafter` / `DSpark` / `EAGLE` / `MTP-draft` —— 常见 2–4 B,
  会因为"体积小"而排到可行列表最前
- **分词器 / 编码器 / ASR / reward / 分类头**
- **第三方微型复刻**:`tiny-*`、`*-debug-empty`、`*-0.8B-A0.8B`
- **蒸馏到别的底座**:`Qwen3.5-9B-GLM5.1-Distill` 这种,名字里带原模型但底座是别人的
- **残缺上传**:104 B 模型只有 0.8 GB

**踩过的实例**:不过滤时把 `Kuberwastaken/Kimi-K3-GGUF`(0.8 GB)和
`RadixArk/Qwen3.8-27B-DSpark`(总参 1.4 B)选成了"最佳可行方案"。

## 第五步:GGUF 仓库的体积不能简单加总

一个 GGUF 仓库通常含**多个量化档**,而且每档可能分片。

- **全加总** → Kimi K3 算出 **5776 GB**(荒谬)
- **取最小分组** → 单个分片或 `mmproj` 侧文件会胜出,MiMo-V2.5-Pro(1023 B)算出 **1 GB**

正确做法:按「目录 + 去掉分片后缀的文件名」分组,**排除侧文件**
(`mmproj`、`imatrix`、`vocab`、`draft`),再**剔除小于最大组 20% 的组**(那些是残件),
最后在剩下的组里取最小(=最激进的完整量化档)。这是启发式,不是保证 ——
拿到可疑数字要回仓库页面核对。

---

## 已查证:能全进 94.4 GB 显存且 sm_86 可跑的候选

**六个旗舰本体:只有一个进得去。**

| 旗舰 | 最激进真实档 | ≤80 GB? |
|---|---|---|
| MiniMax M3 | `OsaurusAI/MiniMax-M3-Coder-Small` **78.5 GB / 24.9 B** | ✅ 唯一(且是裁剪版) |
| DeepSeek V4 Flash | GGUF 144.3 GB / NVFP4 163.5 GB | ❌ |
| DeepSeek V3 | GGUF 269.2 GB | ❌ |
| MiMo V2.5 | MXFP4 153.9 GB(FP4 无硬件)/ GGUF 189 GB | ❌ |
| GLM 5.2 | EXL3 322.4 GB(EXL 不走 TP) | ❌ |
| Kimi K3 | IQ1S+REAP 371.1 GB | ❌ |

**小尺寸模型:这才是能用的答案。**

| 模型 | 体积 | 总参 | 路线 | 备注 |
|---|---|---|---|---|
| `XiaomiMiMo/MiMo-7B-RL` / `-Base` | 14.6 GB | 7.8 B | vLLM/SGLang | **小米官方** |
| `XiaomiMiMo/MiMo-VL-7B-RL` / `-SFT` | GGUF 1.3 GB 起 | 8.3 B | llama.cpp | 官方,带视觉 |
| `88plug/Kimi-VL-A3B-Thinking-2506-W4A16` | 17.2 GB | 16.9 B | vLLM(INT4-GPTQ) | 带视觉 |
| `QuantTrio/GLM-4.1V-9B-Thinking-AWQ` | 6.8 GB | 10.4 B | vLLM(INT4-AWQ) | 带视觉 |
| `Kimi-Linear-48B-A3B-Instruct` GGUF | 16.8 GB | 48 B / 3 B 激活 | llama.cpp | ⚠️ 第三方上传,**官方源待核** |
| `moonshotai` Moonlight-16B-A3B | 8.1 GB | 16 B / 3 B | llama.cpp | |
| `Kimi-Dev-72B` GGUF | 27.8 GB | 72 B | llama.cpp | |
| `DeepSeek-R1-0528-Qwen3-8B` GGUF | 2.1–5.4 GB | 8 B | llama.cpp | 蒸馏到 Qwen3 底座 |
| `DeepSeek-Coder-V2-Lite-Instruct` GGUF | 4.7–6.0 GB | 16 B / 2.4 B | llama.cpp | |
| `GLM-Z1-9B-0414` GGUF | 3.4–5.7 GB | 9 B | llama.cpp | |
| `Qwen3.8-27B` | 51.7 GB | 27.8 B | SGLang TP=4 | **已实测跑通** |
| `Qwen3.8-27B-AWQ-INT4` | 19.6 GB | 27.8 B | SGLang 单卡 | **已实测跑通** |

> MiniMax 系除了那个 78.5 GB 的 Coder-Small,**基本没有小尺寸开源版**。

## 引擎版本与驱动的夹缝(选型时一起查)

新架构常出现这种情况:**认识它的引擎版本要新驱动,而配得上你驱动的引擎版本不认它。**

实测:`Qwen3_5ForConditionalGeneration`(Qwen3.8)——
vLLM 0.10.2 不认;认它的 vLLM ≥0.22 的 torch 全是 **CUDA 13**
(torch 2.11/2.13 依赖 `nvidia-cublas 13.x`),而驱动 570 = CUDA 12.8,
实测报 `The NVIDIA driver on your system is too old (found version 12080)`。
**两边不重叠。** 出路是找第三个引擎:SGLang 0.5.10 的 torch 是 2.9.1+**cu128**,
且注册表已支持该架构。

所以选型时要同时查三样,缺一样就跑不起来:
1. 权重体积 ≤ 预算
2. 精度有硬件支持
3. **某个引擎版本同时满足「认识该架构」且「torch 的 CUDA 版本 ≤ 驱动」**

查架构支持的办法(别翻文档,直接问本机):
```python
from vllm.model_executor.models.registry import ModelRegistry
print(sorted(ModelRegistry.get_supported_archs()))
# SGLang:
from sglang.srt.models.registry import ModelRegistry
print(sorted(ModelRegistry.models.keys()))
```
