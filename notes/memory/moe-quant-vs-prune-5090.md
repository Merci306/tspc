---
name: moe-quant-vs-prune-5090
description: "5090 实测:MXFP4 比 Q4_K_M 更慢,让 MoE 进 32GB 显存要剪专家而不是压精度"
type: reference
---

在 32GB 的 5090 上让 Qwen3-Coder-Next(80B 总参 / 3B 激活)跑起来,**降精度是错方向**,
实测数据(2026-08-12,ollama 0.23,`qwen3next` 新引擎):

| 变体 | 载入体积 | GPU/CPU | decode |
|---|---|---|---|
| 80B Q4_K_M | 55GB | 41%/59% | 16.9 tok/s |
| **80B MXFP4** | 49GB | 35%/65% | **13.7 tok/s(更慢)** |
| **REAP-40B Q4_K_M** | 28GB | **100% GPU** | **131 tok/s** |

**关键反直觉结论:MXFP4 更小(49 vs 55GB)、CPU 卸载更少(35% vs 41%),decode 却慢 19%。**
因为 llama.cpp/ollama 在 **sm_120 上没有优化过的 MXFP4 计算路径**,它反量化成 fp16
再走通用 kernel,比高度优化的 Q4_K_M kernel 慢。**赢在体积,输在 kernel。**
在 5090 上跑 GGUF 不要指望 FP4 提速。参见 [nvfp4-quant-pitfalls](nvfp4-quant-pitfalls.md)。

算术上也走不通:FP8 = 80GB(比 Q4 还大 57%),FP4 = 40GB+,都超 32GB。
**有效手段是 REAP(按路由权重剪专家)**:80B → 41B 再走常规 4bit = 25GB,跑满 GPU,提速 7.7 倍。

**副作用:从 HF 拉的第三方 GGUF 没有 `tools` 能力。** `ollama show` 只显示 `completion`,
带 `tools` 的请求直接 `HTTP 400: does not support tools`。因为这个 ollama 版本用新引擎、
从 GGUF 内嵌的 `tokenizer.chat_template` 元数据推断能力(所有官方模型的
`ollama show --template` 都只有 13 字节 `{{ .Prompt }}`),而第三方转换丢了带工具的模板。
**修法**:Modelfile 里显式写一段引用 `.Tools` 的 Qwen3 Hermes 风格 Go 模板,能力即恢复。
**但能力标志亮起 ≠ 真能用**,必须再跑多轮工具调用测试确认格式对得上。

相关部署与入口见 [local-agent-5090](local-agent-5090.md)。
