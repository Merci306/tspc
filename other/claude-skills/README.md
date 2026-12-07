# Claude Code skills

在 GPU 实测工作里攒下的五个 skill。每个目录是一个 skill:`SKILL.md` 是说明，`scripts/` 是配套脚本。前四个来自 Claude Code,`4x3090-llm-bench` 来自 WorkBuddy,格式相同。

| skill | 用途 |
|---|---|
| [gpu-tensorcore-peak](gpu-tensorcore-peak/SKILL.md) | 用纯 `mma.sync` 基准测 Tensor Core 峰值(bf16 / fp16 / int8 / fp8),作为"占峰值多少"的分母。自动扫累加器个数，自动拒绝被死代码消除的结果，检查 GPU 是否被占用 |
| [gpu-interconnect-probe](gpu-interconnect-probe/SKILL.md) | 测多卡互联：小消息延迟地板、带宽曲线拐点、拓扑层级代价、P2P 能否使用，用来算张量并行的真实通信成本。另附模型选型查证脚本(总参和激活参数的区别) |
| [ollama-gpu-profile](ollama-gpu-profile/SKILL.md) | 在远程 Linux 机器上围绕一次 LLM 推理抓 nsys / ncu。记录了 vLLM 子进程、Docker 容器边界、Ollama fork 子进程这三处抓不到 kernel 的原因和解法 |
| [cute-llm-three-device](cute-llm-three-device/SKILL.md) | CuTe-LLM 项目(用 CuTeDSL 写 Qwen3-8B 推理，在 Orin / 5090 / Thor 上对比)的速查：各设备能力矩阵、5 种 linear 后端、已知陷阱、profiling 工具路径。项目代码不在本仓库，文中的源码链接打不开 |
| [4x3090-llm-bench](4x3090-llm-bench/SKILL.md) | 在 4×RTX 3090(无 P2P)上用 sglang / vLLM 测大模型推理：不同模型该用哪个引擎、vLLM 必需的环境变量、7 个实测踩过的坑。它引用的基准脚本在服务器上，没有收进来 |

## 安装

```bash
cp -r gpu-tensorcore-peak ~/.claude/skills/     # 用户级，所有项目可用
# 或放进某个项目的 .claude/skills/,只在该项目里生效
```

## 和本机版本的区别

- 删掉了机器 IP、登录用户名、密码、代理地址和本机路径，换成 `<user>@<host>`、`$SUDO_PASS`、`$HOME` 这类占位符。
- 没有收录 Claude Code 自带的 skill。那些版权归 Anthropic,不能再分发。
