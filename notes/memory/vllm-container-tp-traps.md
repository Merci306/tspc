---
name: vllm-container-tp-traps
description: 容器里跑 vLLM 多卡的两个必踩坑:shm 默认 64MB 让 TP>2 死在 NCCL、spawn 要求 main guard
type: feedback
---

2026-09-17 在 7×A100([a100-7x-server](a100-7x-server.md))跑 TP 网格时踩到,两个都**与模型无关**,
以后任何容器化 vLLM 多卡测试都会再遇上。

**坑 1:docker 默认 `/dev/shm` 只有 64 MB,TP>2 必然死在 NCCL。**
报错是 `RuntimeError: NCCL error: unhandled system error`,**完全不指向真因** ——
我第一反应去查 P2P 和驱动,其实是 NCCL 把 rank 间传输缓冲放在 `/dev/shm` 放不下。
TP=2 刚好塞得下,TP=4 就爆。三个模型(MoE 和稠密都有)全部中招,不是哪个架构特有的。
修法:`docker run --shm-size=16g`(或 `--ipc=host`)。
判据:进容器 `df -h /dev/shm` 看见 64M 就是它。

**坑 2:vLLM v1 的 EngineCore 用 spawn 起子进程,benchmark 脚本必须有 main guard。**
顶层直接写 `llm = LLM(...)` 的脚本,子进程 re-import 时会重跑一遍,报
`RuntimeError: An attempt has been made to start a new process before the current
process has finished its bootstrapping phase`。把代码包进 `def main()` + 
`if __name__ == "__main__": main()` 即可。
**注意日志尾部显示的是 `BrokenPipeError`,真正的 RuntimeError 埋在中间** ——
又一次「最后一条报错不是根因」,和 [wan-weight-transfer-traps](wan-weight-transfer-traps.md) 里 stderr 被丢弃是同类教训。
同一个脚本前一天能跑,是因为那些模型没触发多进程 EngineCore 路径。

**坑 3(模型相关):GPTQ MoE 的 TP 受 kernel 对齐约束。**
Qwen3-30B-A3B(`moe_intermediate_size=768`)TP=4 报
`RuntimeError: size_k must divisible by BLOCK_SIZE_K` —— 768/4=192 不能被 128 整除。
TP=2(384)能跑。**MoE 不是想切几卡就切几卡**,换量化格式或降 TP。

**方法学**:这三个错误信息都不指向真因(NCCL 说系统错误、日志尾部说 BrokenPipe、
Marlin 说 size_k)。共同做法是**先把完整 traceback 抓出来找第一个 error,
而不是看最后一条**;以及保留 stderr,别丢 `/dev/null`。
