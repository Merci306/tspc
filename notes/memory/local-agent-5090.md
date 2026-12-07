---
name: local-agent-5090
description: 5090 上的本地编码 agent 栈(OpenClaw + Ollama)入口、实测吞吐与三个致命坑
type: project
---

5090(<5090 主机>)上搭了本地编码 agent,全部离线、不出局域网。交付物在本机
`<本机路径>\qwen-agent\`(README.md 含完整实测数据与踩坑记录)。

**入口**:Windows 侧 `start-ollama-tunnel.ps1` 起 SSH 隧道(转发 11434 + 18789,
已注册登录自启计划任务 `OllamaTunnel-5090`,用 ed25519 免密)。
浏览器开 `http://localhost:18789/` 即 OpenClaw Control 对话窗口。

**主力 = OpenClaw**(`openclaw@2026.5.3`,gateway 常驻 18789,主模型 `ollama/qwen3-coder`)。
实测能读文件→定位 bug→改对→写回。Cline 需手点 4 步配 provider;
**Roo Code 官方已 sunset,别再投入**。

**实测 decode(5090,12K 真实上下文下都收敛到 ~152 tok/s;下列为 ~1.2K 上下文)**:
qwen3-coder 30B-A3B 190 > qwen3.6 35B-A3B 138.6(带视觉+工具) > REAP-40B 131 >
qwen3.6-27B 稠密 60.2 > coder-next 80B 卸载 16.9 > 80B MXFP4 13.7。
详见 [moe-quant-vs-prune-5090](moe-quant-vs-prune-5090.md)。

**三个坑**:
1. **换模型才是「卡」的主因**:同一模型三连测 8.06s → 0.08s → 0.08s。8 秒全是重载
   18–55GB(`OLLAMA_MAX_LOADED_MODELS=1`)。所有客户端必须统一同一个模型。
2. **OpenClaw 的 BOOTSTRAP.md 死循环**:问什么都只回
   "Hey. I just came online. Who am I? Who are you?" 且**两次输出逐字节相同**。
   因为 workspace 里 `BOOTSTRAP.md` 从未被删,每个新会话都重跑入职。
   已改名归档为 `BOOTSTRAP.md.archived-by-claude`。会话本身也会被这条问候卡死,
   换 `--session-id` 绕开。
3. **`ollama serve` 别从交互式 shell 起**:原来它是某个 SSH 会话的子进程,
   对方一断线服务就没了。现在用 `~/start_ollama.sh`(setsid nohup + 调优环境变量)。
   systemd 那个 unit 是 `User=ollama` 而模型在 `~/.ollama`,不能照搬。
