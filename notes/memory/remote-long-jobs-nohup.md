---
name: remote-long-jobs-nohup
description: "远程服务器上的长任务(ncu --set full 等)用 nohup setsid 挂后台,别靠工具的 10 分钟超时"
type: feedback
---

在 Thor/5090 等远程机上跑可能超过 10 分钟的任务(ncu `--set full` 抓几百个 kernel、长 benchmark),用 `ssh host "cd dir && nohup setsid <cmd> > x.log 2>&1 < /dev/null &"` 启动,再用短命令查 `grep -c '==PROF== Profiling' x.log` / `tail --pid=<pid>` 等进度。

**Why:** 用户明确提出(2026-12-02,某内部模型 ncu 抓 747 个 kernel 约 13 分钟):"可以用 nohup 挂在后台直到跑完"。本地工具单条命令超时上限 10 分钟,且本会话里 Monitor/Bash 常被权限拦,不能指望本地长连接。

**How to apply:** 预计 >5 分钟的远程任务一律 nohup setsid 启动;等待用 `timeout 570 tail --pid=<pid> -f /dev/null` 放后台,未完成就再挂一次。参考 [gpu-test-servers](gpu-test-servers.md)、[thor-hung-process-timeslice](thor-hung-process-timeslice.md)。
