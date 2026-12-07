---
name: pgrep-self-match
description: "pgrep -f \"关键词\" 会匹配到运行它的 bash 自己;放进 until 循环会永久空转"
type: feedback
---

`pgrep -f "hf download Qwen3.5"`(或任何 `pgrep -f "<字符串>"`)会匹配到
**运行这句 pgrep 的那个 bash 进程自己的命令行** —— 因为搜索词字面量就写在
命令行里。查一次性状态时,它让「已完成」误报成「进行中」;放进
`until ! pgrep -f ...; do sleep; done` 循环里,**它会永久空转**
(本会话实测卡了 59 分钟)。

**更严重的变体(2026-09-03 新踩):`pkill -f` 会杀掉自己那条 ssh。**
`ssh host "pkill -f grid_vllm.py; ...; nohup bash run.sh &"` —— 命令字符串里
字面含 `grid_vllm.py`,pkill 匹配到承载它的远端 `bash -c` 并**把自己杀掉**,
后面的启动语句永不执行。表现是「命令静默半途而止、日志文件根本没创建」,
比误报状态难查得多。**任何同时含 pkill 和目标模式的命令,模式必须加方括号。**

**Why:** 四次栽在同一个 bug 上(两次一次性查询、一次 until 循环、一次 pkill 自杀)。
第一次就在注释里写了「自匹配教训」,之后仍反复违反 —— **光有记忆不够,
必须在写含 pgrep/pkill 的命令时机械地套方括号,不做判断。**

**How to apply:**
- 排除自己:`pgrep -f "[h]f download"`(首字母加方括号,正则不匹配字面量 `[h]`)。
- 更稳:**盯文件不盯进程**。下载完成的判据用 `ls .../*.safetensors | wc -l` 对齐
  index.json 的 shard 数、`ls *.incomplete | wc -l == 0`,而不是进程是否存活。
  这个项目里 hf download 完成后 log 会有 `Fetching N files: 100%`。
- 后台 setsid nohup 的下载,harness 追踪不到 —— 但**别用 pgrep 循环等它**,
  改成 ScheduleWakeup / 定期 ls 检查文件。

相关:[gpu-test-servers](gpu-test-servers.md)(远程机操作)。
