---
name: thor-uvm-holds-78gb
description: Thor 上 nvidia_uvm 会攥着几十 GB 页池不放且不进 meminfo;modprobe -r nvidia_uvm 可秒回收
type: reference
---

Jetson Thor(<Thor 主机>)统一内存 123 GB,`nvidia_uvm` 模块会长期攥住大量页池**不出现在任何 meminfo 计数器里**,也不计入任何进程 RSS。2026-09-04 实测:39 天 uptime + 4 个已 Exited 的 vLLM 容器之后,`used` 高达 **82 GB**,而全部进程 RSS 合计只有 **2.94 GB**、GPU 上无计算进程。

**解法(秒级,不用重启、不断 SSH 会话):**
```bash
sudo modprobe -r nvidia_uvm      # refcnt 为 0 时可直接卸
```
效果:`used` 82 GB → **4 GB**,`available` 40 GB → **118 GB**,`MemFree` 3 → 124 GB。卸载不碰 `nvidia_drm`/`nvidia_modeset`,显示和 SSH 会话都不受影响;之后跑 `gpuclk` 自检 CUDA 完全正常(读数与卸载前一致)。普通 CUDA runtime(不用 managed memory)**不会**自动重载 nvidia_uvm。

**归因方法学:** 同一批命令里既跑了 `drop_caches=3` 又卸了 uvm,但两者可分离 —— `drop_caches` 只把 buff/cache 转成 free、动不了 `used`,所以 `used` 掉的那 78 GB 全部来自 uvm。**注意 `drop_caches` 对这个问题完全无效**,内核自己就认为那 78 GB 不可回收(`MemAvailable` 里不含它)。

**排查时的误导信号(全部指向"没问题",但实际有 78 GB 被占):** nvmap iovmm clients 全 `0K`;nvmap 的 `pagepool`/`stats`/`handles_by_pid` debugfs 节点**全空**;`nvidia_uvm` 的 **refcnt = 0**(无打开的 context ≠ 没占内存);`nvidia-smi --query-gpu=memory.*` 返回 `N/A`(Thor 上没实现,和时钟一样,见 [thor-gpu-freq-control](thor-gpu-freq-control.md));zone managed 页 ×4KB 正好等于 MemTotal(排除启动隐藏保留);HugePages 0、CMA 512MB、Slab 954MB、Shmem 5.7MB 都干净。`/proc/buddyinfo` 精算能确认内存是真被分配走了而非统计错误。

**Why:** 只看 `free` 的 `used` 会以为有进程在吃内存;只看 refcnt/debugfs 会以为驱动没占。规划大模型能否装下时若按残余的 40 GB 算会严重低估可用量 —— 之前 Qwen3.6「只有 NVFP4 版才装得下」的结论可能就是被这个占用污染的(见 [qwen36-porting-facts](qwen36-porting-facts.md)),值得在干净内存下重测。

**How to apply:** 跑大模型/profiling 前先 `free -g` 看 `used`;若 `used` 远大于进程 RSS 合计(`ps -eo rss --no-headers | awk '{s+=$1} END {print s/1048576" GB"}'`),就 `sudo modprobe -r nvidia_uvm`。容器化 vLLM 跑完退出后尤其要查。相关选型见 [moe-suits-thor](moe-suits-thor.md)。
