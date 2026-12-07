---
name: thor-hung-process-timeslice
description: "Thor 上残留的挂死 GPU 进程会分时抢 GPU,同一 engine 实测慢 2.1×;测前必查 nvidia-smi compute-apps"
type: project
---

2026-12-02 在 Thor(<Thor 主机>)上发现 `/tmp/run_tcgen05b`(11-22 tcgen05 实验的二进制,见 [tcgen05-sync-granularity](tcgen05-sync-granularity.md))已挂 9 天 19 小时:状态 `Sl`、CPU 0%、wchan=`dma_fence_default_wait`(在等 GPU fence,kernel 卡在 GPU 上)。GPU 空闲时 `VDD_GPU` 仍有 9.8 W。

影响实测:某个 TRT engine 同参数(`--iterations=200 --warmUp=1000 --useSpinWait --noDataTransfers`,1575 MHz 已用 gpuclk 核实)从 9-11 的 **4.26 ms → 8.92 ms(2.1×)**,max 抖到 11.9 ms;Enqueue 反而正常(2.14 ms)—— 说明是另一个 context 在分时占 GPU,不是 CPU 问题。`gpuclk` 算出的 **MHz 仍是 1575**(clock64 在被切走时照样计数),但它的**单次 wall 从干净的 438 ms 翻到 924 ms** —— 看 wall 能发现,看 MHz 发现不了。

经用户同意 `kill -TERM` 后 1 秒退出,无需重启;复测该 engine 回到 4.18 ms / 239 qps,gpuclk wall 回到 438.1 ms。

**Why:** 跨 context 分时会让所有延迟/ncu/nsys 数据整体偏慢约 2 倍,且只看频率发现不了。

**How to apply:** Thor 上每次测性能前除了查频率([thor-gpu-freq-control](thor-gpu-freq-control.md)),还要跑 `nvidia-smi --query-compute-apps=pid,name --format=csv` 和 `ps -o etime,stat,wchan -p <pid>`;有残留进程先用一次已知基线(该 engine 4.26 ms)复测确认。自己跑 tcgen05/mbarrier 实验时给 kernel 加超时或 `timeout` 包一层,别留挂死进程。kill 这类进程前先征得用户同意(共享机器,通道回收失败要重启)。
