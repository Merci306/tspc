#!/usr/bin/env python3
"""多卡互联特性刻画 —— 为 NPU 互联设计取参考数据。

不测"TP 快不快",测**互联的哪个特性成为瓶颈**。三个问题:

  Q1 张量并行实际用的消息有多大?
     Qwen3.8-27B: hidden=5120, bf16。TP 的 all-reduce 在每层出现 2 次
     (attention out-proj 之后、MLP down-proj 之后),64 层 -> 每 token 128 次。
     单次消息 = batch x hidden x 2B。batch=1 时只有 10 KB —— **小得只剩延迟**。
     所以 decode 的 TP 代价是"128 次小消息的延迟累加",不是带宽问题。

  Q2 这条互联的延迟地板和带宽曲线长什么样?
     从 4KB 扫到 256MB。小消息段看延迟(与尺寸无关的那个常数),
     大消息段看有效带宽(bus bandwidth)。拐点就是"延迟主导 -> 带宽主导"的分界。

  Q3 拓扑层级差多少?
     这台机器 GPU0↔1 与 GPU2↔3 是 PIX(同 PCIe switch),跨对是 NODE(穿 host bridge)。
     同样 2 卡 all-reduce,{0,1} 与 {0,2} 的差值就是"跨一级拓扑"的代价。

方法学注意:
  * PCIe link gen 会**动态降频**,空闲时读到 Gen1 是假象 —— 必须在传输中采样。
  * GeForce 的 P2P 被驱动禁用,NCCL 只能走主机内存中转。脚本会把
    cudaDeviceCanAccessPeer 打出来,不靠假设。
  * 每个尺寸先预热再计时,取中位数;用 cuda event 计时而非墙钟。

用法(单机多卡,torchrun 起):
  torchrun --nproc_per_node=2 nccl_probe.py --tag PIX-0-1
  CUDA_VISIBLE_DEVICES=0,2 torchrun --nproc_per_node=2 nccl_probe.py --tag NODE-0-2
  torchrun --nproc_per_node=4 nccl_probe.py --tag ALL4
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import torch.distributed as dist


def human(n: int) -> str:
    for u, s in ((1 << 30, "GB"), (1 << 20, "MB"), (1 << 10, "KB")):
        if n >= u:
            return f"{n/u:.0f}{s}"
    return f"{n}B"


def peer_matrix(world: int, local_rank: int) -> list[list[int]]:
    """直接问驱动能不能 P2P,不靠假设。"""
    m = []
    for i in range(torch.cuda.device_count()):
        row = []
        for j in range(torch.cuda.device_count()):
            if i == j:
                row.append(-1)
            else:
                try:
                    row.append(int(torch.cuda.can_device_access_peer(i, j)))
                except Exception:
                    row.append(-2)
        m.append(row)
    return m


def bench_allreduce(nbytes: int, iters: int, warmup: int, dtype=torch.bfloat16):
    n = max(1, nbytes // dtype.itemsize)
    x = torch.ones(n, dtype=dtype, device="cuda")
    for _ in range(warmup):
        dist.all_reduce(x)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        dist.all_reduce(x)
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    del x
    torch.cuda.empty_cache()
    return times_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()

    if rank == 0:
        print("=" * 96)
        print(f"[{a.tag}] world={world}  "
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','(全部)')}")
        print(f"NCCL_P2P_DISABLE={os.environ.get('NCCL_P2P_DISABLE','(未设)')}  "
              f"torch={torch.__version__}")
        pm = peer_matrix(world, local_rank)
        print("cudaDeviceCanAccessPeer 矩阵(-1=自身):")
        for i, row in enumerate(pm):
            print(f"   GPU{i}: {row}")
        print(f"{'消息':>7} {'中位延迟':>11} {'最小延迟':>11} "
              f"{'算法带宽':>12} {'总线带宽':>12}")
        print("-" * 96)

    # TP 实际用到的尺寸(10KB 那档)刻意放在扫描里
    sizes = [4 << 10, 10 << 10, 32 << 10, 128 << 10, 512 << 10,
             2 << 20, 8 << 20, 32 << 20, 128 << 20, 256 << 20]
    rows = []
    for nb in sizes:
        t = bench_allreduce(nb, a.iters, a.warmup)
        med, mn = statistics.median(t), min(t)
        # 算法带宽 = 消息大小 / 时间;总线带宽 = 算法带宽 * 2(n-1)/n(ring all-reduce)
        algbw = nb / (med / 1e3) / 2**30
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            print(f"{human(nb):>7} {med*1000:9.1f} us {mn*1000:9.1f} us "
                  f"{algbw:9.2f} GB/s {busbw:9.2f} GB/s")
            rows.append({"bytes": nb, "med_us": med * 1000, "min_us": mn * 1000,
                         "algbw_GBs": algbw, "busbw_GBs": busbw})

    if rank == 0:
        # 小消息延迟地板:取最小两档的中位数
        floor = statistics.median([r["med_us"] for r in rows[:2]])
        peak = max(r["busbw_GBs"] for r in rows)
        tp_msg = 1 * 5120 * 2                      # batch=1, hidden=5120, bf16
        per_token = 64 * 2 * floor                 # 64 层 x 2 次 all-reduce
        print("-" * 96)
        print(f"小消息延迟地板(4~10KB 中位): {floor:8.1f} us")
        print(f"峰值总线带宽              : {peak:8.2f} GB/s")
        print(f"TP 单次消息(batch=1)     : {tp_msg/1024:8.1f} KB  <- 落在延迟主导区")
        print(f"推算每 token 的 TP 通信开销: {per_token:8.1f} us "
              f"(64 层 x 2 次 x 延迟地板)")
        print(f"  换算成 decode 上限        : {1e6/per_token:8.1f} tok/s "
              f"(仅通信,不含计算)")
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"tag": a.tag, "world": world, "rows": rows,
                           "latency_floor_us": floor, "peak_busbw_GBs": peak,
                           "tp_msg_bytes": tp_msg,
                           "per_token_comm_us": per_token}, f, indent=2)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
