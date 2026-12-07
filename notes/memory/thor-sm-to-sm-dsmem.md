---
name: thor-sm-to-sm-dsmem
description: "Thor 的 SM 间传输(cluster DSMEM)实测:183 cyc 延迟与 cluster 大小无关,聚合带宽线性扩展到 153 GB/s"
type: reference
---

2026-09-23 在 Jetson Thor(sm_110a,20 SM @1.575 GHz)实测 SM↔SM 传输。
通路是 Blackwell 的 **cluster 内分布式共享内存(DSMEM)** —— 同 cluster 的 CTA
可直接读写彼此 smem,**流量不经 L2/DRAM**。探针在 Thor
`~/claude_fa_test/deliverable/probes/`(clusinfo2.cu / dsmem.cu / dsmem_bw2.cu)。

## Thor 的 cluster 能力

    cudaDevAttrClusterLaunch    = 1
    MaxPotentialClusterSize     = 8
    实测可启动 cluster 大小      1 / 2 / 4 / 8   (16 被拒)

⚠️ `cudaOccupancyMaxPotentialClusterSize` 的 `launchConfig` **传 nullptr 会段错误**,
必须给合法的 gridDim/blockDim。

## 延迟:183 cyc,且与 cluster 大小无关

    本地 smem     29.1 cyc   18.4 ns
    cluster=2    183.0 cyc  116.2 ns   SM 0,1
    cluster=4    183.6 cyc  116.6 ns   SM 0,1,6,7
    cluster=8    182.5 cyc  115.9 ns   SM 4,5,10,11,16,17,18,19

**跨 SM 比本地 smem 慢 6.3×(+154 cyc ≈ +98 ns)。**
**关键:183 cyc 是固定的网络往返代价,不随 cluster 变大而升高** ——
所以 cluster=8 不比 cluster=2 贵,设计时可以放心用大 cluster。
(3 次复跑数字一致到 0.6 cyc。)

## 带宽:每对 CTA ~38 GB/s,聚合线性扩展

    单 CTA 读远端 63 KB   5298 cyc = 3364 ns  ->  19.2 GB/s per CTA
    本地 smem 同样负载     539 cyc            -> 188.5 GB/s
    -> DSMEM 约为本地 smem 的 1/9.8

    cluster=2   38.4 GB/s aggregate
    cluster=4   76.7 GB/s  (2 对)
    cluster=8  153.3 GB/s  (4 对)

对照同机:DRAM 241 GB/s、L2 实测 419-624 GB/s。
**cluster=8 的 153 GB/s 已接近 DRAM 量级,而延迟(116 ns)远低于 DRAM** ——
适合 CTA 间小批量交换,不适合当主存带宽用。

## ⚠️ 两个测量陷阱(都踩了,方法学可复用)

1. **「带宽」测出 14 GB/s,其实测的是延迟。**`acc += remote[i]` 形成单条依赖链,
   算下来每 word 230 cyc ≈ 183 cyc 的延迟。**必须用独立累加器打断依赖链** ——
   与 [tc-peak-measurement](tc-peak-measurement.md) 测 TC 峰值同一套路。
2. **NACC>1 反而更慢、cyc 精确翻倍。**我把索引写成
   `i = threadIdx.x*NACC; i += blockDim.x*NACC`,每线程连读 NACC 个相邻 word,
   warp 内访问不再合并、撞 bank 冲突。**NACC=1 才对。**
   判据:各 NACC 下每线程读的 words 数相同,时间却翻倍 → 必是访问模式退化,
   不是工作量变化。

**How to apply:** 想在 Thor 上做 CTA 间协作(如 split-K 归约、
跨 CTA 的 KV 共享),DSMEM 是可用的:延迟 116 ns 固定、cluster=8 聚合 153 GB/s。
但**单 CTA 只有 19 GB/s**,靠一个 CTA 拉远端数据会很慢,必须多 CTA 并发。

相关:[fa-fp4-runs-on-thor](fa-fp4-runs-on-thor.md)(同机的 TMEM/算力/带宽实测)、
[gpu-test-servers](gpu-test-servers.md)、[tc-peak-measurement](tc-peak-measurement.md)。
