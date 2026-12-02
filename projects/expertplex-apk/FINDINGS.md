# ExpertPlex APK 移植到 RTX 5090 (sm_120) — 实测结论

日期 2026-08-12 · 论文 arXiv 2607.18002 · 机器 RTX 5090 (sm_120, 170 SM, CUDA 13.2)
源码 `~/claude_fa_test/apk/{p1_caps.cu, p2_apk.cu}`

---

## 一、硬件前提:全部满足(这是好消息)

APK 抢占协议依赖的每一个 CUDA 特性,在 sm_120 上都**功能性验证通过**(不是查 attribute,是跑通并校验数据):

| 能力 | 结果 | 证据 |
|---|---|---|
| CTA cluster | PASS | `mov.u32 %%cluster_ctarank` + `barrier.cluster.*` |
| **DSMEM 跨 CTA 读** | **PASS** | `mapa.shared::cluster` + `ld.shared::cluster` 读到 peer 的 `0xA001` |
| cluster 最大尺寸 | **16** | cs=2/4/8/16 全部 launch+sync 成功;>8 需 `NonPortableClusterSizeAllowed` |
| TMA 1-D bulk | PASS | 1024/1024 word 逐字节正确 |
| **TMA multicast** | **PASS** | 2-CTA cluster 双方各自校验 0 mismatch |
| 全 GPU 驻留 | PASS | 2040 CTA / 170 SM 同时驻留,12 blocks/SM |
| host→device flag | PASS | 500/500 观测到 `ld.global.acquire.sys` |
| 3 秒长 kernel | PASS | 无 watchdog/TDR |
| CUDA Graph replay | PASS | capture + 5 次 replay |
| mbarrier 跨 warp | PASS | warp0 写 → 末 warp 读到 `0xB0B` |

**结论:APK 的两级 fan-out 协议(system-scope PP → per-cluster device-scope p_i → DSMEM 广播)
可以在 5090 上原样实现,无需降级。** 这不是显然的——GeForce Blackwell 砍了很多数据中心特性。

注:`.multicast::cluster` 在 sm_120 上编译时 ptxas 给 advisory,说该特性应用于
`sm_90a/sm_100a/sm_103a/sm_110a/sm_110f`,在 sm_120 上"未来架构性能可能显著降低"。
功能正确,但性能不保证。**注意它的列表里有 sm_110a/f = Jetson Thor。**

### 顺带修正的环境事实
- 5090 实测主频 **2.554~2.560 GHz**(报告 2.467,偏差 3.5%)
- `MaxSharedMemoryPerBlockOptin = 101376 B (99 KB)`,`PerSM = 102400 B`
- CUDA 13.2 又删了 `cudaDeviceProp::computeMode` 和 `cudaDevAttrPersistingL2CacheMaxSize`
  (后者改名 `cudaDevAttrMaxPersistingL2CacheSize`)。加上此前已知的 `clockRate` 被删。
- **`#include <cooperative_groups.h>` 在 nvcc 13.2 + gcc 9/11 下直接编译失败**
  (`'::cuda' has not been declared`,cccl stub 生成阶段炸)。必须用裸 PTX 写 cluster/DSMEM。
  这反而更贴近论文的实现方式。

---

## 二、核心实测结果:抢占延迟有 ~9.5 us 硬地板

APK 原型:一个持久 kernel(504 CTA / 252 cluster / 42 SM)同时服务模拟的 prefill 与 decode,
host 写 PP 触发抢占。`toFirst` = 从 CTA0 观测到新 decode op,到第一个 decode tile 开始执行。

```
tile_us  toFirst50  toFirst90  toFirstMax  fanout50   epoch50   pre/tile
1.0      31.008     38.144     169.344     96.032     118.496   31.16
2.0      29.376     129.376    142.976     75.072     109.824   14.72
5.0      14.272     27.072     132.256     59.424     72.192     2.85
10.0      9.984     10.880      12.320      0.000     66.592     1.00
19.5      9.152     10.976      12.288     52.288     76.096     0.47
50.0      9.984     13.792      17.792     50.080     63.968     0.20
```

**读法:**
- **tile ≥ 10 us:抢占延迟稳定在 9.2–10.0 us,p90 ≈ 11 us,max ≤ 18 us。非常干净。**
- **tile ≤ 5 us:均值恶化到 14–31 us,尾部炸到 132–169 us。**
- 交叉点在 tile ≈ 10 us,此时 `抢占延迟 / tile 时长 = 1.00`。

**机制解释(`epoch50` 列是关键):** CTA0 的轮询周期是 64–118 us,远大于 tile 时长。
因为 CTA0 除了轮询还要领 tile 干活,而且每轮要写 252 个 per-cluster device-scope word,
fan-out 本身耗 50–96 us。tile 越小,这个 O(n_clusters) 的固定成本占比越大。

### 这是论文没给的一条曲线,也暴露了一个真实设计约束

论文报 H800 上 tile 边界间隔 **2.2–25.3 us**,并宣称抢占延迟 = 一个 tile 时间 + 一个 check epoch。
但在 sm_120 上,**fan-out 的 O(n_clusters) 成本落在 CTA0 的关键路径上**。H800 132 SM,
cluster 数量少;5090 170 SM 全开会有 1020 个 cluster,CTA0 每轮要写 1020 个 word。

**优化方向(尚未实现):**
1. CTA0 专职调度,不领 tile —— 直接砍掉 epoch 里的 tile 执行时间
2. fan-out 改成树形/分层,把 O(n) 降到 O(log n)
3. 用 cluster 内 leader 二次分发,减少 CTA0 的写入次数

---

## 三、复现了 head-of-line blocking,而且比论文更极端

第一次尝试只得到 2.13×(论文 13.79×),原因是我的 prefill CTA 只跑 40 个 tile 就退出,
CTA 一退 decode 立刻补位。改成论文的形状——**单个驻留 CTA 持有 SM 毫秒级**
(他们的 16K-token prefill GEMM 跑 1.8–2.9 ms,而 decode GEMM 只有 17.7–34.7 us)——之后:

### 优先级流:完全无法隔离,延迟线性跟随 prefill 剩余时长

```
独占 decode p50 = 11.52 us

hold_ms   decode_p50   decode_p90   decode_max   x_exclusive
0.1        11.84        12.51        12.58        1.03x
0.5       257.82       258.91       266.59       22.38x
1.0       757.82       758.88       760.00       65.78x
2.0      1758.08      1758.98      1759.04      152.61x
5.0      4757.98      4760.19      4760.32      413.02x
```

decode 延迟 ≈ prefill 剩余时长 − 0.24 ms,几乎完美线性。
**机制确证:CUDA 流优先级只影响派发顺序,无法驱逐已驻留的 CTA。**
论文报的 13.79× 对应他们 prefill 长度下的某一个点;**在 5090 上 prefill 持有 1 ms 就到 65.8×,
5 ms 到 413×。论文那个数字不但成立,而且是保守的。**

### APK:27.8 us 封顶,与 prefill op 长度完全解耦

```
APK decode op (16 tiles) 在持续 prefill 下完成:
   p50=27.81  p90=30.66  max=32.83 us
   vs 独占 11.52 us -> 2.41x
```

同等对抗负载下的直接对比:

| prefill op 长度 | 优先级流 decode | APK decode | APK 优势 |
|---|---|---|---|
| 1 ms | 758 us | ~28 us | **27×** |
| 2 ms | 1758 us | ~28 us | **63×** |
| 5 ms | 4758 us | ~28 us | **171×** |

**这是本次实验最有价值的一行:APK 的 decode 延迟不随被抢占 op 的长度增长。**
这正是论文 tile 级抢占的核心论点,在 sm_120 上独立复现成功。

差距分析:APK 的 2.41× 高于论文的 1.08×(8% 开销)。原因已定位——
**CTA0 每轮要写 252 个 per-cluster device-scope word,fan-out 耗 50–96 us**(见第二节)。
这是 O(n_clusters) 的固定成本,论文在 H800 上 cluster 数更少所以不显著。**这是下一步优化目标。**

---

## 四、诚实的边界:哪些做不了

三台/四台机器的现实:
- 5090 sm_120 · 单卡 · 无 IB
- Thor sm_110 · 单卡 · 无 IB · 统一内存
- Orin sm_87 · 单卡 · 无 IB · **Ampere,无 cluster/DSMEM/TMA**
- 4× RTX 3090 sm_86 · **P2P 全部 CNS(chipset not supported)** · 无 IB

因此:
- **§5 全部做不了**:attention-initiated 单边 RDMA dispatch/combine、分层 prefill 路径、
  IB virtual lane 隔离 —— 没有 RDMA 网卡,3090 之间连 P2P peer store 都不通。
- **§6.1/6.3 的多节点 placement optimizer 做不了**:没有多实例可编排。
- **DeepGEMM 底座不能直接用**:sm_120/sm_110 没有 wgmma,sm_86/sm_87 更没有。
  真做 MoE GEMM 需要另找底座(CUTLASS SM120 collectives / Triton persistent matmul),
  这块尚未调研完(调研 agent 被 rate limit 打断)。
- 5090 的 99KB smem opt-in 是硬约束(H100 是 228KB)。此前 nccl_ep 的 LL combine kernel
  就是撞死在这堵墙上。

**能做且已经在做的:§4 的 APK 机制 + §6.2 的 tile 级延迟模型。** 这恰好是论文的核心贡献。

---

## 五、优化实验:fan-out 不是瓶颈(我之前的归因是错的)

基于第二节的观察(fan-out 耗 50–96 us),做了两个优化并做变体消融
(`p3_apk_opt.cu`,同一 kernel 内 runtime 切换):

- **OPT-A dedicated**:调度 cluster 不领 tile。注意**必须整个 cluster 专职**,
  只让 CTA0 专职无效 —— CTA0 与 peer 之间有 `barrier.cluster`,peer 还在跑 tile 的话
  CTA0 照样阻塞在 barrier 上,想省掉的成本原样回来。
- **OPT-B broadcast**:把 n_clusters 个 device-scope word 压成**一个** word `(stop|q)`,
  各 cluster leader 用 `cluster_id < q` 自行推导相位。O(n) → O(1)。

```
variant      toFirst50  toFirst90  toFirstMax  fanout50  epoch50  retire50
baseline     12.832     13.856     14.336       0.000    75.360   34.656
+dedicated   13.280     14.944     24.320      68.384    56.352   37.024
+broadcast   12.352     13.728     37.152      10.144    34.112   32.992
+both        12.256     24.672     26.528      24.128    17.472   33.984
```

**优化在它的直接目标上是成功的:epoch 从 75.4 → 17.5 us,砍掉 4.3×;
fan-out 从 ~68 → 10 us。**

**但抢占延迟几乎没动(12.83 → 12.26 us),decode 开销只从 3.25× 降到 2.81×。**

```
decode 完成时间 vs 独占(独占 11.78 us):
baseline 38.24us = 3.25x | +dedicated 3.05x | +broadcast 2.82x | +both 2.81x
```

### 结论:瓶颈不在 fan-out,第二节的归因是错的

epoch 降 4.3× 而抢占延迟纹丝不动,说明剩下的 ~12 us 是别的东西。

**我当时猜是"跨 SM 一致性硬件下限",这个猜测随后被直接测量否证了(见下节)。**

最优变体下重测 tile 时长扫描,曲线形状与 baseline 相同,拐点仍在 10 us:
```
tile_us  toFirst50  toFirst90  epoch50  pre/tile
1.0      42.240     88.544     59.808   42.32
2.0      41.824     62.784     66.432   20.87
5.0      24.352     48.160     44.960    4.88
10.0     12.384     13.248     17.216    1.24
20.0      8.832     22.400     21.792    0.44
50.0      8.032     15.296     18.624    0.16
```

### 与论文 1.08× 的剩余差距:原因不同,不要继续优化协议

2.81× vs 论文 1.08×。但这个差距**不是协议开销造成的**:论文的 decode 开销是在**真实 GEMM**
里测的,单 tile 有几十微秒实打实的 Tensor Core 计算,~12 us 的协议延迟被摊薄到几个百分点;
我的合成 tile 只有 10 us,12 us 协议延迟就占了一半以上。
**要逼近 1.08× 必须接真 GEMM,继续调协议已经没有收益。**

---

## 六、微基准否证了"硬件下限"的猜测(`p4_coherence.cu`)

直接测量组成抢占路径的每个原语,而不是继续猜:

```
=== 跨 SM flag 传播(单向,ns)===
mode                   p10   p50   p90   max     SMs
release/acquire.gpu    256   512   512   512     SM0->SM1
relaxed.gpu            256   256   256   512

=== DSMEM cluster 内广播(ns)===
dsmem leader->peer     256   256   256   256

=== 单个全局计数器 atomicAdd 单次成本(ns)===
CTA数:   1    2    8    32    128   252   504
ns:      3    3    3    12    47    94    181
```

**抢占地板是 12000 ns,而跨 SM 传播只有 512 ns —— 差 23 倍。
上一节"~12 us 是硬件一致性下限、软件优化不掉"的说法是错的,已被否证。**

真正的线索在 E2 曲线的**反向形状**:tile 越小抢占越慢(1us→42us,50us→8us)。
tile 小 ⇒ 单位时间循环次数多 ⇒ 领 tile 的 atomicAdd 争用越重;
而且原型有个真实缺陷:decode 队列取空后 CTA 不做任何工作就立刻回头再 atomicAdd,
退化成纯自旋锤计数器。

### 但按这个思路做的"分片计数器"优化失败了,并且我写出了 bug

```
variant      toFirst50  toFirst90  toFirstMax  epoch50  retire50  vs独占
baseline     11.520     12.320     12.416      67.136   28.832    2.58x
ded+bcast     7.680     15.872     16.608      13.984   31.136    2.58x
+shard only   9.888     11.808     78.432      66.784   78.400    6.82x  <- 恶化
all three    <0 样本>                                              <- 跑不出来
```

**Bug**:分片映射 `t = atomicAdd(&shard[sh],1)*NSHARD + sh`,而 decode 只有 16 个 tile、
却分了 32 片。分到 shard≥16 的 cluster 第一次领就得到 `0*32+16 = 16` ≥ decode_tiles,
直接判定队列空;叠加 dedicated 后偏移再变,部分 tile 永远无人认领 → decode op 永不完成 → 0 样本。

**思路本身也是错的**:tile 空间只有 16 个,分 32 片没有意义。这个优化应当撤销。

**目前最优仍是 `ded+bcast`:抢占延迟 p50 = 7.68 us(baseline 11.52),epoch 13.98 us。**
decode 完成时间与 baseline 持平(2.58×),再次印证瓶颈在合成 tile 太短,不在协议。

---

## 七、Tensor Core 路径:sm_120 反而是 APK 的"原生"架构

我一度把"GEMM 底座"列为待调研,这是错的 —— **2026-08-07 的三设备量化实测已经解决了这个问题**
(交付物为 CuTe-LLM 三设备框架，不在本仓库中)。5090 上 **NVFP4 v16+E4M3 实测 1169 TFLOPS**
(vs bf16 193,5.95×),CUTLASS 4.4.2 / 4.6.0.dev0。底座已经有了,不需要重新调研。

### 独立复现:tcgen05 在 sm_120 和 sm_110 上都不可用(ptxas 逐条报错)

```
sm_120a: Instruction 'tcgen05.alloc' not supported on .target 'sm_120'
         Feature '.cta_group::1' not supported on .target 'sm_120'
         (dealloc / relinquish_alloc_permit 同样)
```

**踩坑**:Thor 上 `-arch=sm_110a` **无效** —— nvcc 会把 `a` 后缀丢掉,ptxas 收到裸 `sm_110`
然后报 "not supported on .target 'sm_110'",看起来像硬件不支持。
必须写 `-gencode=arch=compute_110a,code=sm_110a`。`-arch=sm_101a` / `-arch=native` 都不行。
(ptxas 支持列表里确实有 `sm_110/sm_110a/sm_110f`。)

### 这件事对 ExpertPlex 的方法有效性提出了一个论文没讨论的问题

| | 累加器位置 | 对 APK tile 边界抢占的含义 |
|---|---|---|
| **SM90**(论文的 DeepGEMM) | 寄存器(wgmma) | tile 边界上累加器已死,无共享资源需释放 |
| **sm_120**(5090) | **寄存器**(`mma.sync…block_scale`) | **与论文同构**,抢占路径干净 |
| **sm_100 / sm_110**(B200 / Thor) | **TMEM**(`tcgen05.mma`) | TMEM 是每 SM 显式分配的**有限**资源;两 phase 的 CTA 要空间复用同一 SM,各自都需占 TMEM;且异步 MMA 在 tile 边界须等完成 |

**推论(尚未验证,见下):ExpertPlex 的抢占设计是"寄存器累加器"形状的。
它移植到 sm_120 是同构的;移植到 tcgen05/TMEM 架构可能撞上结构性障碍 ——
而 tcgen05 正是数据中心 Blackwell(B200)的方向。**

这比"统一内存上 flag 语义"更有价值:它质疑的是论文方法的**前瞻有效性**,不是移植细节。

### 但我没测出来 —— `p6_tmem.cu` 的结果不可信,不作为结论

```
Q1: ncols 32/64/128/256/512 全部 cudaSuccess,但 base_addr 全是 0x00000000
Q2: "both_allocated=2/2" 是假阳性 —— 两个 CTA 落在 SM0 和 SM1(不同 SM),
    且两个 base 都是 0,等于都没真拿到
Q3: cudaErrorLaunchFailure
```

三个缺陷:(a) `tcgen05.alloc` 写入 shared 的地址没被正确读到(可能缺 `tcgen05.wait::alloc`
或 smem 可见性 fence);(b) 没有强制两个 CTA 同 SM,测的是跨 SM,问题本身没被触及;
(c) realloc 循环崩溃。**要测对得先解决 alloc 结果读取,并用大 grid + smid 配对来找同 SM 的 CTA 对。**

---

## 八、Thor(sm_110)跨架构实测

同一套源码,编译参数 `-gencode=arch=compute_110a,code=sm_110a`。

### 能力矩阵:全部 PASS,但三处关键差异

| | 5090 sm_120 | **Thor sm_110** | 影响 |
|---|---|---|---|
| cluster 最大尺寸 | **16** | **8**(cs=16 报 `cudaErrorInvalidClusterSize`) | fan-out 扇出度上限 |
| smem opt-in | 99 KB | **227 KB**(2.3×) | Thor 能装 H100 级 tile |
| `HostNativeAtomicSupported` | 0 | **1** | 统一内存 |
| `integrated` | 0 | **1** | iGPU |
| AsyncEngineCount | 2 | 1 | |
| 实测主频 | 2.554 GHz | **1.5749 GHz** | 报告值 1.049 GHz 是假值 |
| L2 | 96 MB | 32 MB | |

`sm_110a` 编译**无 advisory**,裸 `sm_110` 有 —— Thor 是 TMA multicast 的原生 target。
**踩坑:`-arch=sm_110a` 无效**,nvcc 丢掉 `a` 后缀,ptxas 收到裸 `sm_110` 后报
"not supported",看起来像硬件不支持。必须用 `-gencode=arch=compute_110a,code=sm_110a`。

### 信号原语:DSMEM 是 5090 的 8 倍快,全局传播反而更慢

```
                        5090        Thor       Thor/5090
跨 SM release/acquire    512 ns     928 ns      1.8x 慢
跨 SM relaxed            256 ns     544 ns      2.1x 慢
DSMEM leader->peer       256 ns      32 ns      8x 快   <--
atomicAdd @252 CTA        94 ns     166 ns      1.8x 慢
```

**这是本次最有价值的跨架构发现:DSMEM 广播 vs 全局 word 的比值,
Thor 是 29×(928/32),5090 只有 2×(512/256)。
论文两级 fan-out(用 DSMEM 广播代替每 CTA 读全局)在 Thor 上的收益是 5090 的 14 倍。**

论文在 H800 上论证这个设计时给的理由是"避免 system-scope 访问";Thor 的数据给出了
一个更强的、架构相关的理由 —— 统一内存 SoC 上全局一致性更贵而 DSMEM 极便宜,
两级结构的价值被放大。

### APK 抢占延迟:Thor 在小 tile 上比 5090 快 5 倍

```
tile=1us   Thor: toFirst50=5.31/5.47/5.92 us (三次)   pre/tile=5.5
           5090: toFirst50=31.0 us                    pre/tile=31.2
tile=2us   Thor: 6.08 us                              pre/tile=3.05
           5090: 29.4 us                              pre/tile=14.7
```

原因是复合的:Thor 只有 48–120 个 cluster(5090 是 252),fan-out 是 O(n_clusters);
再叠加 DSMEM 快 8×。**Thor 的 fanout50 只有 15 us,5090 是 50–96 us。**

### 未解决:Thor 上第二次启动持久 kernel 必失败

```
第一档(tile=1us)正常且三次高度一致
第二档起 100% cudaErrorLaunchFailure "unspecified launch failure"
与 SM 比例(0.1/0.25/0.5/1.0)、tile 大小均无关;5090 上连续 6 次无问题
```

排查已排除:memcheck 0 error、synccheck 0 error(barrier 用法合法)、
"CTA0 被饿死"假设(满 GPU 反而更早崩,否证)。
**我试过给 leader 加独立 deadline 兜底,这是个错误的修法并且被实测否证**:
leader 一旦 `break` 就不再发 `barrier.cluster.arrive`,同 cluster 的 rank 1 永远等在
barrier 上 → 3/3 崩溃。已回退,并在源码里写明为什么不能这么做。
**唯一安全的退出是 CTA0 统一广播 —— kernel 的 liveness 按设计就依赖 CTA0。**

剩余嫌疑是统一内存上 host-mapped 指针在 kernel 生命周期之间的重用限制(未证实)。
绕法:每档重新 `cudaHostAlloc`,或每档 fork 一个新进程。**尚未验证。**

---

## 九、决定性结果:真实 NVFP4 tile = 26–79 us,APK 在 sm_120 上成立

前面所有实验的 tile 都是合成 FMA 链。真正的判据是**真实 GEMM 的单 tile 时长**:
它必须显著大于抢占协议开销(实测 8–12 us),否则协议比它调度的活还贵。

用 CuTe-LLM 框架的 `NVFP4Linear`(TILE=(128,128,128), SF_VEC=16)实测,
单 tile 时长 = 墙钟 / ceil(tile 数 / 170 SM):

```
shape                     M      N      K   tiles  waves   total_us  per_tile_us   TFLOPS
4096^3 (headline)      4096   4096   4096    1024      7      200.7        28.67    684.8
qkv    M=2048          2048   4096   4096     512      4      108.4        27.10    633.9
gate/up M=2048         2048  12288   4096    1536     10      261.6        26.16    788.0
down   M=2048          2048   4096  12288     512      4      300.1        75.03    687.0
gate/up M=512           512  12288   4096     384      3       79.1        26.35    651.9
gate/up M=128           128  12288   4096      96      1       79.1        79.14    162.8
decode M=128            128   4096   4096      32      1       78.9        78.87     54.5
```

**全部 ≥ 10 us 拐点。协议开销占比 10%–31%。**

### 与论文对比:sm_120 的 tile 比 H800 还大,这是有利条件

论文 H800 tile = **2.2–25.3 us**;sm_120 实测 = **26–79 us**。
原因是 5090 没有 wgmma/tcgen05,warp 级 `mma.sync` 每条指令做的活少,
凑满一个 128×128×128 tile 需要更多指令、更长时间。
**这个"架构劣势"反过来让固定的抢占协议开销被摊得更薄。**

### 两个必须说清的口径问题

1. **TFLOPS 685 而非 1169**:我测的是 `NVFP4Linear.forward()` 全流程
   (含激活量化 + pack + SF swizzle),1169 是纯 kernel。
   框架自己的开销分解也印证:kernel 64.4us vs forward 326us(M=512)。
   **对 APK 而言 forward 才是正确口径**,持久 kernel 要吃完整流程。
2. **decode M=128 只有 54.5 TFLOPS**:M=128 pad 到 tile_m 后只有 32 个 tile,
   1 个 wave 只用掉 32/170 = **19% 的机器**。
   **这正是 ExpertPlex 要解决的问题本身** —— decode 严重欠占用,
   所以才需要 prefill 来填满剩余 SM。本次测量无意中复现了论文的动机。

---

## 十、真实 tile 尺寸下的 APK:抢占协议完美,但我三次改错了方向

在真实 tile 时长(26/28.7/79 us)下重跑 APK 协议,并把端到端数字**分解**成
`notice`(标志被某个 CTA 在 tile 边界看到)和 `run`(16 个 decode tile 真正执行):

```
                       excl_us  apk_p50   notice   run      workers  x_excl
v1 抢占式(atomicAdd)    23.74   606.30    1.31     497.28   16       25.54x
v2 静态绑定 stride=12   22.18   3058.72   1.63     2633.98  16      137.93x
v3 静态绑定 consecutive 22.11   4623.49   2.34     4607.87  16      209.09x
```

### 唯一确定的好结论:抢占本身只要 1.3–4.2 us

`notice` 三个版本、三种 tile 时长下都是 **1.3–4.2 us**,且**不随 tile 时长变化**。
比合成 tile 版本测出的 8–12 us 还好一个数量级。
**去掉两级 fan-out、每个 CTA 直读一个 device-scope word,这个简化是成立的**
(依据:实测单次 device-scope 读 512 ns,对 26 us 的 tile 占 2%)。

### 三次改动全部让结果更糟 —— 我在错误的方向上打补丁

`notice` 一直很好,而 `run` 从 497 → 2634 → 4608 单调恶化。
**`run` 是 tile 的执行时间,与抢占协议无关。我一直在改抢占逻辑,而问题从头到尾在别处。**

`run = 4608 us / 16 tile / 26 us = 每个 tile 慢 11 倍`。原因:
**那 488 个跑 prefill 的 CTA 一个都没停。** 它们和 16 个 decode CTA 争抢同一批 SM 的执行单元。

**论文的 SM 预算 q 的语义是"把 SM 划给 decode,prefill 让开",
而我实现成了"额外挑 16 个 CTA 做 decode",prefill 照跑。这是从一开始就搞错的语义。**

### v4/v5:修掉观察者效应 + 实现 prefill 让路,48× —— 但仍未收敛

```
                          excl_us  apk_p50   notice   run      workers  x_excl
v4 修观察者效应+让路        24.80   1198.50   1.82     1172.77  15       48.33x
```

两处修正都是真实的 bug:

1. **观察者效应(这是 v2/v3 崩坏的真凶)**:`t_seen` 的 `atomicCAS` 原来在
   phase 保持 DECODE 期间**每轮循环都执行**。488 个未绑定 CTA 以 ~1us 周期锤同一个地址,
   即每毫秒数十万次竞争原子操作(实测竞争 atomicAdd @504 CTA = 181 ns),
   直接饿死同 SM 上的 decode tile。
   **v1 之所以侥幸没事,是因为它的门额外带了 `first_flag == 0`,而 bound CTA 几乎立刻置位;
   我把这个"多余"条件当 bug 修掉,才引爆了问题。** 改成每 CTA 每 epoch 只 CAS 一次。
2. **prefill 未让路**:decode 期间未绑定的 CTA 仍在领 prefill tile。
   论文的 q 语义是"SM 划给 decode、prefill 让开",已改为在 tile 边界 yield。

**v4 仍有 `workers=15`**:`mine = blockIdx.x < decode_tiles` 把 CTA 0 也算进去,
而 **CTA 0 同时是 publisher** —— 它在同一轮里先发布新 epoch、再走绑定判据,
但 `my_epoch_seen` 是循环开头读的,于是 CTA 0 本轮拿旧值、下一轮才领 tile。
改成绑定 CTA 1..16 后 `workers=16` 正常。

### v6:workers 修好了,但暴露出脚手架的根本缺陷 —— 停止迭代

```
                       excl_us  apk_p50   notice   run      workers  x_excl
26us  tile              24.70   1195.23   4.29     1000.48  16       48.38x
28.7us tile             23.78   1243.78   18.34     995.26  16       52.31x
79us  tile              58.62   1203.33   4.13     1021.63  16       20.53x
```

**`run` 稳定在 ~1000 us,且 26us tile 与 79us tile 的执行时间完全相同(1000 vs 1022)。
这在物理上不可能是 tile 执行时间 —— 它是一个与 tile 无关的固定 ~1 ms 成本。**

几乎肯定来自 host 侧:翻 phase 前的 `usleep(2000)`,以及 host 轮询 `t_retire` 的
未节流忙等循环。**这个脚手架测的是 host↔device 往返,不是 GPU 调度行为。**

**在这个脚手架上连续迭代 6 轮,每轮都在修自己引入的 artifact
(观察者效应、SM 映射假设、publisher/worker 重叠)。按判断停止 —— 
继续打补丁只会得到更精致的错误答案。**

正确的下一步不是第 7 版脚手架,而是**去掉 host 参与**:
让 decode op 由 GPU 端自己入队(device-side 生产者),
或直接接进 CUTLASS kernel 用 CUDA event / nsys 测,而不是用 host 时间戳算延迟。

### 有效结论(与脚手架缺陷无关)

| 结论 | 证据 | 可信度 |
|---|---|---|
| 抢占通知 = **1.7–4.3 us**,不随 tile 时长变化 | 6 个版本、3 种 tile 时长一致 | **高** |
| 去掉两级 fan-out 可行(每 CTA 直读 device-scope word) | 单读 512ns / 26us tile = 2% | **高** |
| 真实 NVFP4 tile = 26–79 us,远大于协议开销 | `tile_time.py` | **高** |
| CUTLASS SM120 kernel 本身已是 persistent + tile 调度器 | 源码 line 681/755/1100/1109/1179 | **高** |
| 5090 的 blockIdx→SM 映射是广度优先 | `smid_map.cu` | **高** |
| **decode 端到端开销(48×)** | 含 ~1ms host 侧固定成本 | **不可用** |

**核心判断没变:抢占机制本身在 sm_120 上是廉价且可行的
(1.7–4.3 us 通知 vs 26–79 us 真实 tile = 2%–16%)。
无法给出的是可信的端到端 decode 开销数字 —— 那需要换测量方法,不是换协议。**

### 顺带测掉一个我没验证就用了的假设(smid_map.cu)

v2 假设"按 blocks-per-SM 跨步取样 = 一 CTA 一 SM"。实测 5090 的真实映射:
```
blockIdx: 0->SM0  1->SM1  2->SM22  3->SM23  4->SM44 ...
stride-by-12  取 42 个 CTA → 只落 40 个不同 SM   假设 BROKEN
consecutive 0..41 → 42 个不同 SM               正确
```
GPU 是**先广度铺满所有 SM 再回填第二轮**。另外 `grid=504` 实际覆盖 **170 个 SM**,
我那个 `sm_frac` 参数从未真正限制过 SM 使用范围 —— 之前所有"用 25% SM"的说法都是错的。

**教训:这是本轮第二次"未验证的假设直接写进 kernel"(第一次是 Thor 上给 leader 加
独立 deadline)。凡是涉及硬件调度行为的前提,必须先写 10 行探针测出来。**

---

## 十一、下一步(按证据价值排序)

1. **把 APK 的合成 tile 换成 CuTe-LLM 里已实测 1169 TFLOPS 的 NVFP4 GEMM**(最高优先级)。
   底座现成,在 `CuTe-LLM-三设备/cute_llm`。合成 tile 是当前所有剩余差距的根源:
   真 tile 有几十微秒 Tensor Core 计算,会把 ~8 us 协议延迟摊薄到个位数百分比,
   才能和论文的 8% 直接对话。
   **注意 CUTLASS warp-specialized 循环要求两个 warp group 同步跳过才能保持 barrier 一致**
   —— 和本原型 cluster barrier 的 uniform-exit 是同一类不变量(我已经踩过:发散 break 直接崩)。
2. **测清 TMEM 是否掐死 tcgen05 架构上的空间复用**(第七节,当前证据不可信)。
   这是四台机器上唯一能产出**对论文方法前瞻性质疑**的实验,价值高于单纯移植。
3. **撤销分片优化**,保留 `ded+bcast`。
4. **green context 基线**:论文报 Green Context 让 prefill 慢 4.07×。5090 上尚未测。
5. Thor 上跑 APK 本身(统一内存的 system-scope flag 语义)—— 优先级低于 2,
   因为 2 的问题更本质。

### 已知的外部风险
- Triton PR #9734 "Fix PTX codegen segfaults on consumer Blackwell (sm_120)"
  **合入后次日被 revert** —— 若走 Triton 路线,sm_120 稳定性必须先实测,不能假定可用。
  (但既然 CUTLASS NVFP4 路径已实测 1169 TFLOPS,没必要走 Triton。)
3. **跨架构 Thor(sm_110)**:20 SM、统一内存。统一内存 SoC 上 system-scope flag 的语义
   可能结构性不同 —— 论文完全没覆盖,是这批机器**最可能产出新知识**的角度。
   注意 ptxas advisory 明确把 `sm_110a/sm_110f` 列为 TMA multicast 的推荐 target。
4. **真 GEMM 底座**:目前 tile 是合成 FMA 链。要接真矩阵乘需先解决 sm_120 无 wgmma 的问题
   (CUTLASS SM120 collectives / Triton persistent matmul / 手写 mma.sync),调研进行中。

---

## 七、可复现产物

RTX 5090 上的目录 `~/claude_fa_test/apk/`:
- `p1_caps.cu`     — 能力矩阵探测(纯 PTX,可移植到 sm_110/sm_87/sm_86)
- `p2_apk.cu`      — APK 原型 + 优先级流/满载对抗基线
- `p3_apk_opt.cu`  — 加两个优化的变体消融版
- `run2.log` / `run3.log` / `run4.log` — 三组数据的原始输出

编译:`/usr/local/cuda-13.2/bin/nvcc -arch=sm_120 -std=c++17 -O3 -lcuda -o p2_apk p2_apk.cu`
运行:`./p2_apk <SM占用比例> <kernel寿命秒>`,例如 `./p2_apk 0.25 60`

**运行注意**:持久 kernel 占满全部 170 SM 会拖垮 SSH/显示(实测踩过一次,连接被 reset)。
默认只用 25% SM,且 kernel 内置 `%globaltimer` 绝对 deadline 自杀机制,防止跑飞占死 GPU。
