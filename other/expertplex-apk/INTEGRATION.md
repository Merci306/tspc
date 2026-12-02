# 把 APK 抢占接进真实 NVFP4 kernel — 设计

目标 kernel:`dense_blockscaled_gemm_persistent_cooperative.py`
(`Sm120BlockScaledGemmKernel`,CuTeDSL,5090 上实测 forward 685 TFLOPS)

## 为什么这个 kernel 是对的载体

它**本身已经是持久 kernel**,自带 tile 调度器:

```python
line  681: tile_sched = utils.StaticPersistentTileScheduler.create(...)
line  684: work_tile  = tile_sched.initial_work_tile_info()
line  755: while work_tile.is_valid_tile:      # MMA warp group
line 1100:     tile_sched.advance_to_next_work()
line 1109: while work_tile.is_valid_tile:      # DMA warp group
line 1179:     tile_sched.advance_to_next_work()
```

不需要自己造持久 kernel —— ExpertPlex 的 §4 结构在这里天然存在,
缺的只是「tile 边界上读一个抢占标志并改变下一个 tile 的选择」。

## 三个硬约束(搞错任何一个都会挂死 GPU)

### 1. 两个 warp group 必须做出**完全相同**的决定

kernel 是 warp-specialized 的:MMA warp group(755)和 DMA warp group(1109)
**各跑一个 while 循环**,共享同一个 `tile_sched`。
DMA 组负责给 MMA 组喂数据,两者之间是 `mainloop_pipeline` 的 producer/consumer barrier。

**如果只有一个组跳过某个 tile,pipeline barrier 立刻失配 → 死锁。**

这和我在合成原型里踩的坑是同一类:
`p2_apk.cu` 里发散 break 直接把 kernel 搞崩;
Thor 上给 leader 加独立 deadline 导致 rank 1 永远等在 barrier 上(3/3 复现)。
**教训已经付过学费:抢占决定必须对所有参与同一组 barrier 的执行单元一致。**

做法:两个循环在**同一个相对位置**(tile 边界、`advance_to_next_work()` 之前)
读**同一个** device-scope word,不各自求值任何时间相关量。

### 2. 不能 break,只能**改变下一个 tile 的选择**

`advance_to_next_work()` 的实现是纯线性索引推进:

```python
self._current_work_linear_idx += Int32(advance_count) * Int32(self.num_persistent_clusters)
```

这意味着抢占**不需要退出 kernel**,只要让 CTA 跳到另一段 tile 空间即可 ——
正是论文「切换 phase 而非中止」的语义。

- 继续当前 phase:`advance_to_next_work()`(原样)
- 切到另一 phase:把 `_current_work_linear_idx` 指到该 phase 的 tile 区间

好处:accumulator 在 tile 边界已经 `fill(0.0)` 过、无状态要保存,
**无 checkpoint / 无重算** —— 与论文一致,也与 sm_120 累加器在寄存器这一事实契合
(见 FINDINGS §七:这正是 sm_120 比 tcgen05 架构更适合 APK 的原因)。

### 3. 标志必须是 device-scope,且每 CTA 每 tile 只读一次

实测代价(`p4_coherence.cu`,5090):

| 原语 | 延迟 |
|---|---|
| 跨 SM `release.gpu`→`acquire.gpu` | 512 ns |
| DSMEM leader→peer | 256 ns |
| atomicAdd @252 CTA | 94 ns |

真实 tile 是 **26–79 us**,一次 512 ns 的读**占比 0.6%–2%**。
所以这里**不需要**论文那套两级 fan-out(CTA0 → per-cluster p_i → DSMEM):
那个设计是为了摊薄 system-scope 访问,而在 26 us 的 tile 面前,
每个 CTA 直接读一个 device-scope word 已经足够便宜。

**这是本次移植相对论文的一个简化,依据是实测的 tile/开销比,不是猜测。**

## 实现步骤

1. `_compile()` 增加一个 `ctl` 指针参数(device global,host-mapped 可写)
2. 两个 while 循环各插入:tile 边界读 `ctl->phase`,决定
   `advance_to_next_work()` 还是跳转索引
3. host 侧提交两个 phase 的 tile 区间 + 翻转 `ctl->phase`
4. 测:decode op 在 prefill 满载下的完成时间 vs 独占

## 预期(基于已测数据)

| 量 | 已测值 | 来源 |
|---|---|---|
| 真实 tile | 26–79 us | `tile_time.py` |
| 抢占协议开销 | 8–12 us | `p3_apk_opt.cu` |
| 单次标志读 | 512 ns | `p4_coherence.cu` |
| **预期 decode 开销** | **1.1–1.5×** | 协议开销 / tile ≈ 10%–31% |

对照:论文 H800 上是 1.08×;合成 tile 版本是 2.58×(因为合成 tile 只有 10 us)。
**真实 tile 应当把这个数字拉回到接近论文的水平 —— 这是这一步要验证的假设。**
