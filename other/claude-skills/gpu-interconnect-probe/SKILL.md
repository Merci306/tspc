---
name: gpu-interconnect-probe
description: 刻画多卡 GPU 互联特性并量化张量并行(TP)的真实通信成本 —— 小消息延迟地板、带宽曲线拐点、拓扑层级代价、P2P 是否可用。用于回答"decode 慢是算力还是互联"、"该堆带宽还是压延迟"、"多卡到底值不值",以及为自研 NPU/加速器互联设计取参考数据。触发词:多卡互联、互联设计、TP 通信开销、张量并行慢、all-reduce 延迟、NCCL 带宽、P2P、NVLink、PCIe 代数、拓扑 PIX/NODE、interconnect characterization、collective benchmark、多卡扩展效率、decode 通信瓶颈。
---

# 多卡互联特性刻画与 TP 通信成本测量

## 这个 skill 解决什么

"多卡为什么不线性加速" 这个问题几乎总是被答错,因为大家去测端到端吞吐,而端到端把
**算力、互联延迟、互联带宽、软件流水** 混在一起。这个 skill 的做法是**先分层测出互联本身的
特性曲线,再用它解释端到端**,并且给出一套**能证伪自己的判据**。

核心分析框架只有两条:

**1. TP 的通信量是可以算出来的,不用猜**
```
每次 all-reduce 消息大小 = batch × hidden_size × dtype_bytes
每 token 的 all-reduce 次数 = num_layers × 2
        (每层两次:attention out-proj 之后、MLP down-proj 之后)
```
例:hidden=5120、bf16、64 层、batch=1 → 单次 **10 KB**,每 token **128 次**。

**2. 10 KB 落在哪个区间,决定优化方向**
- 落在**延迟主导区**(消息增大而延迟几乎不变)→ **堆带宽完全无用,必须压小消息延迟**
- 落在**带宽主导区** → 才轮到带宽
- decode(batch 小)几乎总在延迟区;prefill(batch×seq 大)在带宽区。
  **同一个模型,decode 和 prefill 对互联的诉求是相反的。**

## 怎么用

```bash
# 1) 互联特性扫描:消息尺寸从 4KB 扫到 256MB,分拓扑对照
bash scripts/run_sweep.sh            # 自动识别拓扑,跑 同switch / 跨bridge / 全卡

# 2) 单次手动跑
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
    scripts/nccl_probe.py --tag PIX-0-1 --json out.json

# 3) TP × batch 扫描(需要 SGLang;测真实模型的 TP 边际成本)
bash scripts/tp_sweep.sh <model_path>

# 4) 模型能不能在这台机器上跑(总参 vs 激活参数陷阱)
python scripts/probe_models.py --json feasibility.json

# 5) 分批实测候选模型:架构检查 -> 下载 -> 冒烟 -> 吞吐(失败不中断)
PY=/env/bin/python WORK=/data/bt bash scripts/batch_test.sh
```

选型细节见 **`references/model-fit.md`** —— 两个门槛的定义(全进显存 vs 允许卸载)、
各架构的精度支持矩阵、已查证的候选清单、以及「引擎版本与驱动的夹缝」这个最容易
卡住的问题。`scripts/candidates.txt` 是已查证过体积与总参的候选列表。

先跑 1,拿到延迟地板和带宽曲线;再跑 3,看真实负载落在曲线的哪一段。

---

## 必须先做的三个查证(不做就会得出错误结论)

### ① PCIe link gen 会动态降频 —— 空闲读数是假的

```bash
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max --format=csv
```
**实测(4×3090):空闲时全部报 Gen1(max 3);一边跑 all-reduce 一边采样,
参与传输的两张卡升到 Gen3,不参与的仍是 Gen1。**

所以必须**在传输中采样**。拿空闲读数当链路能力,会把"Gen1 只有 4 GB/s"当成硬约束写进
分析,而真实上限是 Gen3。`run_sweep.sh` 已经内建了传输中采样。

### ② P2P 能不能用要问驱动,不能假设

```python
torch.cuda.can_device_access_peer(i, j)
```
**GeForce 卡的 PCIe P2P 被驱动按产品分级禁用**(与 IOMMU 无关)。实测 4×3090
两两全 0 → 所有跨卡流量走 **GPU → 主机内存 → GPU**。这会**改变整个分析的性质**
(见下面"局部性反转")。任何需要 peer 直写显存的方案(NCCL 对称内存、NVSHMEM、
持久 kernel 的 LL push)在这类机器上都跑不了。

### ③ 孤立延迟 ≠ 流水线里的边际成本

在 torch 紧循环里测到的"一次 all-reduce 延迟"是**孤立延迟**。真实引擎会用
**CUDA Graph** 把 NCCL 调用捕获并流水化,边际成本远低于孤立值。

**实测教训**:按 `128 次 × 110 µs` 推出"每 token 14 ms → 通信上限 71 tok/s",
但同机 TP=4 实测 decode 41 tok/s、TP=1(零通信)38 tok/s ——
**如果通信真占 14 ms,TP=4 不可能只比零通信快一点。**
说明那 14 ms 是**上界**。日志里确认引擎开了 `cuda graph: True`。

> **报告时必须标明是孤立延迟还是边际成本,两者不可混用。**

---

## 反直觉结论:P2P 关闭时,局部性优化会反转

实测 4×3090(拓扑:GPU0↔1 与 GPU2↔3 是 PIX 同 switch,跨对是 NODE 穿 host bridge):

| 配置 | 拓扑 | 小消息延迟地板 | 峰值总线带宽 |
|---|---|---|---|
| GPU 0↔1 | PIX(同 switch) | 109.6 µs | **3.98 GB/s** |
| GPU 2↔3 | PIX(同 switch) | 112.6 µs | **3.98 GB/s** |
| GPU 0↔2 | NODE(跨 bridge) | 113.2 µs | **6.62 GB/s** ← 高 1.66× |
| 4 卡 | 混合 | 135.9 µs | 4.59 GB/s |

**两个结论:**

1. **延迟地板与拓扑无关**(110–113 µs 基本一致)。它由**主机中转路径本身**决定,
   不由链路层级决定。**把卡插在同一个 switch 上,对小消息延迟毫无帮助。**

2. **跨 bridge 的带宽反而更高。** 因为 P2P 关闭后流量必须到主机:同 switch 的两张卡
   **共享该 switch 到 host bridge 的同一条上行**,互相抢;分处两个 switch 则**各有独立上行**。

> **对自研互联的启示:如果架构里存在"必须经过某个共享上行 / 共享内存控制器"的回退路径,
> 那么『把通信对放近』会变成反优化。** 局部性优化的前提是那条近路真有专用带宽。
> 设计时要问的不是"拓扑距离多远",而是"这条路径上最窄的共享资源是什么"。

---

## 分析清单(拿到数据后按这个顺序读)

1. **延迟地板**(最小两档消息的中位延迟)—— 这是互联的固有延迟,decode 的天花板由它决定
2. **拐点位置**(带宽开始随消息增大而上升的那一档)—— 低于拐点,加带宽无用
3. **峰值总线带宽** —— prefill / 大 batch 的天花板
4. **拓扑差值** —— 同层级 vs 跨层级,分别看延迟和带宽(可能只有一个受影响)
5. **把真实负载的消息大小标在曲线上** —— 用上面的公式算,别估
6. **算 TP 扩展效率** = `TP=n 的吞吐 / (n × TP=1 的吞吐)`,并与"仅通信上界"对照

## 常见误判

| 现象 | 容易归因为 | 实际常见原因 |
|---|---|---|
| 多卡不线性 | 带宽不够 | decode 卡在**小消息延迟**,带宽根本没用满(只到峰值的 10%) |
| 同 switch 反而慢 | 测错了 | P2P 关闭时**共享上行争抢**,见上文 |
| 链路只有 Gen1 | 硬件差 | **空闲降频**,传输中会升上去 |
| TP 通信占比很高 | 互联太慢 | 用了**孤立延迟**而非 CUDA Graph 下的边际成本 |
| 卡多了反而更慢 | 调度问题 | all-reduce 次数不变但**每次参与方增多**,延迟随 world size 上升(实测 2 卡 110 µs → 4 卡 136 µs) |

## 采集 nsys / ncu 时的额外陷阱

如果要进一步做 kernel 级归因:

- **`--target-processes` 是 ncu 的参数,nsys 没有**。nsys 跟子进程用
  `--trace-fork-before-exec=true`。
- **推理引擎常把 GPU 活儿放在 spawn 出来的子进程里**(SGLang 的 `engine.py` 硬编码
  `mp.set_start_method("spawn", force=True)`)。包住父进程只能抓到 CUDA **API 调用**,
  **零 kernel**。而 `--trace-fork-before-exec` 救不了 spawn(它是 fork+exec)。
  解法:用**进程内**的基准入口(如 `python -m sglang.bench_one_batch`)。
- **抓完必须验证**:`nsys stats --force-export=true --report cuda_gpu_kern_sum <rep>`。
  一份 2.8 MB、退出码 0、打印 "Generated" 的报告里**可以一个 kernel 都没有**
  (会报 `SKIPPED: does not contain CUDA kernel data`)。**文件大小和退出码都不是证据。**
- 旧的 `.sqlite` 比新报告旧时 nsys 拒绝重新导出,要加 `--force-export=true`。

## 架构精度约束(决定能测什么)

| 架构 | FP8 | FP4/NVFP4 | INT8 | 备注 |
|---|---|---|---|---|
| sm_86 (Ampere / 3090) | ❌ | ❌ | ✅ | Ampere 有 INT8 张量核;官方 FP8 权重跑不了 |
| sm_120 (Blackwell / 5090) | ✅ | ✅(但慢) | ✅ | **实测 MXFP4 比 Q4_K_M 慢 19%** —— 缺优化 kernel,赢体积输算力 |
| sm_90 / sm_100 | ✅ | ✅ | ✅ | 有 wgmma/tcgen05 |

**sm_120 少了 wgmma/tcgen05**,用 warp 级 `mma.sync` 凑满 128³ tile 需要更多指令 →
**tile 反而更长**(实测 26–79 µs,H800 是 2.2–25.3 µs)。这会把固定的协议/同步开销
**摊得更薄** —— 架构劣势在细粒度调度场景下反而有利。

## 模型可行性:名字里的 B 数常常是激活参数

`scripts/probe_models.py` 查证而非估算。**实测反例**(名字 vs 真实总参):

| 名字暗示 | 真实总参 | 官方精度 | 权重体积 |
|---|---|---|---|
| DeepSeek V4 Flash "13B" | **290.9–304.2B** | FP8 | 149–155 GB |
| MiniMax M3 "23B" | **427.0B** | BF16 | 795 GB |
| MiMo V2.5 "42B" | **310.8B** | FP8 | 294 GB |
| Kimi K3 "104B" | **1588–2780B** | FP4 | 1533 GB |
| Qwen3.8 "27B" | 27.8B(**这个是稠密,名副其实**) | BF16 | 51.7 GB |

脚本还会排除 hub 上大量**非本体**仓库:投机解码草稿(drafter/DSpark/EAGLE)、分词器、
蒸馏小模型、只上传一半的 GGUF。**不过滤的话**会把 0.8 GB 的残缺 Kimi-K3 选成
"最佳可行方案"。GGUF 仓库还常含多个量化档,**全加总会得到 5776 GB 这种荒谬值** ——
必须按量化 tag 分组后取一组。
