---
name: fa-fp4-runs-on-thor
description: "hao-ai-lab/flash-attention-fp4 声称只支持 B200,实测在 Thor(sm_110a)上跑通 —— 门槛全是软件白名单"
type: project
---

2026-09-22。验证 `hao-ai-lab/flash-attention-fp4`(branch `fp4`,commit 1e62ae2)
的 CuTe FP4 attention 在 Jetson Thor 上能不能跑。README 写「requires B200/GB300,
does not support older GPU architectures」。**实测能跑,1.45×,cos_sim 0.9908。**

## 结论:门槛是软件白名单,不是硬件缺指令

先用裸 PTX 探针逐条验证硬件能力,**不信文档也不信报错信息**:

| 探针 | sm_110a (Thor) | sm_100a (B200) | sm_120a (5090) |
|---|---|---|---|
| `tcgen05.alloc/dealloc` | **OK,实跑成功** | OK | — |
| `tcgen05.mma...kind::mxf4nvf4.block_scale` | **汇编通过** | 汇编通过 | **拒绝** |
| `tcgen05.cp...warpx4.32x128b` | **汇编通过** | 汇编通过 | — |

## Thor 的 TMEM 真实容量 = 512 列(2026-09-22 实测,方法见下)

**判据:让多个 CTA 各持 N 列并发驻留,数每 SM 峰值并发数。**

    ncols   峰值 CTA/SM   在飞列数/SM   受限于
      32        7            224       CTA 槽位
      64        7            448       CTA 槽位
     128        4            512       容量 ✅
     256        2            512       容量 ✅
     512        1            512       容量 ✅

128×4、256×2、512×1 **三档独立收敛到同一个 512** —— 若容量更大,256 档该到 3-4 个。
加大 grid(每 SM 16→48 块)与窗口后数字一字不变,排除采样噪声。

## 并发规则 = **min(7 个 CTA 槽位, 512/ncols)**,五档全吻合

    N=32   min(7, 16) = 7  ✓     N=256  min(7, 2) = 2  ✓
    N=64   min(7,  8) = 7  ✓     N=512  min(7, 1) = 1  ✓
    N=128  min(7,  4) = 4  ✓

**7 是每 SM 并发持有 TMEM 的 CTA 数上限,与容量无关**,三条证据:
1. **读回分配基址**:N=32 时 7 个 CTA 的 base 列号是 0/32/64/96/128/160/192,
   **后面 288 列空着** —— 槽位耗尽,不是装不下。
2. **单 CTA 连做 16 次 32 列 alloc 全部成功**,base 一路排到 480,
   **吃满 512 列** —— 512 对单 CTA 完全可用。
3. **同形状 kernel 去掉 alloc,并发立刻到 16**(受 grid 所限),
   API occupancy 报 24 —— 所以 7 由 TMEM 引起,不是 kernel 资源。

**分配粒度 = 请求值本身,无向上取整**(N=32 基址间距就是 32)。

⚠️ 对 kernel 设计的影响:**想靠小 TMEM 块换高 occupancy 最多到 7 个 CTA/SM**。
FA 用大 tile(单 CTA 吃满)所以撞不到这条;若走"多小 CTA"路线,7 是天花板。

⚠️ **先前写的「512 列」当时是蒙对的,判据是错的,中途撤回过一次。**
原判据「alloc 1024 → illegal instruction」测的不是硬件:编译期查出 sm_110a 与
sm_100a **报同一句** `value '1024' out of range, expected to be in range [32..512]`
—— 那是 **PTX ISA 的字段编码范围**,该测法在任何架构上都只得 512。

**两条 ncols 的硬约束(都是 ptxas 编译期报的,与容量无关):**
1. **必须是 2 的幂** —— `value must be power of 2`。我用 96/192/384 测时
   全报 "illegal instruction",一度以为是容量边界,其实是违反这条。
2. 范围 `[32..512]`(ISA 编码)。立即数与寄存器传参行为一致(A/B 验过)。

⚠️ `cudaOccupancyMaxActiveBlocksPerMultiprocessor` **不建模 TMEM**:
同一个 kernel 去掉 alloc 返回 24,带 alloc 一律返回 1。**只能靠实测并发。**

教训:**用「超限报错」推容量前,先分清那个限是硬件的、ISA 编码的、还是
操作数合法性的**(编译期报 = 后两者;只在运行期报才可能是硬件)。

sm_120a 被明确拒绝这点很重要:**证明这个 ptxas 检查是有区分度的**,
sm_110a 通过不是「什么都放行」。所以 5090 上这条路真的走不通,Thor 能。

## 三处补丁(都是放行,不改算法)

1. `flash_attn/cute/interface.py` 三行:`assert cc in [9,10]` → 加 11;
   `cc == 10` → `cc in (10, 11)`。(该文件 line 892 本来就写了 `// 10 in [10, 11]`,
   上游有过 sm_110 痕迹。)
2. `BlockScaledMmaOp.admissible_archs` 硬编码 `[sm_100a, sm_103a]` → 加 sm_110f 家族。
   **判据不是我猜的**:同一文件里非 block-scaled 的 `MmaF16BF16Op` 用
   `Arch.filter(is_family_of(sm_100f) or is_family_of(sm_110f))` —— NVIDIA 自己
   认可 Thor 跑 tcgen05 MMA,只有 block-scaled 这几个类漏了更新。
3. `tcgen05/copy.py` 的 `_S2TCopyBase.__post_init__` 硬写
   `if not arch.is_family_of(Arch.sm_100f)`(**不是 list,所以按 admissible_archs
   批量打补丁会漏掉它**)。同文件的 TMEM load/store 基类(`_LdBase`/`_StBase`)
   已含 sm_110f,又是只漏了 smem→TMEM 这一个。

补丁用 `sitecustomize.py` 在进程内注入,不动 NVIDIA 包文件:
`~/claude_fa_test/patch/fa4_thor_patch.py`。

## ⚠️ Thor 的 arch 内部改名成 sm_101 —— 报错信息会误导

CuTeDSL 把 `sm_110*` 字符串替换成 `sm_101*`(`base_dsl/compiler.py:344`、
`env_manager.py:370`),所以报错写的是 `but got Arch.sm_101a`。而
`Arch.is_family_of` 里对 sm_101a 有特判:**`sm_101a.is_family_of(sm_100f)` 返回
False**(注释:"sm_101f is family of sm_110f, but is not family of sm_100f")。
这就是 `_S2TCopyBase` 拒绝 Thor 的机制 —— 不是能力判断,是家族归属判断。

## 性能(Thor 20 SM / 锁频 1575 MHz / b=1 h=24 d=128 非 causal)

rep1 丢弃(JIT 编译污染),取 rep2-4 均值;spread 远小于增益:

    seq    FP4 TFLOPS      bf16 ref        加速    cos_sim
    1024   85.7 (±6.3)     58.3 (±4.7)    1.47×    0.9907
    2048  177.5 (±4.0)    121.7 (±6.3)    1.46×    0.9908
    4096  212.2 (±14.6)   173.5 (±22.0)   1.22×    0.9905
    8192  179.8 (±7.9)    143.2 (±7.6)    1.26×    0.9905

**模式分化,有两个反而变慢**(S=4096,各 2 次一致):

    qk=nvfp4 pv=bf16   212 TF   1.22×   ✅ 唯一推荐
    qk=nvfp4 pv=fp8    208 TF   1.16×   ✅ cos 0.9898
    qk=nvfp4 pv=fp4    139 TF   0.78×   ❌ 且慢到 >12 min/配置(dma_fence 等待)

## ⚠️ MXFP8 在 Thor 上全面胜过 NVFP4 —— 与 README 的 B200 结论相反

修掉 flashinfer API 后实测(`--qk_mode mxfp8 --pv_mode fp8`,各 3 次):

    seq   MXFP8 TF      对同 run ref   NVFP4 TF   NVFP4 对 ref   MXFP8 cos   NVFP4 cos
    2048  178.7 (±8.3)  1.44×          177.5      1.46×          0.9986      0.9908
    4096  236.5 (±2.6)  1.38×          212.2      1.22×          0.9985      0.9905
    8192  204.1 (±0.1)  1.41×          179.8      1.26×          0.9985      0.9905

⚠️ **加速比必须和同一 run 的 ref 比。**我一开始拿 MXFP8 的绝对值直接比 NVFP4 的
绝对值(得 +1%/+11%/+14%),但两者的 ref 基线在不同 run 里差了 124-171 TFLOPS
(cuBLAS 选 kernel 的抖动,见下)。按同 run 比值算,MXFP8 是稳定的 1.38-1.44×,
NVFP4 是 1.22-1.46× —— **MXFP8 在长序列上明显更稳**(S=8192 spread 仅 ±0.1)。

**MXFP8 又快又准**:cos_sim 误差比 NVFP4 小一个数量级(1.5e-3 vs 9.5e-3)。
README 在 B200 上是 NVFP4(2031 TF)> MXFP8(1960 TF),
**Thor 反过来** —— 说明 fp4 的收益依赖 B200 的算力/带宽比,在 Thor 上
E2M1 的解包与 SF 开销吃掉了位宽优势(与 [int8-beats-fp4-e2e](int8-beats-fp4-e2e.md)、
[qwen38-cute-llm](qwen38-cute-llm.md) 里「FP4 精度差 17 倍而只快 12%」同一方向)。
S=8192 极稳(204.1/204.1/204.0)。

**Thor 上的推荐顺序:MXFP8+fp8 > NVFP4+bf16 ≈ NVFP4+fp8 ≫ pv=fp4 / causal。**

## Thor 硬件资源(driver 报告,非探针)

    SM 20 | maxThreads/SM 1536 | regs/SM 65536 | smem/SM 228KB
    smem/block optin 227KB | L2 32MB | 统一内存 131.9GB integrated=1
    maxBlocks/SM 24 | 带宽实测 241 GB/s | cta_group::2 汇编通过

FA kernel 实际 smem 占用 195-219 KB,贴着 227KB 上限。
**本会话没有 B200,凡「与 B200 相同」的说法都是推测,不是实测。**

flashinfer 0.5.3 的改法:`mxfp8_quantize(t, sf_swizzle_layout=SfLayout.layout_128x4)`
→ `mxfp8_quantize(t, is_sf_swizzled_layout=True)`(2 处)。等价性判据:
sf 元素数 393216 与 bench 的 reshape 目标 (32,24,32,4,4) 逐一吻合。

**causal 全程不赚**(各 3 次重复):

    S=2048   76.1 vs 74.1 ref   1.03×   (但有 1/3 次跳到 1.50ms=17 TF,9× 离群)
    S=4096  113.5 vs 151.2 ref  0.75×   ❌
    S=8192   58.2 vs  63.2 ref  0.92×   ❌

causal 的 max_diff 也大得多(0.38-0.59 vs 非 causal 0.03-0.08),cos_sim 仍 0.992。

⚠️ **绝对值超过稠密 GEMM,但比值成立。**FA 报 173 TFLOPS 而 Thor bf16 GEMM
上限实测只有 136 —— 一度以为 FLOP 计数虚高,查证后是**两边都走 tcgen05 attention
管道、比值可信**,只是 cuBLAS 方形 GEMM 和 torch SDPA 都没吃满 Thor。
独立交叉验证:同 shape torch SDPA(flash backend)只有 **47.9 TFLOPS**,
即 CuTe 的 bf16 参考已经比 SDPA 快 3.6×、FP4 快 4.4×。
(记忆 [tc-peak-measurement](tc-peak-measurement.md) 里的 63.9 TFLOPS 是 `mma.sync` 数字,
**在 sm_110 上测的是错的管道**,不能用来判定这里的天花板。)

⚠️ **cuBLAS GEMM 逐 shape 剧烈抖动,不能单点当峰值。**bf16 n=1024..12288 实测
62-136 TFLOPS 无单调性(4096→73.6 但 5120→135.8)。**同一 shape 重复 10 次却稳定
在 75.0-75.4(0.5%)** —— 所以抖动是 cuBLAS kernel 选择,不是噪声也不是热节流
(全程锁频 1575、46°C、无他人占卡)。测「峰值」必须扫 shape 取最大。

## Thor 各精度算力阶梯 + 利用率(2026-09-22 实测)

**实测最高吞吐**(20 SM @1.575 GHz,扫 shape 取最大;这是"实达下界"非规格峰值):

    精度        实测           FLOP/SM/clk   比 bf16   来源
    bf16/fp16   176.2 TFLOPS    5594         1.00×    FA kernel s=4096
    fp8         268.3 TFLOPS    8517         1.52×    torch._scaled_mm n=5120
    int8        268.4 TOPS      8521         1.52×    torch._int_mm n=6144
    fp4         499.4 TFLOPS   15854         2.83×    _scaled_mm nvfp4 n=6144

fp8 与 int8 逐位接近(8517/8521)、fp4 接近 2^14,说明测到的是真实硬件阶梯。

⚠️ **FP6 的算力 = fp8(268 TFLOPS),不会更快** —— 判据是 `instruction_k`:

    kind        dtype      instruction shape    instruction_k   算力
    mxf4nvf4    fp4        (128,128,64)             64          499 TF
    mxf8f6f4    fp8 e4m3   (128,128,32)             32          268 TF
    mxf8f6f4    fp6 e2m3   (128,128,32)             32          = fp8
    mxf8f6f4    fp6 e3m2   (128,128,32)             32          = fp8

**fp6 没有自己的 MMA kind**,CuTeDSL 把 fp8/fp6 都映射到 `mxf8f6f4`
(`blackwell_helpers.py:30`),实测构造出的 op shape 与 sf_vec 和 fp8 完全一致。
fp4 快一倍是因为 `instruction_k=64`,一条指令吃 2 倍 K(实测 499/268=1.86×)。

**所以 fp6 省的是显存/带宽(6bit vs 8bit,小 25%),不是算力。**
只在「显存装不下 fp8、但 fp4 精度不够」时才值得做;纯为提速写 fp6 是白费功夫。
⚠️ 这**推翻了我早先「fp6 落在 fp8 与 fp4 之间」的推断**。
(早先还误把 `scale_vec::1X` 当主因,其实那只是额外一层 SF 开销。)

**FA 利用率**(分母用同精度实测最高):

    seq    NVFP4+bf16  占fp4    MXFP8+fp8  占fp8    bf16 ref  占bf16
    2048   177.5       35.5%    178.7      66.6%    121.7     69%
    4096   212.2       42.5%    236.5      88.1%    173.5     98%
    8192   179.8       36.0%    204.1      76.1%    143.2     81%

MXFP8 在 s=4096 吃到 **88%**,已接近上限;NVFP4 的 35-42% 被低估 ——
它只有 QK 是 fp4、PV 走 bf16,真实上限在 fp4 与 bf16 峰值之间。

## ⚠️ cuBLAS 方阵 GEMM **不能**当 Thor 的算力分母(ncu 实证)

一度算出 bf16 利用率 128%(>100% = 分母错的反证)。扫了 14 个方阵尺寸仍只有
134-135 TFLOPS,FLOP 公式手工核对也无误 —— 用 ncu 数 tensor 指令才找到真因:

    kernel                          FLOP        tensor inst   FLOP/inst   发射率
    cuBLAS nvjet_128x256_2cta 5120² 2.68e11     128,000       2,097,152   0.0022/SM/clk
    FA (tcgen05 小 tile) s=4096     2.06e11     393,216         524,288   0.0107/SM/clk

**FA 每条指令只有 cuBLAS 的 1/4 FLOP,但发射速率高 4.9× → 净胜 1.2×。**
所以 cuBLAS 方阵峰值只是"某一种 tile 配置的上限",不是硬件上限。
(这同时解释了先前那个"逐 shape 抖动 62-136"的现象:是 cuBLAS 选 tile,
而非噪声 —— 同 shape 重复 10 次稳定在 0.5%。)

**方法学:"实达>峰值"必须用 ncu 数指令来收敛,不能靠换 shape 猜。**
与 [tc-peak-measurement](tc-peak-measurement.md) 同源:那次是 mma.sync 测错管道,这次是
cuBLAS tile 配置不是最优 —— **两次都是"分母选错 kernel"**。

## 运行时利用率:ncu 硬件计数器实测(2026-09-23)

先前的「利用率」是 FLOP 公式 ÷ 峰值(推算),这次用计数器直接量:

    config         seq   tensor%    SM%   memPipe%  L2 GB/s  vs DRAM    us
    nvfp4+bf16    2048    49.6%   65.5%    32.2%      519     215%     270
    nvfp4+bf16    4096    55.4%   75.8%    34.3%      551     228%     976
    nvfp4+bf16    8192    58.3%   80.4%    27.0%      434     180%    4860
    mxfp8+fp8     2048    39.0%   75.7%    27.0%      434     180%     266
    mxfp8+fp8     4096    46.6%   92.9%    31.4%      505     209%     867
    mxfp8+fp8     8192    50.3%   99.2%    26.0%      419     174%    4060
    bf16 (ref)    4096    75.0%   75.8%    38.7%      624     259%    1310

(s=2048/4096 各 6 次 launch spread <1%;s=8192 取 2 次(11-pass replay 太慢,
spread <0.3%)。指标:`sm__pipe_tensor_cycles_active` / `sm__throughput` /
`gpu__compute_memory_throughput` / `lts__t_bytes`。)

**最重要的读法:tensor% 低不代表慢,要看 SM%。**
mxfp8 s=8192 的 tensor 只有 50.3%,却是最快配置 —— 因为
**SM 整体吞吐 99.2%,几乎打满**。量化后 TC 本身不再是瓶颈,
限制转移到 SM 的其它单元(SF 解包、softmax、数据搬运)。
bf16 反而 tensor 75% 最高,但 SM 只有 75.8%、总时间最长。

**→ 想再快,优化方向不是喂饱 Tensor Core,而是减少 SF/softmax 的非 TC 开销。**
这也印证 §MXFP8 那节的 88% 利用率:kernel 层确实已无多少余量。

⚠️ **Thor 没有 `dram__*` 计数器**(统一 LPDDR5X,无独立 DRAM PMU) ——
`ncu --query-metrics | grep -c "^dram__"` 返回 **0**,`gpu__dram_throughput` 也没有。
**所以拿不到真正的 DRAM 带宽利用率**,只能测 L2(`lts__`)。

⚠️ **`gpu__compute_memory_throughput` 不能当带宽利用率用。**标定过:
纯 fill kernel 178 GB/s 报 22.1%(推 100% = 805 GB/s),
FA 624 GB/s 报 38.7%(推 100% = 1611 GB/s)—— **两次推出的基准差 2 倍**,
说明它是片上访存管线的综合占用,不与某个固定带宽成正比。

**L2 吞吐 434-624 GB/s 远超 DRAM 的 241 GB/s** —— 说明大部分流量命中 L2
没出片,这正是 FA tiling 的目的。**DRAM 实际流量 ≤ L2 流量,但测不到具体值。**

## 带宽与瓶颈判定(roofline 推算)

实测带宽 **241 GB/s**(1 GB copy,读+写;与记忆里 232 GB/s 吻合)。
Ridge point = 峰值/带宽:bf16 562、fp8 1113、fp4 2071 FLOP/byte。

FA(b=1 h=24 d=128)的算术强度 = 2s·(2d)/(3d·bpe + 2d):

    seq     AI(fp4 操作数)   判定(对 fp4 ridge 2071)
    1024    1170             memory-bound
    2048    2341             compute-bound
    4096    4681             compute-bound
    8192    9362             compute-bound

**s≥2048 全是 compute-bound** —— 所以 FA 在 Thor 上的收益来自算力而非带宽,
这也解释了 s=1024 时加速比最低(85.7 TF,还在 memory 侧)。

## 环境坑

- **site-packages 的旧 `flash_attn` 2.8.4 会遮蔽仓库代码**。症状是
  `flash_attn_func() got an unexpected keyword argument 'mSFQ'`,看着像版本不对,
  其实是 import 串了。判据:`inspect.getsourcefile(f)` 指向 site-packages。
  修法 `PYTHONPATH=<repo>` 前置(README 的 `fix_editable_import.py` 就是干这个)。
- flashinfer 0.5.3 把量化函数从 `flashinfer.quantization` 移到了顶层 /
  `flashinfer.fp4_quantization`。它自带 `gen_fp4_quantization_sm110_module`,
  **flashinfer 官方就支持 Thor**。
- ninja 装在 `~/.local/bin` 但不在 PATH,flashinfer JIT 会报
  `FileNotFoundError: 'ninja'`。
- bench 脚本自带 0.8s 冷却(作者注释:0s 会让短 shape 掉到 86%),Thor 功耗包小,
  这个更重要。
- ⚠️ **`pgrep -f bench_fp4.py` 会匹配到「脚本内容里含这串字符」的 bash 进程**
  ——[pgrep-self-match](pgrep-self-match.md) 的新变体:不是匹配自己,是匹配那个用 heredoc 创建脚本的
  父 shell。我因此盯了个 CPU=0.0% 的错进程,误判「卡住了」。
  **判进程状态要用 `pgrep -a python3`(按 comm)再筛 args**,别用 `-f`。
  真卡/真慢的判据:`/proc/<pid>/wchan`(这里是 `dma_fence_default_wait`=等 GPU)
  \+ `voluntary_ctxt_switches` 是否在涨。

## bwd 路径:上游未完成,与 Thor 无关(2026-09-22 判定)

fwd 通了之后试 bwd,连撞 5 类问题,**全都与 arch 无关**(cc≠9 时 bwd 无条件走
`FlashAttentionBackwardSm100`,这些错误都在到达 kernel 前或 IR 校验期抛出,
B200 上调 bwd 同样会炸):

1. **`deterministic` 未定义** —— `_flash_attn_bwd` 引用两次,既非参数也非全局。
2. **`window_size_left/right` 未定义** —— 各两处;fwd 有这两个参数,bwd 漏了,
   `FlashAttnFunc.backward` 也没把已 save 的 `ctx.window_size` 传下去。
   (用 AST 扫描确认全函数只有这 3 个真未定义名,其余是模块后方定义的误报。)
3. **preprocess 调用少传 `mdLSE`** —— compile 与 launch 两处都把 `current_stream`
   喂进了 `mdLSE` 参数位。
4. **`to_cute_tensor` 的 `mark_layout_dynamic` 破坏 128b copy atom** ——
   O/dO 报 `src ptr alignment (16 bits) vs required 128`,dq_accum 报 32 bits;
   IR 里 stride 被压平成 `((1,0),(0))`。改用 `from_dlpack(assumed_align=16)`
   保持静态 layout 即可(这三个张量都是刚分配的连续张量)。
5. **本体 kernel 调用规约仍是 Sm90 的**(未修)—— `FlashAttentionBackwardSm100.__call__`
   签名里**没有 softcap**,而调用处还按 Sm90 顺序传了 `None, # softcap`,
   于是 stream 落进第 12 个参数 `mCuSeqlensQ`。这要重写调用处,不是单个 typo。

前 4 类已修(在 `thor_full.patch` 里),第 5 类停手。详见交付物 `UPSTREAM_BUGS.md`。
**改完 interface.py 六处后复测 fwd 无回归**(212.5 / 235.0 TFLOPS,cos_sim 逐位一致)
—— 动了共享文件后必须回归 fwd,这是判据。

## How to apply

- Thor 上要块量化 attention:**首选 `--qk_mode mxfp8 --pv_mode fp8`**
  (1.38-1.44×,cos_sim 0.9985,长序列最稳);次选 `nvfp4 + bf16/fp8`。
  **pv=fp4 和 causal 都是负收益,别开**;只用 fwd,bwd 跑不通。
- 5090 上**不要试** —— sm_120a 没有 tcgen05,ptxas 直接拒绝,这是硬墙。
- 交付物在 Thor `~/claude_fa_test/deliverable/`:`fa4_thor_patch.py`(DSL 白名单
  注入)、`thor_full.patch`(仓库 diff,含 bwd 前 4 类修复)、`UPSTREAM_BUGS.md`、
  `probes/`(4 个 PTX 探针)、`gemm_best.py`/`gemm_rep.py`/`xcheck.py`(交叉验证)、
  `summarize.py` + 全部原始日志。

相关:[gpu-test-servers](gpu-test-servers.md)、[nvfp4-quant-pitfalls](nvfp4-quant-pitfalls.md)、[int8-beats-fp4-e2e](int8-beats-fp4-e2e.md)、
[vllm-bench-warmup-trap](vllm-bench-warmup-trap.md)、[tc-peak-measurement](tc-peak-measurement.md)。
