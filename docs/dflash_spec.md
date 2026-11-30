# DFlash 投机解码上 TSP 模拟芯片 —— 设计规格(写给新手)

> **状态(2026-11-30)**:代码和小模型测试已完成并通过。Qwen3-8B 上的两组结果还在跑,出来后补进第 11 节:
> 芯片数值下的接受长度 τ,以及按周期算的加速比。
> 本文描述的代码:`tspc/frontend_dflash.py`、`tspc/specrun.py`(`DFlashDrafter`、`spec_dflash`)、
> `tspc/frontend_hf.py`(`hidden_out`、`variant`)、`examples/dflash_chip.py`、`examples/dflash_cycles.py`、
> `tests/test_dflash.py`。

---

## 0. 一页看懂

**要做什么**:让 Qwen3-8B 在我们模拟的 Groq 式芯片(TSP)上用 DFlash 投机解码来加速生成。DFlash 是一种"一次猜 15 个 token"的草稿模型。
我们要回答两个问题:

1. 用芯片的数值格式(FP8 激活、int8 权重)以后,草稿模型平均每轮还能猜中多少个 token(τ)?
2. 按芯片周期算,比逐 token 生成快多少倍?

**怎么做**:拆成三段**静态程序**,每段编译一次、反复执行,再由 host 上的一个 Python 循环来调度。

```
              ┌──────────────── 一轮 ─────────────────────────────────────────┐
 上一轮的最后  │  ① drafter 块程序            ② 目标模型验证程序          ③ drafter ctx 程序   │
 一个 token ──►│  [锚点 + 15 个 mask]  ──►   [锚点 + 15 个草稿]   ──►   被接受那几行的特征     │──► 下一轮
              │  一次前向出 15 个草稿        一次前向验证 16 个         → 算成 drafter 每层 K/V │
              │                              输出 logits + 5 层特征       追加进 drafter 的 cache │
              └───────────────────────────────────────────────────────────────┘
```

**最大的坑**:Qwen3-8B 的第一个 token 是 attention sink。从第 7 层起,它的残差里有约 22000 的激活,其他 token 最大只有几百。
FP8 是"整个张量共用一个缩放系数(scale)",把首 token 算进去以后,其他 token 的数值大半被压成 0。
**对策**是首 token 单独用一段程序、单独一套 scale,两段程序共用同一份 KV cache(见 6.3 节)。

**正确性保证**:投机解码的输出必须和目标模型自己逐 token 贪心生成的结果**一个 token 都不差**。
这在小模型上验证过两遍:一遍用参考实现,一遍在模拟芯片上跑完整循环(第 10 节)。

---

## 1. 背景知识(新手必读)

### 1.1 大模型生成为什么慢

大模型一次只能生成一个 token:每生成一个,都要把**全部权重**(8B 模型约 8 GB)读一遍、算一遍。
只算 1 个 token 时,计算单元大多在等数据,硬件利用率很低。
可如果一次喂 16 个 token,读一遍权重就能同时算 16 个,代价远不到 16 倍。

### 1.2 投机解码(speculative decoding)

思路:先让一个**小而快的草稿模型(drafter)**猜后面几个 token,再让**大模型(目标模型)**一次性验证这一串。

- 目标模型对每个位置都给出"它自己会选的 token"(贪心,取 logits 最大的那个)。
- 从头比对:草稿和目标模型的选择一致就接受,第一次不一致就停;不一致的那个位置直接用目标模型自己的选择(这叫 bonus token)。
- 因此**输出与目标模型逐 token 贪心生成完全相同**,只是更快。

**τ(接受长度)**:平均每轮产出多少个 token,包括 bonus。DFlash 块大小为 16 时,τ 的上限是 16;一个都没猜中时 τ = 1。

加速比 ≈ τ × (单 token decode 一次的时间) / (一轮的时间),其中一轮的时间 = 草稿时间 + 验证 16 个 token 的时间。

### 1.3 DFlash 是什么

DFlash 是"块扩散"式的 drafter。公开权重是 z-lab 的 `Qwen3-8B-DFlash-b16`,原理是:

- **一次前向出一整块**:输入是 [当前最后一个 token(锚点) + 15 个特殊的 mask token],块内**双向**注意力,一次前向就给出 15 个位置的猜测。
  传统 drafter 要逐个 token 跑 15 次。
- **借用目标模型的"想法"**:目标模型第 1、9、17、25、33 层的输出(隐状态)拼起来,得到 5×4096 = 20480 维,叫**上下文特征**。
  特征经 `fc`(20480 → 4096)和一个 RMSNorm,在 drafter 每一层被投影成额外的 K/V。这样 drafter 的注意力能"看到"目标模型对上文的理解。
- **结构**:5 层 Qwen3 解码层(带 q_norm / k_norm),最后经过**目标模型的** lm_head 得到 logits。

GPU bf16 上的浮点基线(`examples/dflash_float.py`,8 个 prompt):**平均 τ = 3.48**。

### 1.4 TSP / 模拟芯片

我们模拟的是 Groq 式的"张量流处理器",参数见 `tspc/target.py`:

- 900 MHz;每片 SRAM 约 230 MB(东西各 44 个 slice);向量宽 320 字节。
- 运算单元:矩阵单元 MXM、向量单元 VXM、置换单元 SXM。
- **完全静态**:没有缓存、没有乱序,每条指令在哪一拍执行全由编译器排好。所以一段程序的周期数是**确定的**,编译完就知道。
- 代价是**形状必须固定**:处理 1 个 token 和 16 个 token 是两段不同的程序。实际系统按"档位"预编译好几段,host 按需选一段执行。

`tspc` 是这个芯片的编译器加周期级模拟器。输入是 MLIR 程序文本,输出是指令表;模拟器逐拍执行指令表,并检查读写冲突。

另外还有一个 **numpy 参考实现**(`driver.reference_all`),它按同样的数值规则算结果。
测试保证参考实现和模拟芯片的输出**逐字节相同**,所以统计 τ 这类"只看数值"的大实验可以用参考实现跑,快得多。

### 1.5 量化:FP8、int8、scale

芯片上不用 32 位浮点,而是用 8 位:

| 东西 | 格式 | 含义 |
|---|---|---|
| 激活(中间结果) | FP8 E4M3 | 8 位浮点:4 位指数、3 位尾数,最大 448 |
| 权重 | int8,按输出通道各一个 scale | 每一列(输出通道)单独缩放到 -127..127 |
| logits | "bf16"(实为双 E4M3:hi + lo/16) | 16 位,保证 argmax 不被舍入抹平 |
| RoPE 的 cos/sin 表 | int8(×127) | host 按位置生成 |

**scale(缩放系数)**:真实值 ≈ 码字 × scale。激活的 scale 是"整个张量共用一个",取值为 **校准文本上的 max|x| / 448**。
也就是说,先用浮点模型在几段文本上跑一遍,记下每个中间张量见过的最大绝对值,这一步叫**校准**。

矩阵乘先在整数单位里精确累加,再乘一个逐通道系数,换算到输出的 scale,这一步叫**重量化(requant)**。

FP8 是浮点,数值大小差几个数量级也能表示,但有极限:比"最大值 / 2^15 左右"还小的数会掉进**次正规数**(有效位变少),再小就变成 0。
这正是第 6.3 节那个坑的来源。

### 1.6 名词表

| 名词 | 解释 |
|---|---|
| 目标模型 / target | 要加速的大模型,这里是 Qwen3-8B |
| drafter | 草稿模型,这里是 DFlash 的 5 层 |
| 块 / block | 锚点 + 15 个 mask,共 16 个位置 |
| 锚点 / anchor | 已确定的最后一个 token,即上一轮的 bonus token |
| 上下文特征 / feat | 目标模型第 1/9/17/25/33 层输出拼成的 20480 维向量 |
| ctx 程序 | 把新特征算成 drafter 每层 K/V 的芯片程序 |
| 块程序 | drafter 起草一整块的芯片程序 |
| attention sink | 第一个 token,模型把它当"注意力垃圾桶",激活特别大 |
| τ | 平均每轮产出的 token 数(含 bonus) |
| 参考实现 / ref | numpy 实现的芯片数值,与模拟芯片逐字节一致 |
| makespan | 一段静态程序从开始到结束的总拍数 |

---

## 2. 目标与非目标

**目标**

1. 用芯片数值(FP8 激活 + int8 逐通道权重)跑通 DFlash 的完整解码循环,输出与芯片上目标模型的贪心生成逐 token 相同。
2. 统计 8 个评测 prompt 上的 τ,与 GPU bf16 基线(3.48)比较。
3. 用周期级编译器给出每段程序的周期,算出相对"逐 token 贪心"的加速比。

**非目标(本期不做)**

- 采样解码(temperature > 0):只做贪心。
- 树式验证、多块并行起草。
- 预填充(prefill)的性能:prefill 不计入周期,DFlash 和基线都不计。
- drafter 的量化感知训练、为量化重新训练:直接量化公开权重。

---

## 3. 模型规格

| | 目标模型 Qwen3-8B | DFlash drafter |
|---|---|---|
| 层数 | 36 | 5 |
| hidden d | 4096 | 4096 |
| 注意力头 / KV 头 / head_dim | 32 / 8 / 128 | 32 / 8 / 128 |
| FFN | 12288 | 12288 |
| 词表 | 151936 | 共用目标模型的嵌入和 lm_head |
| 归一化 | RMSNorm,eps 1e-6;q/k 投影后逐 head RMSNorm | 相同 |
| RoPE theta | 1e6 | 1e6 |
| 额外权重 | — | `fc` [4096, 20480]、`hidden_norm` [4096] |
| 参数量(不含嵌入/lm_head) | 约 6.95B | 约 1.05B(含 fc) |
| lm_head | 151936 × 4096 ≈ 6.2 亿 | 用目标模型那一份 |

drafter 的配置读自权重目录里的 `config.json`:`block_size = 16`、`mask_token_id = 151669`、`target_layer_ids = [1, 9, 17, 25, 33]`。
权重文件只当数据读,不执行下载的代码。

---

## 4. 总体架构

### 4.1 三段静态程序

| 程序 | 生成函数 | 行数 N | 做什么 |
|---|---|---|---|
| 目标模型 | `QuantLlama.mlir(N)`,带 `hidden_out` | 1(首 token)、prompt 长度 − 1、16(验证) | 36 层前向,输出 logits、每层新的 K/V、5 层特征 |
| drafter ctx | `QuantDFlash.ctx_mlir(N, var)` | 本轮被接受的行数(1..16);prefill 时为 1(首 token)和 prompt 长度 − 1 | 特征 → fc → hidden_norm → 每层 k_proj + k_norm + RoPE、v_proj |
| drafter 块 | `QuantDFlash.blk.mlir(16)`(就是一个 5 层的 `QuantLlama`) | 16 | 块内双向注意力 + 看 cache 里的上下文 K/V → logits |

**为什么 drafter 拆成两段?**
上下文 K/V 只依赖"已确认的 token",每个位置算一次、存进 cache 以后一直复用;块的那 16 行每轮都是新的。
芯片的注意力算子约定"新 K/V 的行数 = query 的行数",上下文新行数(1..16)和块(16)不一样,所以分开更自然。
这与 GPU 版的语义相同:GPU 版把两者放在同一次前向里,但上下文部分同样只算新行。

### 4.2 一轮的数据流(含位置记账)

记 `start` 为锚点所在位置。每轮开始时满足:

> 目标模型 cache 行数 = drafter 上下文 cache 行数 = `start`(位置 0..start−1 都已确认、都有特征)

1. **起草**:块 = [`last`, mask×15],位置为 `start .. start+15`。
   块程序的 mask 对 cache 开放前 `start` 行,对块内 16 行全开放(双向)。
   取 logits 第 1..15 行的 argmax,得到草稿 `d[0..14]`。
2. **验证**:目标模型程序 N=16,输入 [`last`, d0..d14],位置 `start .. start+15`,块内因果。
   每一行的 argmax 是"目标模型在这个位置之后会选的 token"。
3. **接受**:从 n = 0 开始,只要 `pred[n] == d[n]` 就 n += 1(最多 15)。
   本轮产出 `d[0..n−1] + [pred[n]]`,共 n+1 个。
4. **记账**:
   - 目标模型 cache 追加验证程序第 0..n 行的 K/V(`last` 与被接受的 n 个草稿)。
   - 这几行的特征送进 ctx 程序,算出的 K/V 追加进 drafter cache。
   - `start += n+1`;`last = pred[n]`(下一轮的锚点,它的特征要下一轮验证时才有)。
5. 到达生成上限或出现 EOS 就停。

**Prefill**(不计周期):

- 首 token 用 "sink" 变体单独跑一次(N=1,位置 0),drafter 用 "s" 档的 ctx 程序;
- 其余 prompt 用 "main" 变体跑一次;
- 最后一行的 argmax 是第一个生成的 token,它就是首轮的锚点,`start = prompt 长度`。

### 4.3 host 负责的事

host 只做三件事:**数据搬运**(把程序输出的 K/V 行写进 cache 缓冲区、把 5 个特征拼起来)、**argmax 与比对**、**选择执行哪段程序**。
host 不做任何数值变换,所有缩放、重量化都在芯片程序里完成。
在真实芯片上,cache 常驻 SRAM、由片上直接写入。这里由 host 每步重新预置,只影响模拟方式,不影响周期。

---

## 5. 程序接口规格

下面"类型"一栏:`f8` = FP8 E4M3,`bf16` = 双 E4M3(16 位),`i8` = int8,`f32` = float32。
`L` = 上下文容量 `lmax`,`kvd` = 8×128 = 1024。

### 5.1 目标模型程序 `@llama`(`QuantLlama.mlir(N)`)

**输入**

| 参数 | 形状 / 类型 | 说明 |
|---|---|---|
| `%x` | [N, 4096] f8(残差流为 16 位时是 bf16) | 嵌入,scale = `act["h0"]`,由 `step_inputs` 编码 |
| `%mask` | [N, L+N] i8 | 前 L 列:能看到的 cache 行;后 N 列:块内因果 |
| `%cos %sin` | [N, 32×128] i8 | q 的 RoPE 表 |
| `%cosk %sink` | [N, 1024] i8 | k 的 RoPE 表 |
| `%kcL{l} %vcL{l}` | [L, 1024] f8 | 第 l 层 KV cache |
| 权重 | `%wqL{l}`(i8 [4096, 4096])、`%sqL{l}`(f32 逐通道重量化系数)…;`%n1L{l} %n2L{l} %qnL{l} %knL{l} %nf`(i8 norm 权重);`%wlm %slm` | 静态参数 |

**输出**(按顺序;模拟器里依次叫 `out`、`out1`、`out2`……)

| # | 形状 / 类型 | 说明 |
|---|---|---|
| 0 | [N, 151936] bf16 | logits |
| 1 .. 72 | [N, 1024] f8 | 每层的新 k(RoPE 之后)、新 v,交替排列 |
| 73 .. 77 | [N, 4096] f8 | **5 个特征层的输出**,scale = `act["feat"]` |

**特征输出的实现**:第 l 层的残差加是 `h_{l+1} = add(hm_l, dn_l)`(注意力后的残差 + FFN 输出)。
程序对**同样两个输入**再做一次加法,输出系数换成特征的 scale:

```
feat_l = tsp.add(hm_l, dn_l) {scale_a = s(hm_l)/s_feat, scale_b = s(dn_l)/s_feat} -> f8
```

这样做的好处:

- 不改变目标模型自己的残差流(数值与不带特征的程序完全相同);
- 5 个特征共用一个 scale,host 只需把 5 个码字数组沿特征维拼起来(纯搬运),就是 ctx 程序要的 [N, 20480] 输入。

**两个变体**(`frontend_hf.variant`,共用同一批 int8 权重数组):

| 变体 | 用于 | 激活 scale 的校准范围 |
|---|---|---|
| `sink` | 首 token(位置 0)单独一次,N=1 | 所有行(含首 token) |
| `main` | prompt 其余部分、每轮验证 | 不含首 token;k、v 的 scale 与 sink 相同 |

### 5.2 drafter ctx 程序 `@dflash_ctx`(`QuantDFlash.ctx_mlir(N, var)`)

`var` 是档位:`""` 是普通行,`"s"` 是首 token 那一行。两档只是重量化系数不同,结构完全相同。

| 参数 | 形状 / 类型 | 说明 |
|---|---|---|
| `%feat` | [N, 20480] f8 | 5 个特征拼接,scale = 产出它的目标模型变体的 `act["feat"]` |
| `%cosk %sink` | [N, 1024] i8 | 这些行所在位置的 RoPE 表 |
| `%wfc` | [20480, 4096] i8 | fc 权重(逐通道) |
| `%sfc{var}` | [4096] f32 | fc 的重量化系数 |
| `%hn` | [4096] i8 | hidden_norm 权重 |
| `%wkL{l} %wvL{l} %knL{l}` | — | **与块程序共用**的 k/v 投影权重和 k_norm 权重 |
| `%skc{var}L{l} %svc{var}L{l}` | [1024] f32 | ctx 专用的重量化系数(输入是 th 而不是块的激活) |

计算过程:

```
fc  = requant_pc(feat · Wfc)                                  → f8, scale act["fc"]
th  = rmsnorm(fc, hn)                                         → f8, scale act["th"]
对每层 l:
  kp = requant_pc(th · Wk_l)                                  → f8, scale act["kpc{l}"]
  k  = rope(rmsnorm_head(kp, kn_l))                           → f8, scale = 块程序的 act["k{l}"]
  v  = requant_pc(th · Wv_l)                                  → f8, scale = 块程序的 act["v{l}"]
```

**输出**:k0, v0, k1, v1, …, k4, v4,每个 [N, 1024] f8。host 把它们写进块程序 cache 的第 `length .. length+N−1` 行。

### 5.3 drafter 块程序(`QuantDFlash.blk.mlir(16)`)

块程序就是一个 5 层的 Qwen3 `QuantLlama`,接口同 5.1(没有特征输出),区别只在数据:

- `%x` = [锚点, mask×15] 的嵌入,用目标模型的嵌入表;
- `%mask`:前 L 列里前 `length` 列为 1(已有的上下文),后 16 列**全为 1**(块内双向);
- `%kcL{l} %vcL{l}`:由 ctx 程序填充的上下文 K/V;
- lm_head 的 int8 码字与目标模型是**同一个数组对象**(`quantize_dflash(..., lm_codes=...)`),只是重量化系数 `%slm` 不同;
- 输出里块自己的 K/V 被丢弃(它们是 mask token 的,不进 cache)。

---

## 6. 数值规格

### 6.1 scale 公式汇总

记 `s(t)` = 张量 t 的激活 scale = 校准 max|t| × headroom / 448(headroom 默认 1)。

| 算子 | 参数 | 公式 |
|---|---|---|
| 矩阵乘 + `requant_pc` | 逐通道系数 | `s(x) × w_scale[o] / s(y)`,`w_scale[o] = max\|W[:, o]\| / 127` |
| `rmsnorm` | scale_in, scale_out | `s(x)`,`s(x) × s_w / s(y)`,`s_w = max\|w\| / 127` |
| `rmsnorm_head`(q/k norm) | scale_in, scale_out | `s(qp)`,`s(qp) × s_qn / s(q)` |
| `attention` | scale_qk, scale_out | `s(q) s(k) / √128`,`s(v) / (127 × s(att))`(概率以 1/127 为单位) |
| `add` | scale_a, scale_b | `s(a)/s(out)`,`s(b)/s(out)` |
| `lut`(SiLU) | 查表 | 表项 = encode(silu(decode(i) × s(g)) / s(sg)) |
| `mul` | scale | `s(sg) s(u) / s(gu)` |
| 特征加 | scale_a, scale_b | `s(hm_l)/s_feat`,`s(dn_l)/s_feat`,`s_feat = max_l max\|h_{l+1}\| / 448` |

RoPE 前后共用一个 scale:校准时 q 和 k 分别对 RoPE 前、后取最大值。

### 6.2 参考实现如何做到"逐位精确"

FP8 码字乘 2^9 后都是整数(`numerics.units`),int8 本身是整数,所以矩阵乘可以在整数里**精确**累加。

- 以前用 int64 做 numpy 矩阵乘,8B 模型一次前向要几分钟。
- 现在:如果累加值的上界 max|x| × max|w| × K < 2^53,就改用 float64 的 BLAS。2^53 以内的整数,float64 表示和加法都是精确的,结果与 int64 逐位相同,而 BLAS 比 numpy 的 int64 矩阵乘快得多。
- 权重的 float64 展开结果按对象缓存,上限 96 GB;8B 模型全部展开约 61 GB。

### 6.3 attention sink 问题与对策(核心设计决定)

**实测**:在 Qwen3-8B 上,用 189 个 token 的校准文本跑浮点前向,统计各特征层输出的绝对值。

| 层输出 | 最大值 | 去掉首 token 后最大值 | p99.9 | 中位数 |
|---|---|---|---|---|
| h2(第 1 层后) | 58.5 | 40.2 | 2.62 | 0.082 |
| h10(第 9 层后) | 22188 | 59.3 | 9.66 | 0.361 |
| h18 | 22625 | 72.0 | 13.6 | 0.519 |
| h26 | 22620 | 195.8 | 33.3 | 1.88 |
| h34 | 22570 | 729.9 | 77.8 | 5.88 |

从第 7 层起,残差的最大值一直在 22000 左右,而且只来自首 token。

**如果不处理**:以 h10 为例,scale = 22188/448 ≈ 49.5。

- FP8 最小正规数 2^-6 对应真实值 0.77;
- 最小次正规数 2^-9 对应 0.097;
- 绝对值小于约 0.05 的数直接变成 0。

而 h10 的**中位数只有 0.36**:一半以上的数要么只剩 1~2 位有效位,要么被清零。

**处理后**:不含首 token 时 scale = 59.3/448 ≈ 0.13,中位数 0.36 约等于 2.7 个单位,3 位尾数完整保留。

**对策**:

1. 目标模型按"首 token / 其余 token"分成两个变体(5.1 节),各用各的校准。
   首 token 的 prefill 单独跑一次 N=1。这对静态芯片很自然,多预编译一段程序而已。
2. 两个变体写同一份 KV cache,所以 **k、v 的 scale 必须相同**。k 经过逐 head RMSNorm,v 很小,首 token 并不会让它们变大,两边取最大值即可。
3. 特征 scale 也分两档:sink 变体约 22000/448,main 变体约 730/448。drafter 的 ctx 程序对应 `"s"` 档和 `""` 档。
4. 代价:首 token 那一行自己的特征被粗量化(scale 约 50),只影响 drafter 上下文里位置 0 的 K/V。

### 6.4 必须成立的不变量

违反下面任意一条,结果都会**静默**出错。`tests/test_dflash.py` 和 `quantize_dflash` 里有断言或构造保证。

| # | 不变量 | 保证方式 |
|---|---|---|
| I1 | 目标模型 sink / main 两个变体的 `act["k{l}"]`、`act["v{l}"]` 相同 | `variant(..., share=kv)` |
| I2 | drafter 块程序与两档 ctx 程序写同一份 cache:K/V scale 相同 | `quantize_dflash` 取块和上下文两边的最大值,ctx 档直接用块的 scale |
| I3 | ctx 程序 `var` 档的输入 scale = 产出特征的目标模型变体的 `act["feat"]` | `quantize_dflash(..., feat_scale={"": main.act["feat"], "s": sink.act["feat"]})` |
| I4 | drafter 的 lm_head 码字与目标模型相同(同一数组对象) | `lm_codes=base.weights["wlm"]`,并有测试检查 |
| I5 | 每轮开始时:目标模型 cache 行数 = drafter cache 行数 = `start` | 测试 `test_spec_dflash_equals_greedy` 检查 |

### 6.5 校准流程

1. **校准文本**:两个与评测无关的 prompt(冰箱原理、机器人学画画),套上 chat 模板后,取 GPU bf16 目标模型的 160 个 token 贪心续写。
2. **目标模型**:`float_forward` 跑完整序列。
   - `rec` 记所有行的最大值,供 sink 变体用;`rec_tail` 记第 1 行以后的最大值,供 main 变体用;两者在同一遍前向里得到。
   - `hid` 记下各层输出,用作 drafter 校准的特征。
3. **drafter**:
   - 用浮点目标模型的特征,`ctx_float` 算出整段上下文的 K/V。首 token 的统计记到 `"s"` 档,其余行记到 `""` 档。
   - 在校准文本上,从位置 30 起每隔 16 个位置取一个锚点,用 `draft_float` 起草一块,记下块程序各中间量的最大值。
4. **量化**:`quantize`(目标模型)、`variant`(main)、`quantize_dflash`(drafter)。权重 int8 逐通道,激活 FP8。

---

## 7. host 运行时规格

### 7.1 `LM` 的两处扩展(`tspc/specrun.py`)

- `LM.extra`:每次 `forward` 之后,存放 cache 更新之后的额外输出(只取前 N0 行,去掉档位补齐的行)。目标模型的 5 个特征就在这里。
- `LM.use(model)`:换一个模型变体(同一份 cache),返回原来的那个。程序缓存按模型对象区分,所以两个变体各编译各的。

### 7.2 `DFlashDrafter`

- `ctx(feat, positions, var)`:执行 ctx 程序,把输出写进块程序 cache 的末尾,`length += N`。容量不够时抛错。
- `draft(anchor, start)`:执行块程序,返回 15 个草稿。
- `log`:按 (程序, N) 记录调用,用于周期统计。
- `backend = "ref"` 用参考实现;`"sim"` 在模拟芯片上执行,同时累加周期。

### 7.3 `spec_dflash(target, drafter, prompt, n_new, sink=None, eos=None)` 伪代码

```python
target.reset(); drafter.reset()
rest = prompt
if sink:                                   # 首 token 单独一段
    target.use(sink); forward([p0]); append; drafter.ctx(特征, [0], "s"); target.use(main)
    rest = prompt[1:]
forward(rest, 因果); append; drafter.ctx(特征, 这些位置)   # prefill,不计周期
last, start = argmax(最后一行), len(prompt)
while 还没生成够 and 没有 EOS:
    d = drafter.draft(last, start)                        # 15 个草稿
    lg = target.forward([last] + d, 块内因果)             # N = 16
    n = 最长一致前缀长度(argmax(lg[i]) == d[i])
    target.append(第 0..n 行); drafter.ctx(第 0..n 行的特征, start..start+n)
    输出 += d[:n] + [argmax(lg[n])];start += n+1;last = 最后一个
```

### 7.4 为什么输出与贪心完全相同

芯片程序里所有运算都是**逐行独立**的:scale 全是静态的,没有按 batch 统计的量;注意力按 mask 只看允许看的行。
所以验证程序第 i 行的结果,和单独用 N=1 的程序处理同一个 token、同样的 cache 得到的结果**逐位相同**。
接受规则又保证每个产出的 token 都是"目标模型在该位置的 argmax",因此整个输出等于芯片上目标模型逐 token 贪心生成的结果。
测试在参考实现和模拟芯片两种后端上都验证了这一点。

注意:这里比较的对象是"芯片数值下的目标模型",不是 GPU bf16 的目标模型。量化本身会让目标模型的输出与 GPU 版有差别,这部分单独统计(第 11 节)。

---

## 8. 编译器与参考实现的改动

| 改动 | 位置 | 说明 |
|---|---|---|
| `tsp.rmsnorm_head` | `dialect.py`、`lowering.lower_rmsnorm_head`、`numerics.rmsnorm_head` | Qwen3 的逐 head q/k RMSNorm。head(128)会跨 320-lane 的 tile 边界,所以每个 head 的平方和用 MXM 乘一个"head 求和矩阵" G(kt, nt) 得到(预置时用 `grp:` 变换生成),再由 VXM 求 rsqrt 并乘权重 |
| 特征输出 | `QuantLlama.hidden_out` | 见 5.1 节 |
| 模型变体 | `frontend_hf.variant`、`_set_scales` | 同一批 int8 权重换一套激活 scale(`share` 指定保持不变的中间量) |
| 校准 | `float_forward(hid=, rec_from=, rec_tail=)`、`quantize(rec=)` | 记隐状态;按行范围统计;复用已有校准 |
| **调度 bug 修复** | `lowering.emit_out`、`_group_head`、`emit` | 见下文 |
| 参考实现加速 | `numerics.matmul_real`、`_wunits`;`driver._parse_cached` | float64 BLAS 精确路径 + 权重缓存;同一程序文本只解析一次 |
| DFlash 前端 | `frontend_dflash.py` | `load_dflash`、`ctx_float`、`draft_float`、`QuantDFlash`、`quantize_dflash` |

**调度 bug 的来龙去脉(给新手)**

残差加可以"融进"前面矩阵乘的输出指令:输出那条 VXM 指令顺手读残差、做加法,省一次读写。

有时残差所在的 SRAM slice 和本组其他读撞了读口,编译器会先把残差**搬**到另一个 slice:读、复制、写到新地址,然后再从新地址读。

问题出在顺序上。融合组里的矩阵乘输出指令先发出了,搬运指令后发出。调度器按程序顺序逐组安排,于是先排了融合组。

- 组里"从新地址读"那一步查内存状态时,新地址还没人写过,所以它被排到很早;
- 等轮到搬运组,它的写只需排在已有的读之后。

结果读排在了写的前一拍,模拟器报"读未初始化地址"。

这个 bug 一直存在,只是以前的程序恰好没触发:层模板复用编译时每层结构相同,走不到这条路径。
这次目标程序带特征输出,中间层和其他层结构不同,只能整体编译,于是暴露出来。

**修复**:搬运和残差读不再追加在末尾,而是插到本组**第一条指令之前**(`_group_head` 往回找本组最早的指令)。调度器先排搬运,再排整组。

---

## 9. 周期(性能)模型

**每轮的周期**(三段串行依赖:起草要等上一轮的特征,验证要等草稿):

```
T_轮 = T_块(16) + T_目标(16, 带特征) + T_ctx(档位(n+1))
```

**基线**:目标模型逐 token 贪心,每个 token 花 `T_目标(1)`。

**加速比** = (生成 token 数 × T_目标(1)) / Σ_轮 T_轮。两者都不计 prefill。

**芯片分配**(`examples/dflash_cycles.py` 的默认值,以编译能否放下为准):

| 程序 | 芯片 | 切法 |
|---|---|---|
| 目标模型 | 288 片 | 36 个流水线 stage(每 stage 1 层)× 张量并行 8 |
| drafter 块程序 | 48 片 | 5 个层 stage + lm_head 一个 stage,各张量并行 8 |
| drafter ctx 程序 | 8 片 | 张量并行 8 |

- ctx 程序按 N ∈ {1, 2, 4, 8, 16} 分档,实际行数补到不小于它的最小一档。
- 上下文容量 `lmax = 512`:prompt 最长 46,加 256 个新 token 和一块 16,够用。
- 周期与权重取值无关,所以编译时用占位的 scale 生成程序文本即可。
- 目标模型和 drafter 用 `compile_stacked(..., materialize=False)`:层模板编译,只算精确的调度,不展开整张指令表。

---

## 10. 测试与验证

| 测试 | 证明了什么 |
|---|---|
| `test_qknorm.py`(4 个) | `rmsnorm_head` 在模拟芯片上与参考实现逐字节一致,并接近浮点(含 head 跨 tile 边界的情况) |
| `test_qwen3.py` | 小 Qwen3 的浮点前向对上 transformers(误差 2e-3 以内);量化后在模拟芯片上逐字节对拍 |
| `test_dflash.py::test_lm_head_shared` | 不变量 I4 |
| `test_dflash.py::test_target_features_bytes` | 带特征输出的目标程序:模拟芯片 = 参考实现(逐字节);特征解码后接近浮点隐状态 |
| `test_dflash.py::test_ctx_and_block_bytes` | ctx 程序、块程序(双向 mask + 上下文 cache)在模拟芯片上逐字节对拍 |
| `test_dflash.py::test_ctx_matches_float` | ctx 程序算出的 K 接近 `ctx_float` |
| `test_dflash.py::test_spec_dflash_equals_greedy[ref/sim]` | 完整 DFlash 循环(参考实现,以及在模拟芯片上逐段执行)的输出 = 目标模型贪心;每轮接受数在 1..16;cache 行数记账(I5);sim 后端周期 > 0 |
| `test_dflash.py::test_spec_dflash_sink` | 首 token 单独变体的路径:输出 = 同样处理首 token 的贪心 |
| 全套 `tests/` | 调度修复没有破坏其他功能(融合、行切分、层模板等) |

**在真模型上的检查**:Qwen3-8B 的 numpy 浮点前向与 HF 最大差 1.7e-5,逐位置 argmax 100% 一致。

---

## 11. 实验与结果

### 11.1 已有

- GPU bf16 浮点基线 τ = **3.48**(8 个 prompt,块 16,`examples/dflash_float.py`)。
- Qwen3-8B 首 token 的激活量级见 6.3 节表格。

### 11.2 进行中(结果出来后补到这里)

1. **残差流格式选择**:比较 FP8 与 16 位残差流,以及是否把首 token 拆开,看芯片数值下的目标模型与 GPU bf16 贪心有多接近。
2. **芯片数值下的 τ**:`examples/dflash_chip.py`,8 个 prompt,每个至多 256 个 token。
3. **周期与加速比**:`examples/dflash_cycles.py dflash_chip.json`。

### 11.3 怎么复现

```bash
# 5090 服务器,仓库根目录
python examples/dflash_chip.py --resid act        # 参考实现跑解码循环,输出 dflash_chip.json(需要 HF 缓存里的 Qwen3-8B 和 drafter)
python examples/dflash_cycles.py dflash_chip.json # 编译各段程序,按每轮接受数算加速比
python -m pytest -q tests/test_dflash.py          # 小模型上的全部正确性检查
```

第一次运行会在 GPU 上生成校准文本(`~/dfl_cal.npz`),并跑浮点校准(`~/dfl_rec.pkl`)。之后都直接读缓存。

---

## 12. 已知限制与风险

| # | 问题 | 影响 | 计划 |
|---|---|---|---|
| R1 | drafter 训练时用的是 bf16 特征,这里是 FP8 | τ 可能低于浮点基线 | 用实验量出来;必要时特征改用 16 位 |
| R2 | 首 token 那一行的特征被粗量化 | 只影响 drafter 上下文位置 0 | 可接受;必要时那一行单独按层取 scale |
| R3 | 带特征输出的中间层与其他层结构不同,层模板编译可能拒绝 | 周期统计时目标程序可能只能整体编译(很慢)或要近似 | 若被拒,用不带特征的程序周期加 5 次加法的周期近似(加法相对整层很小) |
| R4 | 周期模型里 drafter 有自己一份 lm_head | 多占芯片,不影响延迟 | 实际部署可与目标模型的 head stage 分时共用(两者从不同时执行) |
| R5 | 参考实现跑 8B,每轮仍需数秒 | 8 个 prompt 的评测要几十分钟 | 可以接受 |
| R6 | 本期目标模型没开 norm 折叠和 down 行切分 | 绝对周期比之前 LLaMA-8B 的最优配置(331 µs)偏大 | 加速比是同配置下的比值,不受影响 |
| R7 | 只做了贪心 | — | 采样需要拒绝采样的接受规则,另做 |

---

## 13. 文件地图

```
tspc/frontend_dflash.py   DFlash:读权重、浮点实现(ctx_float / draft_float)、量化、ctx 程序生成
tspc/frontend_hf.py       Qwen3 / LLaMA 前端:float_forward、quantize、variant、QuantLlama(hidden_out)
tspc/specrun.py           运行时:LM(use / extra)、DFlashDrafter、spec_dflash
tspc/lowering.py          lower_rmsnorm_head;emit_out 调度顺序修复(_group_head)
tspc/numerics.py          rmsnorm_head;matmul_real 的 float64 精确路径
tspc/driver.py            参考实现(reference_all,解析缓存)
examples/dflash_float.py  GPU bf16 浮点基线(τ = 3.48)
examples/dflash_chip.py   芯片数值下的 τ
examples/dflash_cycles.py 周期与加速比
tests/test_dflash.py      正确性测试
docs/dflash_spec.md       本文
```

---

## 附录 A:校准中间量的名字

目标模型和 drafter 块程序(`float_forward` / `draft_float` 与 `QuantLlama.mlir` 共用):

| 名字 | 含义 |
|---|---|
| `h0` | 嵌入 |
| `a{l}` | 第 l 层 input_layernorm 输出 |
| `qp{l}` `kp{l}` | q/k 投影输出(q/k norm 之前) |
| `q{l}` `k{l}` | q/k norm 之后(RoPE 前后共用) |
| `v{l}` | v 投影 |
| `att{l}` | 注意力输出 |
| `o{l}` | o 投影 |
| `hm{l}` | 注意力后的残差 |
| `m{l}` | post_attention_layernorm 输出 |
| `g{l}` `u{l}` `sg{l}` `gu{l}` | gate、up、silu(gate)、silu(gate)·up |
| `dn{l}` | down 投影 |
| `h{l+1}` | 第 l 层输出 |
| `f` | 末层 norm 输出 |
| `logits` | logits |
| `feat` | 特征(5 个特征层输出的最大值) |

drafter ctx 程序另有:`feat`(输入特征)、`fc`、`th`(hidden_norm 输出)、`kpc{l}`(th 经 k 投影,k_norm 之前)。

## 附录 B:新手常见问题

**问:为什么不在模拟芯片上直接跑 8B 的整个解码循环?**
答:8B 模型一段程序展开后约 5000 万条指令(之前实测:展开编译 9 分钟、静态校验 2 分钟),每轮都逐拍模拟,几百轮就是几天。
参考实现与模拟芯片逐字节一致,这在小模型上逐段对拍过,完整循环也在模拟芯片上跑通过。所以大模型用参考实现算数值,用编译器算周期。

**问:为什么同一个模型要编译好几段程序?**
答:静态芯片的程序形状固定。1 个 token、16 个 token、首 token(另一套 scale)是三段不同的程序。实际系统也是预编译好几段,由 host 选。

**问:为什么 τ 在芯片数值下可能变低?**
答:目标模型和 drafter 都被量化了。drafter 的猜测变得更不准,目标模型自己的选择也和浮点版略有不同;drafter 是对着浮点目标模型训练的。

**问:mask token 是什么?**
答:词表里一个特殊 id(151669),相当于"此处待填"。drafter 在块内同时预测所有 mask 位置。

**问:为什么验证要把锚点也放进去?**
答:锚点是上一轮目标模型自己选出来的 token,它的 K/V 和特征还没算过。把它放在验证块的第 0 行,一次前向就把它算了,同时给出第一个草稿该接什么。
