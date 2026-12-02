# DeepSeek V4.1-Flash 的 Engram 上 TSP 模拟芯片 —— 设计规格(写给新手)

> **状态(2026-12-02)**:已完成，代码在提交 `633b50f`。
> - host 端的哈希与 V4.1-Flash 的 config 逐位吻合：表行数、压缩后的词表大小都对得上;
> - 整个 Engram 块在模拟芯片上与参考实现**逐字节一致**,与 float 参考的余弦约 0.997;
> - V4.1-Flash decode 每 token 多 14.9 µs(+2.5%,1698 → 1656 tok/s);host 查表的时间完全藏在前面各层的计算里。
>
> 本文描述的代码:`tspc/frontend_engram.py`、`tspc/zoo.py`(`EngramSpec`、`engram_core_cycles`、`estimate`)、
> `tspc/lowering.py`(`lower_egate`、`lower_conv`)、`tspc/numerics.py`(`engram_gate`、`conv_window`)、
> `examples/engram_v41.py`、`tests/test_engram.py`。

---

## 0. 一页看懂

**要做什么**:DeepSeek V4.1-Flash 在第 1、14 层各有一个 **Engram**。它用"以当前 token 结尾的最近 2/3/4 个 token"(n-gram)去一张很大的表里查向量,
经门控和短卷积以后加回残差流。我们要回答三个问题:

1. 这张表两层合计约 1966 亿参数,放在哪里?
2. 查表会不会拖慢 decode?
3. 查到以后的计算，在芯片上要花多少时间?

**怎么做**:拆成 host 和芯片两半。host 负责哈希和查表，芯片负责其余计算。

```
                     新 token x_t 确定(上一步的 argmax)
                               │
          ┌────────────────────┴─────────────────────────┐
          ▼                                              ▼
  host:哈希 + 查大表                              芯片:embedding → 第 0 层 → …
  第 1、14 层各取 24 行 × 256 维                          │
  e₁、e₁₄ 各 6 KB(FP8),经 PCIe 送上芯片                 │
          │                                              │
          ├──── 要在第 1 层开始前到达(窗口 12.7 µs)───►  第 1 层:Engram 块 → 注意力 → MoE
          │                                              …
          └──── 要在第 14 层开始前到达(窗口 192 µs)──►  第 14 层:Engram 块 → 注意力 → MoE
```

**结论**:

- **大表放 host 是对的**。放进 SRAM 要多 947 颗芯片，全模型现在才 1440 颗;放在 host,每个 token 只需搬 12 KB。
- **host 查表藏得住**。查哪几行只取决于输入 token,新 token 一确定就能开始取，和前面各层的计算重叠。
  最紧的是第 1 层，窗口只有 12.7 µs。host 端比送 embedding 多出的延迟只要小于约 12.4 µs 就零开销，默认按 5 µs 估 [假设]。
- **真正的代价在片上**。每层约 7.5 µs,两层合计每 token +14.9 µs。
  其中大头是 4 份残差流的 norm、门控、卷积，它们挤在同一颗芯片上排队。

**结构可信度**:V4.1 只公开了 config,计算图是按 DeepSeek 开源的 Engram 参考实现(`github.com/deepseek-ai/Engram` 的 `engram_demo_v1.py`)写的。
有两处能和 config 逐位核对：两层大表的行数 384006168 / 384016682,以及压缩后的词表大小 99092(第 5.5 节)。

**正确性保证**:芯片程序在模拟芯片上与 numpy 参考实现逐字节一致。覆盖了逐 token decode、一次验证多个 token、投机解码只接受一部分时的回滚，
残差流 FP8 / 16 位、单芯片 / 多芯片都测过(第 12 节)。

---

## 1. 背景知识(新手必读)

### 1.1 Engram 是什么

普通的 embedding 是"一个 token 查一行"。Engram 查的是 **n-gram**:以当前位置结尾的连续 2 个、3 个、4 个 token。

n-gram 的种类太多了。压缩后的词表有约 10 万个 token,三元组就有 10^15 种，不可能每种一行。所以用**哈希**把 n-gram 映射到固定大小的表里。

- 不同的 n-gram 可能撞到同一行。为了减轻碰撞，每种 n 用 **8 个不同的哈希(头)**,各查一张子表，查出的 8 行拼起来用。
- 一个位置共查 3 种 n × 8 个头 = 24 行，每行 256 维，拼成 6144 维的向量 **e**。

查到的 e 不是直接加进残差流，而是:

1. 先由当前的隐状态决定"这次要不要用、用多少"(**门控**,每个 token 一个 0~1 之间的标量);
2. 再过一个短卷积;
3. 最后加回残差流。

**关键性质:查哪几行只取决于输入 token,与隐状态无关。** 所以 token 一确定就能开始取数，不必等前面的层算完。这正是能把大表放在 host 内存里的前提。

### 1.2 hyper-connection:残差流有 4 份

V4 / V4.1 的残差流不是一份 d 维向量，而是 `hc_mult = 4` 份，每份 d = 5120 维。本文把第 m 份叫"分支 m"。

Engram 对每个分支各算一个门、各做一次卷积，但查表得到的 v 由 4 个分支共用。层与层之间这 4 份怎么混合不在本文范围,zoo 里标为 [近似]。

### 1.3 TSP 与量化

芯片和量化的基础知识见 [`dflash_spec.md`](dflash_spec.md) 的 1.4、1.5 节。本文只用到:

- 激活是 FP8 E4M3,整个张量共用一个 scale(= 校准时的 max|x| × headroom / 448);
- 线性层权重是 int8,每列一个 scale;norm 和卷积的权重是 int8,整个张量一个 scale;
- 残差流可选 16 位(双 E4M3)。

### 1.4 decode 流水线与"预取窗口"

按模型库(`tspc/zoo.py`)的切法,V4.1-Flash 用 36 个 stage × 40 颗芯片 = 1440 颗。一个 token 依次流过各 stage。

第 l 层的 Engram 开始之前，前面的层要先算一段时间，这段时间就是 host 取数的**预取窗口**。第 1 层前面只有第 0 层，所以它的窗口最小。

### 1.5 名词表

| 名词 | 解释 |
|---|---|
| n-gram | 以当前位置结尾的连续 n 个 token,n = 2, 3, 4;序列开头不够时用 pad 补 |
| 压缩词表 | 把归一化后文字相同的 token 合并成一个 id(129280 → 99092),哈希用压缩后的 id |
| 头 / head | 每种 n 用 8 个不同的素数取模，各对应一张子表 |
| 大表 | 一层的 24 张子表首尾相接成一张表，行数 = config 的 `engram_num_embeddings` |
| e | 一个位置查出的 24 行 × 256 维，拼成 6144 维 |
| 分支 m | hyper-connection 的第 m 份残差流 |
| 门 g | 每个 token、每个分支一个标量，经 σ 后落在 (0, 1) |
| 短卷积 | 深度卷积(每个通道各自卷),核长 4、膨胀 4,只看本分支自己的过去 |
| 卷积历史 | 短卷积需要的之前 12 个位置的输入行;模拟时由 host 保存(4.2 节) |
| 预取窗口 | 从新 token 确定到该层 Engram 开始的时间 |
| 核心 | Engram 块里投影之后的部分:norm、门控、卷积、残差加 |
| 参考实现 / ref | numpy 实现的芯片数值，与模拟芯片逐字节一致 |

---

## 2. 目标与非目标

**目标**

1. host 端的流程(词表压缩、哈希、查表)按参考实现来，能和 V4.1 config 核对的地方都逐位核对。
2. 写出 Engram 块的芯片程序，在模拟芯片上与参考实现逐字节一致。要支持逐 token decode、一次验证多个 token,以及投机解码只接受一部分时的回滚。
3. 把 Engram 计入模型库的性能模型：片上要多少周期,host 取数能不能藏住。

**非目标(本期不做)**

- 用 V4.1 的真实权重。精度只在随机权重上测，真实权重没有下载。
- hyper-connection 的混合本身，以及整个 V4.1 在模拟芯片上端到端地跑。
- 实测 host 取数的延迟。现在是假设值。
- 树式投机解码下的膨胀卷积。
- prefill 的性能。

---

## 3. 规格:V4.1-Flash 的 config

| config 字段 | 值 | 含义 |
|---|---|---|
| `engram_layer_ids` | [1, 14] | 哪几层有 Engram(在该层注意力之前) |
| `engram_max_ngram_size` | 4 | n = 2, 3, 4 |
| `engram_n_heads` | 8 | 每种 n 有 8 个哈希头 |
| `engram_head_dim` | 256 | 每行 256 维 |
| `engram_vocab_size` | 16000000 | 每张子表行数的起点,从这里往上取素数 |
| `engram_num_embeddings` | [384006168, 384016682] | 两层大表的行数 |
| `engram_compressed_vocab_size` | 99092 | 压缩后的词表大小 |
| `hidden_size` | 5120 | d |
| `hc_mult` | 4 | 残差流份数 M |
| `vocab_size` | 129280 | 原词表 |

config 里没有、按参考实现默认值取的：短卷积核长 K = 4,pad id = 2,哈希乘数的随机种子 = 0(V4.1 用的种子没有公开)。

**推出来的量**

- 每层每个位置查 3 × 8 = 24 行,E = 24 × 256 = **6144** 维。
- 大表：每层约 384M 行 × 256 维 ≈ 983 亿参数，两层 **1966 亿**;按 FP8 存是 196.6 GB。
- 片上投影：每层一个 W_V、4 个 W_K,共 (1 + M)·E·d = 5 × 6144 × 5120 ≈ **1.57 亿**参数。
- 短卷积：膨胀 = 最大 n-gram = 4,所以要保存 (K − 1) × 4 = **12** 行历史。

---

## 4. 总体架构

### 4.1 一层 Engram 算什么

```
host:
  e = 拼接_{n=2..4, 头=0..7} 大表[ offset[n,头] + (⊕_j c[t−j]·mult[j]) mod p[n,头] ]      [6144] FP8

芯片(每层;4 个分支共用 v):
  v   = e·W_V                                                    [5120]
  对 m = 0..3:
    k   = e·W_K[m]
    s   = ( RMSNorm(k)·wk[m] ) · ( RMSNorm(h_m)·wh[m] ) / √d       点积，每个 token 一个标量
    g   = σ( sign(s) · √max(|s|, 1e-6) )                          门
    u   = g · v
    un  = RMSNorm(u)·wc[m]                                        这一行也存进卷积历史
    c   = SiLU( Σ_{j=0..3} cw[m][j] ⊙ un[t − (3−j)·4] )            深度卷积，膨胀 4
    h_m ← h_m + u + c
```

c 是 token 位置 t 上的值;`un[t − 12]`、`un[t − 8]`、`un[t − 4]` 来自卷积历史或本步更早的行。

### 4.2 host 与芯片的分工

| | host | 芯片 |
|---|---|---|
| 做什么 | 词表压缩、哈希、查大表、保存 token 历史 | 投影、norm、门控、卷积、残差加 |
| 为什么 | 哈希要 64 位整数乘法、异或、取模，芯片没有;大表 197 GB,SRAM 放不下 | 这些是每 token 都要做的稠密计算 |
| 每 token 的数据 | 送上芯片：每层 e 6 KB | — |

卷积历史在模拟里由 host 保存，每步作为程序输入送进去，和 Gated DeltaNet 的短卷积一样。
真实芯片上它应当像 KV cache 一样常驻 SRAM,每层 4 × 12 × 5120 字节 = 240 KB,不经过 host。
所以性能模型不计它的搬运。

### 4.3 一步 decode 的时序

1. 上一步的 argmax 得到新 token x_t。host 照常把 embedding 送进第 0 层。
2. **同时**,host 用 x_{t−3..t} 算第 1、14 层的哈希，从大表取 24 行，拼成 e₁、e₁₄,送往这两层所在的 stage。
3. 芯片上第 0 层算完(12.7 µs)后，第 1 层的 Engram 开始，此时 e₁ 必须已经到了。
4. 第 14 层的 Engram 在约 192 µs 时开始,e₁₄ 早已到达。
5. 每层 Engram 输出 4 行 un(每个分支一行),追加进卷积历史，供后面的 token 用。

---

## 5. host 端规格(`frontend_engram.py`)

### 5.1 词表压缩 `compress_lookup(tokenizer_json)`

对原词表的每个 id 单独解码，按解码出的文字归类，文字相同的合并成一个新 id。新 id 按首次出现的顺序编号。

- **归一化**:NFKC → NFD → 去重音 → 小写 → 连续空白合并成一个空格 → 去首尾空白。
- **单独一个空格的 token 要保留**:合并空白之后，如果整串只是一个空格，先换成占位字符 U+E000,去首尾空白之后再换回空格。
  不做这一步，空格类 token 会被归一化成空串，与别的 token 混在一起。
- **解码出半个 UTF-8 字符的 token**(解码结果含 U+FFFD):不归一化，直接用原 token 字符串当键。
- 需要 `tokenizers` 库;tokenizer.json 只当数据读。

### 5.2 表大小 `table_primes(layer_ids, max_n, heads, vocab_size)`

每张子表的行数是一个素数，取法如下：

- 按层的顺序、每层按 n = 2, 3, 4 的顺序;
- 每种 n 都从 `engram_vocab_size`(16,000,000)往上，依次取 8 个**还没被用过**的素数;
- 所有层、所有 n 共用同一个"已用"集合，所以 48 张子表大小互不相同。

结果是第 1 层拿到大于 1600 万的前 24 个素数，第 14 层拿到接下来 24 个。一层的大表行数就是这 24 个素数之和。

### 5.3 哈希 `NgramHash`

```
c   = lookup[tokens]                    压缩后的 id
pad = lookup[pad_id = 2]
对每个位置 t、每种 n = 2..4:
    mix = c[t]·mult[0] ⊕ c[t−1]·mult[1] ⊕ … ⊕ c[t−n+1]·mult[n−1]      (t−j < 0 时用 pad)
    对每个头 h:行号 = offset[n,h] + mix mod p[n,h]
```

- **乘数** `mult`:每层一组 4 个奇数。第 l 层用 `default_rng(seed + 10007·l)` 生成 r ∈ [0, half),`mult = 2r + 1`。
  其中 `half = (int64 最大值 // 压缩词表大小) // 2`,保证 c × mult 不溢出 int64。
- **偏移** `offset`:24 张子表按 (n, 头) 的顺序首尾相接，偏移是前面各表行数的累加。所以每层只有一张大表。
- **输出排列**:`hash(tokens, l)` 返回 [T, 24],列按 (n, 头) 排列。查出的 24 行按这个顺序拼成 e。
- **每步只需最近 3 个 token**:位置 t 的哈希只用到 x_{t−3..t}。`hash(tokens, l, start)` 可以只给最后几个 token,结果相同(有测试)。

### 5.4 大表

- 大表在 host 内存里存成 FP8 码字，每层一个 scale:`act["e"] = max|表| / 448`(`table_codes`)。
- 查表就是按行号取行:`table[idx].reshape(N, 6144)`,结果直接是芯片程序的输入 `%e`。

### 5.5 两处逐位核对

| 核对 | 按参考实现算出 | config | 结果 |
|---|---|---|---|
| 两层大表行数 | 384006168 / 384016682 | `engram_num_embeddings` 相同 | 逐位相同(`test_v41_table_sizes`) |
| 压缩词表大小 | 用 V4.1-Flash 的 tokenizer.json 得到 99092 | `engram_compressed_vocab_size` = 99092 | 逐位相同 |

不做 5.1 节的空格保留时，压缩结果是 99250。可见 config 的数字就是这套归一化算出来的。

素数的取法(起点、次序、共用已用集合)只要有一处不同，行数就对不上。所以这两处吻合，说明 V4.1 的 host 端流程与参考实现相同。

唯一没公开的是乘数的随机种子。它只决定取哪几行，不影响表的形状和任何代价。但要用真实权重算出正确数值，必须知道它(第 13 节)。

---

## 6. 芯片程序接口 `@engram`(`QuantEngram.mlir(N)`)

N 是本步的 token 数:decode 时为 1,一次验证多个 token 时为几个。

**输入**

| 参数 | 形状 / 类型 | 说明 |
|---|---|---|
| `%e` | [N, 6144] f8 | host 查出的 e,scale = `act["e"]` |
| `%h{m}` | [N, d] f8(16 位残差流时为 bf16) | 第 m 份残差流,scale = `act["h{m}"]` |
| `%wv`、`%sv` | i8 [6144, d]、f32 [d] | W_V 的码字和逐列重量化系数 |
| `%wk{m}`、`%sk{m}` | 同上 | W_K[m] |
| `%nk{m}`、`%nh{m}`、`%nc{m}` | i8 [d] | 三个 RMSNorm 的权重(对 k、h、u) |
| `%hist{m}` | [12, d] f8 | 卷积历史:之前 12 个位置的 un,scale = `act["un{m}"]` |
| `%cw{m}` | i8 [4, d] | 卷积权重 |

**输出**(依次叫 `out`、`out1`……)

| # | 形状 / 类型 | 说明 |
|---|---|---|
| 0 .. M−1 | [N, d],与残差流同格式 | 新的残差流 h_m + u + c,scale = `act["ho{m}"]` |
| M .. 2M−1 | [N, d] f8 | un:host 追加进卷积历史 |

**程序内容**(每个分支依次):`requant_pc` 线性层 → `tsp.rmsnorm`(k、h)→ **`tsp.engram_gate`** → `tsp.rmsnorm`(u)
→ **`tsp.conv1d`**(带 `silu`、`dilation = 4`)→ `tsp.add`(u + c)→ `tsp.add`(加回残差流)。

---

## 7. 数值规格

### 7.1 scale 公式

记 `s(t)` = 张量 t 的激活 scale = 校准 max|t| × headroom / 448;`s_w` = 对应权重的逐张量 scale = max|w| / 127。

| 算子 | 参数 | 公式 |
|---|---|---|
| 线性层 + `requant_pc` | 逐列系数 | `s(e) × w_scale[o] / s(y)`,y 为 v 或 k_m |
| `rmsnorm`(k) | scale_in, scale_out | `s(k)`,`s(k) × s_nk / s(kn)` |
| `rmsnorm`(h) | scale_in, scale_out | `s(h)`,`s(h) × s_nh / s(hn)` |
| `engram_gate` | scale, scale_out | `s(kn) × s(hn) / √d`,`s(v) / s(u)` |
| `rmsnorm`(u) | scale_in, scale_out | `s(u)`,`s(u) × s_nc / s(un)` |
| `conv1d` | scale_x, scale_w, scale_out | `s(un)`,`s_cw`,`s(c)` |
| `add`(u + c) | scale_a, scale_b | `s(u)/s(o)`,`s(c)/s(o)` |
| `add`(残差) | scale_a, scale_b | `s(h)/s(ho)`,`s(o)/s(ho)` |

`s(e)` 例外：它不来自校准，而是直接取 max|大表| / 448。

### 7.2 `tsp.engram_gate` 的数值

门要的是 k 和 h 的点积，即跨整个 5120 维求和。VXM 只能逐 lane 运算，跨 lane 求和要借 MXM:乘一个全 1 矩阵，每个输出 lane 都得到输入各 lane 之和。
做法与 FP8 RMSNorm 求 Σx² 相同:

```
p[j] = E4M3( k[j]·h[j] / 448 )          VXM "gprod",逐元素
Σ    = Σ_j p[j],以 2^-9 为单位          MXM 乘全 1 矩阵，各 tile 在 int32 里精确累加
s    = Σ · 2^-9 · 448 · scale
g    = σ( sign(s) · √max(|s|, 1e-6) )    VXM "gate",float32,存进累加器 slot(每个 token 一个)
u[j] = encode( v[j] · g · scale_out )     VXM "gmul",逐 tile
```

- **为什么除以 448**:两个 E4M3 相乘最大 448²,超出 E4M3 的范围;除以 448 后不会溢出。代价是很小的乘积会掉进次正规数或变成 0。
- **为什么是精确的**:E4M3 码字乘 2^9 都是整数，所以 MXM 的累加是精确整数。int32 不溢出的条件是 D × 448 × 2^9 < 2^31,即 D < 9362;d = 5120 满足。
- **误差来源**:只有每个乘积舍入到 E4M3(3 位尾数)。测试 `test_engram_gate_op` 检查与浮点定义的差在最大值的 7% 以内。
- **限制**:k、h 必须是 FP8,不支持 int8 或 16 位输入。h 即使是 16 位残差流也没关系，因为进门控之前已经过 RMSNorm,输出是 FP8。

### 7.3 膨胀短卷积

`tsp.conv1d` 新增属性 `dilation`。把历史和本步输入拼成 `xx = [hist((K−1)·dil 行) | x]`,本步第 n 个新 token 的输出为:

```
y[n] = SiLU( Σ_{t=0..K−1} xx[n + t·dil] ⊙ w[t] )
```

即抽头间隔 dil 个位置。V4.1 的 K = 4、dil = 4,hist 为 12 行。K ≤ VXM ALU 数 / 2 时，一条 VXM 指令就算完一个 tile。

树式投机解码(`parents`)沿祖先链取窗口，目前不支持与膨胀同时使用，会报错。

### 7.4 精度

小尺寸配置下(d = 320,M = 2,最大 n-gram 3,每种 n 2 个头，每行 64 维;随机权重;64 个 token 校准,headroom 1.25):

- Engram 的增量(输出残差流 − 输入残差流)与 float64 参考的**余弦约 0.997**,相对误差 6~8%;
- 测试的门槛是余弦 > 0.99。

---

## 8. host 运行时 `EngramRunner`

一个 `EngramRunner` 负责一层 Engram,维护两样状态:

- `toks`:已确认的 token 历史(哈希只需要最近 3 个);
- `hist[m]`:每个分支的卷积历史，最近 12 行 un 的码字。

**`step(tokens_new, h_codes, keep=None)`**

1. `gather`:把本步 N 个新 token 接到历史后面，只对最后 N + 3 个 token 算哈希，再查大表，得到 `%e`。
2. 按 N 取出(或编译并缓存)这一档程序，送入 e、残差流、卷积历史和权重，然后执行:
   - `backend = "sim"`:在模拟芯片上执行;`check = True` 时每步都与参考实现逐字节对拍，不一致就断言失败;
   - `backend = "ref"`:只用参考实现。
3. 只把前 `keep` 个 token 记入 `toks`,把每个分支输出 un 的前 `keep` 行追加进卷积历史，再截到最后 12 行。
4. 返回每个分支的新残差流。

**为什么回滚是对的**:程序里所有运算都逐行独立，只有卷积会看更早的行，而且只看更早、不看更晚。
所以一次验证 4 个 token、只接受前 2 个时，这 2 行的输出和只送这 2 个 token 时完全相同。
host 只需不把后 2 行记进历史，就等于它们从没来过。`test_engram_rollback` 逐字节验证了这一点。

---

## 9. 编译器与模拟器的改动

| 改动 | 位置 | 说明 |
|---|---|---|
| `tsp.engram_gate` | `dialect.EngramGateOp`;`lowering.lower_egate`;`numerics.engram_gate` / `gate_prod` / `gate_val` / `gate_apply`;`driver` 的参考实现 | 见 7.2 节和下文 |
| VXM 新功能 `gprod` / `gate` / `gmul` | `sim.py`(`_CODE_OPS` 与 VXM 函数);`scheduler._VACC_FNS`、`_VACC_READERS` | `gate` 写累加器 slot,`gmul` 读它。调度器据此保证先写后读;模拟器在 gate 未就绪时报 Hazard |
| `conv1d` 的膨胀 | `dialect.Conv1dOp.dilation`;`lowering.lower_conv`;`numerics.conv_window` / `conv1d`;`driver` | 见 7.3 节 |
| 层模板 patch | `stack.PATCH["egate"]` | 层模板复用时，每层的 scale / scale_out 写进对应的 gate / gmul 指令 |
| 时间拆解 | `breakdown.OP_NAME["egate"]` | 显示为"Engram 门控" |
| Engram 前端 | `frontend_engram.py` | host 端、float 参考、量化、MLIR 生成、host 循环 |
| 性能模型 | `zoo.EngramSpec`、`engram_core_cycles`、`ENGRAM_FIT`、`layer_chain`、`estimate` | 见第 10 节 |

**`lower_egate` 怎么排指令(给新手)**

整个算子放在 stage 的第一颗芯片上。

1. 预置几行全 1,装进 MXM plane 0,得到全 1 矩阵。
2. 对每个 token b:
   - 对每个 tile:读 k、h 的这个 tile,用 VXM `gprod` 逐元素相乘，送进 MXM 累加;
   - 最后一个 tile 用 `MatvecOut` 取出总和(已广播到所有 lane);
   - VXM `gate` 算出 g,存进第 `vs + b` 个累加器 slot,不写 SRAM。
3. 再对每个输出 tile:读 v,用 VXM `gmul` 乘上 slot 里的 g,编码后写回或发给下游。

所以每个 token 每个分支要把 d 维走两遍。核心周期里"M × tile 数 × token 数"那一项就来自这里(第 10.2 节)。

**试过但撤回的**:把 4 个分支轮流分到 4 颗芯片上。验证 5 个 token 时快 4%,单 token 反而慢 12%(7317 → 8214 拍),因为跨芯片要多走链路。
decode 以单 token 为主，所以没采用。

---

## 10. 性能模型(`tspc/zoo.py`)

### 10.1 在层链上插两段

`layer_chain` 在有 Engram 的层的注意力之前插入两段:

| 段 | 性能模型的 Layer | 含义 |
|---|---|---|
| `engram k/v` | `Layer(E, (1+M)·d, B)` | 一次 [B, 6144] × [6144, 5 × 5120] 的矩阵乘(W_V 和 4 个 W_K 并排) |
| `engram core` | `Layer(0, M·d, B, fixed=engram_core_cycles(...))` | 投影之后的部分，周期用下面的拟合公式 |

片上投影的权重计入该层的权重字节，影响芯片数;大表算作 host 参数，不占 SRAM。

### 10.2 核心周期的拟合

核心部分是一串逐 token 的 VXM 运算加全 1 求和，不好用"装权重 + 算"的通用模型描述，所以用周期级模拟拟合:

```
核心周期 = 1339.4 + 417.3·M + 21.7·M·T·B + 21.4·T          T = ⌈d / 320⌉(tile 数),B = 本步 token 数
```

- 固定约 1340 拍：链路一跳加各段的流水延迟;
- 每个分支约 420 拍;
- 每个分支、每个 tile、每个 token 约 22 拍：就是 9 节说的"d 维走两遍"。

**拟合数据**(`examples/engram_v41.py --fit`):核心周期 = 整块程序 − 只有投影的程序，张量并行 8,最大 n-gram 4、8 个头、每行 256 维。单位：拍。

| d | M = 1(N=1 / N=5) | M = 2 | M = 4 |
|---|---|---|---|
| 1280 | 1997 / 2449 | 2308 / 3141 | 3539 / 4970 |
| 2560 | 1921 / 2859 | 2592 / 3980 | 3867 / 6450 |
| 5120 | 2411 / 3857 | 3325 / 6043 | 4729 / 10355 |

18 个点，拟合误差平均 2.8%、最大 9.4%。

### 10.3 预取窗口与停顿

```
窗口(第 l 层)= chain_cycles(该层 Engram 之前的所有段)          从新 token 确定到该层 Engram 开始
取数时间     = host_us + B × 6144 字节 / host 带宽
停顿         = Σ_层 max(0, 取数时间 − 窗口)                         加到每步时间上
```

- `host_us` [假设,默认 5 µs]:host 端比送 embedding 多出的固定延迟，包括哈希、主存随机读 24 行、PCIe DMA 启动;
- `host_gbps` [假设,默认 25 GB/s]:PCIe Gen4 x16 的有效带宽。

各层的停顿直接相加，偏保守:V4.1 只有第 1 层可能停顿，所以没有影响。

### 10.4 模拟芯片对照

真实尺寸的一个 Engram 块(d = 5120,M = 4),张量并行 8:

| N(本步 token 数) | 模拟芯片 | 性能模型 | 模型偏差 |
|---|---|---|---|
| 1 | 7317 拍 = 8.13 µs | 7861 拍 = 8.73 µs | +7% |
| 5 | 12939 拍 = 14.38 µs | 13420 拍 = 14.91 µs | +4% |

在 V4.1 的实际切法(每 stage 40 颗芯片)下，一层的增量约 7.5 µs:

- 投影约 1.0 µs;
- 核心约 5.2 µs;
- 其余约 1.2 µs 是链上多出两段的衔接开销。

---

## 11. 结果

### 11.1 V4.1-Flash decode(上下文 8k)

| | B = 1 | B = 5 | B = 16(外推) |
|---|---|---|---|
| 每步时间 | 603.8 µs(1656 tok/s) | 671.8 µs | 884.0 µs |
| 其中 Engram 片上 | +14.9 µs(+2.5%) | +27.3 µs | +61.3 µs |
| 第 1 层窗口 / 取数 | 12.7 / 5.2 µs | 13.9 / 6.2 µs | 18.4 / 8.9 µs |
| 第 14 层窗口 / 取数 | 192.4 / 5.2 µs | 216.4 / 6.2 µs | 294.2 / 8.9 µs |
| 停顿 | 0 | 0 | 0 |
| host → 芯片带宽 | 20 MB/s | 92 MB/s | 222 MB/s |

- B 是一步处理的 token 数(批量，或投机解码一次验证的个数)。核心周期只按 N ≤ 5 拟合过，所以 B = 16 是外推。
- 不算 Engram 的片上计算时是 588.8 µs(1698 tok/s)。
- 大表也放进 SRAM 的话，要多 947 颗芯片(196.6 GB ÷ 每颗可用 207 MB)。

### 11.2 host 延迟的敏感度(B = 1)

| `host_us` | 5 | 10 | 12.5 | 15 | 20 |
|---|---|---|---|---|---|
| 停顿(µs) | 0 | 0 | 0.09 | 2.6 | 7.6 |
| tok/s | 1656 | 1656 | 1656 | 1649 | 1636 |

临界值约 12.4 µs(第 1 层窗口 12.65 µs 减去 6 KB 的传输时间 0.25 µs)。超过以后，多出多少就慢多少，第 14 层始终不会停顿。

### 11.3 怎么读这些结果

1. **大表放 host 几乎没有代价**。每 token 只搬 12 KB,带宽需求是 PCIe 的千分之一;延迟有第 0 层的计算挡着。
   真正要担心的是 host 实现：哈希 + 两次 24 行的随机主存读 + 一次 DMA,要在约 12 µs 内完成。这个数没有实测。
2. **片上的 2.5% 主要花在排队**。4 个分支的核心计算挤在 stage 第一颗芯片上，一个接一个做。
   按分支分到多颗芯片对单 token 反而更慢(9 节)。
3. **多 token 时代价线性增长**。核心里每个 token 都要把 d 维走两遍,B = 5 时 Engram 每步 +27 µs,B = 16 时 +61 µs。
   对投机解码来说，这部分和 DFlash 文档里"验证 N 个 token 不是免费的"是同一类问题。

### 11.4 怎么复现

```bash
python examples/engram_v41.py <V4.1-Flash 的 config.json>                        # 性能模型:11.1 节的表
python examples/engram_v41.py <config.json> --tokenizer tokenizer.json            # 另核对压缩词表 = 99092(需要 tokenizers)
python examples/engram_v41.py <config.json> --sim                                 # 另编译真实尺寸的块，对照 10.4 节
python examples/engram_v41.py --fit                                               # 重新拟合 ENGRAM_FIT(18 个点)
python -m pytest -q tests/test_engram.py
```

---

## 12. 测试与验证(`tests/test_engram.py`,13 个)

| 测试 | 证明了什么 |
|---|---|
| `test_v41_table_sizes` | 按参考实现的素数取法，两层表行数与 V4.1 config 逐位相同 |
| `test_hash_matches_definition` | 向量化的哈希 = 逐位置按定义算;只给最后几个 token 时结果相同 |
| `test_engram_gate_op`(2 个) | 门控算子：模拟芯片 = 参考实现(逐字节,1 行 × 320 维、3 行 × 1000 维);参考实现与浮点定义的差在 7% 以内 |
| `test_conv_dilation`(3 个) | 膨胀卷积(N = 1 / 4 / 5,膨胀 3 / 3 / 2):逐字节对拍，并与浮点定义接近 |
| `test_engram_block`(3 个) | 完整 Engram 块：逐 token 10 步 + 一次验证 4 个，每步逐字节对拍;FP8 / 16 位残差、1 / 2 颗芯片;增量与 float 的余弦 > 0.99 |
| `test_engram_rollback` | 验证 4 个只接受 2 个之后，后续输出与只送那 2 个完全相同 |
| `test_zoo_engram` | 模型库按 config 解析出的 Engram 形状;窗口 > 默认取数时间;取数变慢时，停顿正好是超出窗口的部分 |
| `test_cost_program_compiles_tp` | 计周期用的程序在张量并行 4 下也能编译执行，并逐字节对拍 |

全套 `tests/` 262 个通过。非 Engram 模型在模型库里的数字与改动前完全相同。

---

## 13. 已知限制与风险

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| R1 | 没用 V4.1 的真实权重 | 精度只在随机权重上测过 | 代价与权重取值无关，性能结论不受影响 |
| R2 | 哈希乘数的随机种子未公开 | 用真实权重时查到的行和训练时不同，数值不对 | 不影响形状和代价;要跑真权重必须先拿到种子 |
| R3 | host 取数延迟按 5 µs 假设 | 超过约 12.4 µs 时第 1 层会停顿 | 未实测;11.2 节给出了敏感度 |
| R4 | 大表按 FP8 存，每层一个 scale | 真实模型可能是 bf16,FP8 表的量化误差没有用真权重评估 | 改 bf16 时每 token 24 KB,仍远小于带宽 |
| R5 | 4 个分支的核心挤在一颗芯片上 | 多 token 验证时线性增长 | 分到多颗芯片单 token 更慢，已撤回 |
| R6 | B = 16 超出拟合范围(N ≤ 5) | B = 16 的数字是外推 | 需要时补拟合点 |
| R7 | hyper-connection 的混合本身是 [近似] | 整体时间的绝对值有误差 | Engram 的增量部分不依赖它 |
| R8 | 树式投机解码不支持膨胀卷积 | 树式验证时 Engram 块编不出来 | 需要时把祖先链按膨胀取窗口 |
| R9 | `engram_gate` 不支持 16 位 / int8 的 k、h | — | 按当前结构它们总是 FP8(RMSNorm 的输出) |

---

## 14. 文件地图

```
tspc/frontend_engram.py   Engram:词表压缩、素数、哈希、float 参考、量化、MLIR 生成、EngramRunner
tspc/zoo.py               EngramSpec、engram_core_cycles / ENGRAM_FIT、layer_chain 插段、estimate 的预取窗口与停顿
tspc/dialect.py           EngramGateOp;Conv1dOp.dilation
tspc/lowering.py          lower_egate;lower_conv 的膨胀
tspc/numerics.py          gate_prod / gate_val / gate_apply / engram_gate;conv_window、conv1d 的膨胀
tspc/sim.py               VXM 的 gprod / gate / gmul
tspc/scheduler.py         gate / gmul 的累加器 slot 依赖
tspc/stack.py             层模板的 egate patch
tspc/breakdown.py         时间拆解里的"Engram 门控"
examples/engram_v41.py    V4.1-Flash 的代价分析、模拟芯片对照、重新拟合
tests/test_engram.py      Engram 的正确性与模型库测试
docs/engram_spec.md       本文
```

---

## 附录 A:校准中间量的名字(`engram_float` 与 `QuantEngram` 共用)

| 名字 | 含义 |
|---|---|
| `e` | 查表得到的 e(scale 直接取 max\|大表\|/448) |
| `v` | e·W_V |
| `k{m}` | e·W_K[m] |
| `kn{m}`、`hn{m}` | k、h 的 RMSNorm 输出 |
| `h{m}` | 输入残差流 |
| `u{m}` | 门控输出 g·v |
| `un{m}` | u 的 RMSNorm 输出(卷积输入，也是卷积历史) |
| `c{m}` | 卷积 + SiLU 输出 |
| `o{m}` | u + c |
| `ho{m}` | 输出残差流 h + o |

## 附录 B:新手常见问题

**问:为什么哈希不放在芯片上算?**
答：哈希要 64 位整数乘法、异或、取模，芯片的 VXM 没有这些;而且算完要马上去 host 内存里取行，在 host 上算最顺。

**问:表这么大,host 带宽够吗?**
答：每层每 token 只取 24 行 × 256 字节 = 6 KB,两层 12 KB。按 1656 tok/s 算约 20 MB/s,PCIe 的千分之一。
真正要紧的是延迟：要在第 0 层算完之前送到。

**问:为什么第 14 层的窗口大那么多?**
答：窗口是从新 token 确定到该层开始的时间。第 14 层前面有 14 层，第 1 层前面只有 1 层。

**问:投机解码时 Engram 要注意什么?**
答：两种历史都只能记被接受的 token:token 历史(下一步哈希要用)和卷积历史(下一步卷积要用)。`step(..., keep=n)` 就是干这个的。

**问:为什么门里有个开方?**
答：这是参考实现的定义:σ(sign(s)·√|s|)。开方把点积压到更平缓的范围，门不容易饱和到 0 或 1。
芯片上它和 σ 一起在 VXM 里用 float32 算，每个 token 只算一次，代价可以忽略。
