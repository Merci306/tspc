# tspc —— 流片前的数据流芯片:模拟器 + MLIR 编译器

一颗 **Groq 式张量流处理器(TSP)** 的软件模型,加上一个**基于 MLIR(xDSL 实现)的编译器**。
还没有流片时,用它在电脑上把模型编译到“模拟芯片”上运行,得到**逐字节正确的结果**和**精确的周期数**,
再通过修改硬件参数做设计空间探索(DSE)。

```
MLIR 模型 (func + linalg.matmul + tsp.requant)
   │  tsp-lower      切 tile、静态 SRAM 分配、生成未定时 ISA
   ▼
tsp.program(未定时)
   │  tsp-schedule   时空调度:给每条指令定周期、给每个值分 stream
   ▼
tsp.program(每条指令带 cycle / dir / streams)
   │  emit
   ▼
扁平指令表 ──▶ 模拟器(功能 + 周期级) ──▶ 结果 + 周期数 ──▶ 与 numpy 逐字节对拍
                ▲
     Target(硬件描述):编译器和模拟器共用的唯一参数来源
```

## 为什么这种芯片适合“编译器 + 模拟器”的做法

Groq 的 TSP 没有 cache、没有分支预测、没有硬件仲裁:**每个数据在第几拍出现在哪个位置,全部由编译器决定**。所以:

- **编译器就是调度器。** GPU 上由硬件动态处理的冲突,在这里全部变成编译期问题。
- **模拟器只需要核对。** 它独立检查编译器做出的每一个时序承诺(第 c 拍、位置 q、stream s 上必须是值 v),对不上就报 `Hazard`。
- **周期数是确定的。** 模拟出来的周期数等于编译器算出来的周期数,测试里会断言这一点。

## 快速开始

```bash
pip install xdsl numpy pytest          # 已在 xdsl 0.77 / numpy 2.x / Python 3.13 上验证
python -m tspc examples/mlp.mlir --print-isa 40 --trace trace.json
pytest -q
```

修改硬件参数重新编译(做 DSE):

```bash
python -m tspc examples/mlp.mlir --set install_rows_per_cycle=16 --set lat_mxm=40
python examples/dse_sweep.py           # 扫“每拍装几行权重 × batch”
```

`trace.json` 可以用 <https://ui.perfetto.dev> 打开,看每个功能单元每一拍在做什么。

## 目录

| 文件 | 内容 |
|---|---|
| `tspc/target.py` | 硬件描述 `Target`:版图、各单元延迟、端口容量。**编译器和模拟器都只从这里读参数** |
| `tspc/dialect.py` | `tsp` 方言:tensor 层 `tsp.requant`;ISA 层 `tsp.read/write/install/activate/matvec/matvec_out/vxm`;host 接口 `tsp.preload/output` |
| `tspc/lowering.py` | Pass `tsp-lower`:linalg → tsp ISA(切 tile、SRAM 分配、指令生成) |
| `tspc/scheduler.py` | Pass `tsp-schedule`:时空调度(编译器核心) |
| `tspc/sim.py` | 发射 + 事件驱动的功能/周期级模拟器 + Chrome trace 导出 |
| `tspc/driver.py` | 编译流水线、运行、numpy 参考实现 |
| `tests/test_e2e.py` | 端到端对拍;并验证模拟器能抓住时序错误 |

## 硬件模型

一维版图,数据在 stream 上每拍移动一格(东向 +1,西向 −1):

```
位置: 0      1      2 ........ 45    46    47 ........ 90    91     92
     MXM_W  SXM_W  MEM_W43 .. MEM_W0  VXM  MEM_E0 .. MEM_E43  SXM_E  MXM_E
     plane0,1                                                        plane2,3
```

| 参数 | 默认值 | 来源 |
|---|---|---|
| 主频 | 0.9 GHz | 论文 |
| 向量长度 | 320 B | 论文 |
| MEM slice | 东西各 44 个,每个 8192 × 320 B,共 230 MB | 论文 |
| stream | 每方向 32 条 | 论文 |
| MXM | 4 个 plane,每个 320×320 int8 | 论文 |
| VXM | 每拍最多 16 条向量指令 | 论文 |
| 每 plane 每拍装权重行数 | 8(装满一个 tile 要 40 拍) | **假设** |
| SRAM 读 / VXM / MXM 延迟 | 3 / 4 / 24 拍 | **假设** |
| 每 slice 每拍读写口 | 1 读 + 1 写 | **假设** |

标“假设”的项没有公开数据,请按你自己的设计填写。

## 编译器设计

### 方言分两层
- **tensor 层**:直接用 MLIR 上游的 `func` / `linalg` / `tensor` / `arith`,只补一个 `tsp.requant`(int32→int8 重量化,linalg 里没有)。
- **ISA 层**:`tsp.program` 里每个 op 对应一条硬件指令。**SSA 值就是 stream 上流动的向量**:`vector<320xi8>` 占 1 条 stream,`vector<320xi32>` 占 4 条。

### Pass 1:`tsp-lower`
1. **切 tile**:`[B,K]×[K,N]` 切成 `(K/320)×(N/320)` 个 320×320 tile,列 tile 轮流分给 4 个 MXM plane。
2. **静态 SRAM 分配**:每个向量分到具体的 slice + 地址。权重只放在使用它的 plane 那一侧;同一个 tile 的相邻行轮流放在不同 slice 上,这样每拍能并行读出多行(每个 slice 每拍只有 1 个读口)。
3. **生成指令**:装权重(`read`→`install`)、`activate`、逐 batch `matvec`,最后一个 K tile 用 `matvec_out` 输出,再经 `vxm` 重量化后 `write` 回 SRAM。中间层输出在下一层需要的每一侧各写一份。

### Pass 2:`tsp-schedule`(核心)

**stream 的时空模型。** 值在第 t 拍写在位置 p、方向 d,第 t′ 拍就到了 p + d·(t′−t),所以 `k = p − d·t` 沿轨迹不变,一个值就是一条**时空对角线**。它占用的资源是 `(d, stream 号, k, 位置区间)`;同一条对角线上位置区间重叠就是冲突。类比寄存器分配:stream 相当于寄存器,只不过是时空中的对角线,而且没有溢出这条退路。

**刚性组。** stream 上没有缓冲:生产者在 t 发射、延迟为 L,位于 q 的消费者必须恰好在 `t + L + |q − p|` 那一拍取数。因此**一个 SSA 连通分量内的所有指令,相对时间是钉死的**,整组只剩一个自由度:起始周期。能把时间解耦的只有 SRAM(写进去之后什么时候读都行)和 MXM 内部状态(权重装好之后什么时候用都行)。

**算法:带资源预约表的贪心表调度。** 按程序顺序逐组处理:
1. 由延迟和距离算出组内相对时间;多个操作数到达时间不一致时报错(需要经 SRAM 中转,尚未实现)。
2. 由非 SSA 依赖算出起始周期的下界:MXM 双缓冲的顺序(install → activate → matvec),以及 SRAM 的写后读、读后写。
3. 从下界开始逐拍尝试,直到所有发射端口和所有 stream 对角线都空闲,然后提交。

**MXM 双缓冲。** `install` 写影子缓冲,`activate` 交换,`matvec` 用工作缓冲。下一个 tile 的权重可以在当前 tile 计算时装入。

### 模拟器
- **事件驱动**:stream 按对角线存储,读取时取同一对角线上、读取位置上游最近的那次写入;只在有指令的周期做计算。
- **独立核对**:每个消费者拿到的值编号必须与约定一致;端口容量不得超出;同一时空点不得写两次。
- **只看指令表**:模拟器不依赖编译器的 IR,延迟也取自它自己的 `Target`。所以“为 A 编译、拿到 B 上跑”会被抓出来(见测试 `test_binary_is_tied_to_hardware`)。

## 实测结果

环境:xdsl 0.77 / numpy 2.5 / Python 3.13(x86 Linux)。硬件参数为上表默认值。

### 端到端
`python -m tspc examples/mlp.mlir`(两层 MLP,640→960→320,batch 1):

```
[编译] 总周期 349 拍 = 0.388 us | 指令 5795 条 / 刚性组 2898 个 | MXM matvec 9 次, 装权重 2880 行  (编译耗时 0.44s)
[SRAM] 占用 0.92 MB / 230.7 MB
[运行] 模拟 349 拍 = 0.388 us | 5795 条指令 | MXM 计算占用率 0.64%  (模拟耗时 0.22s)
[对拍] 与 numpy 参考 逐字节一致  shape=(1, 320)
```

`pytest -q`:11 个测试全部通过。其中包括:
- 5 组形状 / batch / 层数的逐字节对拍;
- 4 种硬件配置重新编译后的对拍;
- 2 个反向测试:把一条指令挪后 1 拍,以及把为 `lat_mxm=24` 编译的程序拿到 `lat_mxm=25` 的芯片上跑,模拟器都会报 `Hazard`。

### 调度结果长什么样
```mlir
%0 = "tsp.read"() <{slice = "W5", addr = 0}> {dir = -1, streams = [0], cycle = 0} : () -> vector<320xi8>
"tsp.install"(%0) <{plane = 0, row = 0}> {cycle = 43} : (vector<320xi8>) -> ()
%1 = "tsp.read"() <{slice = "W6", addr = 0}> {dir = -1, streams = [0], cycle = 0} : () -> vector<320xi8>
"tsp.install"(%1) <{plane = 0, row = 1}> {cycle = 42} : (vector<320xi8>) -> ()
%2 = "tsp.read"() <{slice = "W7", addr = 0}> {dir = -1, streams = [0], cycle = 0} : () -> vector<320xi8>
"tsp.install"(%2) <{plane = 0, row = 2}> {cycle = 41} : (vector<320xi8>) -> ()
```
(为便于阅读,省略了 `: i64`。)这几条读都在第 0 拍发出,而且共用 stream 0,却互不冲突:它们写在不同位置,所以落在不同的时空对角线上,相邻两个值隔一格,同向前进。W5 离西侧 MXM 40 格,加上 3 拍读延迟,正好第 43 拍到达;W6 近一格,第 42 拍到达。

### 设计空间扫描
`python examples/dse_sweep.py`:一层 `[B,1280]×[1280,1280]` int8(16 个 tile,每个 plane 4 个)。每个点都重新编译、模拟,并逐字节对拍。单元格依次为:总周期 / 每个 batch 向量的平均周期 / MXM 占用率。

| 每拍装权重行数 | B=1 | B=8 | B=32 | B=64 |
|---|---|---|---|---|
| 4(装一个 tile 80 拍) | 418 / 418.0 / 1.0% | 456 / 57.0 / 7.0% | 477 / 14.9 / 26.8% | 510 / 8.0 / 50.2% |
| 8(40 拍) | 270 / 270.0 / 1.5% | 309 / 38.6 / 10.4% | 332 / 10.4 / 38.6% | 436 / 6.8 / 58.7% |
| 16(20 拍) | 213 / 213.0 / 1.9% | 252 / 31.5 / 12.7% | 307 / 9.6 / 41.7% | 436 / 6.8 / 58.7% |
| 32(10 拍) | 201 / 201.0 / 2.0% | 241 / 30.1 / 13.3% | 307 / 9.6 / 41.7% | 436 / 6.8 / 58.7% |

几点解读:
- **batch=1 时 MXM 只用到 1~2%。** 每个向量 1 拍就算完,但装一个 tile 的权重要 320/r 拍。把装权重速率从 4 提到 32 行/拍,周期从 418 降到 201(快 2.1 倍)。再往上提收益递减,因为剩下的大约 160 拍是数据横穿芯片、经过 MXM/VXM 流水线的固定延迟。
- **batch=64 时 r ≥ 8 全部是 436 拍。** 这时瓶颈变成每个 plane 每拍只能做 1 次 matvec,装权重已经被计算完全盖住。r = 4 时装一个 tile 要 80 拍,大于每 tile 64 拍的计算时间,所以还是受限于装权重。
- **分界点约在 batch ≈ 320/r。** 这和设计文档里的分析一致:**“每拍装几行权重”是 batch=1 decode 的关键硬件参数,而不是 SRAM 带宽。**

这些结论依赖表中标“假设”的参数(装权重速率、各单元延迟),换成你自己的设计值后需要重新扫描。

## 已知限制 / 路线图

- [ ] 维度不是 320 的整数倍时自动 padding
- [ ] 多操作数到达时间不一致时,自动经 SRAM 中转
- [ ] SXM(移位 / 转置)、softmax、layernorm 等算子 → 完整 transformer 层
- [ ] 用 torch-mlir 从 PyTorch 直接导入
- [ ] 多芯片:C2C 链路建模成固定延迟的长 stream,支持流水线 + 张量并行切分
- [ ] 模调度(modulo scheduling):大模型只排一层模板再复用,避免指令数爆炸
- [ ] 用周期级结果校准快速性能模型,用于 70B 级别整网的 DSE

## 参考资料
- Abts et al., *Think Fast: A Tensor Streaming Processor (TSP) for Accelerating Deep Learning Workloads*, ISCA 2020
- Abts et al., *A Software-defined Tensor Streaming Multiprocessor for Large-scale Machine Learning*, ISCA 2022 —— <https://groq.com/isca-2022-paper/>
- Groq RealScale 芯片间互联文档
- xDSL:<https://github.com/xdslproject/xdsl>
