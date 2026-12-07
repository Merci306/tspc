---
name: tspc-groq-compiler
description: 用户的 Groq 式 TSP 模拟器 + MLIR(xDSL)编译器项目 tspc:位置、运行方式、环境坑与首批结论
type: project
---

> 注(2026-12-07 核对):本条是写下时的快照。文中的提交哈希是 2026-12-02 改写历史之前记的旧哈希,不在当前 main 上,新旧对应见 [交接文档 4.32](../交接文档.md);文末 V4.1 Engram 写的"未提交",实际已在 2026-12-02 提交(65d3499)。

2026-11-29 建立。本地 `<本机路径>/tspc`,GitHub `https://github.com/Merci306/tspc`(**公开**,HTTPS + Git Credential Manager 推送可用;本机 SSH key 未加到 GitHub)。提交邮箱用 GitHub 隐私邮箱 `<email>`(已写进仓库本地 git config)。2026-12-02 经用户同意改写全部历史并强制推送：作者邮箱从学校邮箱换成 GitHub 隐私邮箱、删掉笔记自我介绍里的姓名/学校/城市、`/home/<user>/` 改为 `/home/user/`。**仓库公开，提交前查内网 IP、用户名(<user>)、本机路径、个人信息；公司代码不进这个仓库。** 改写前的备份 bundle 在当时会话的 scratchpad。

仓库里除 tspc 本体外还有 `notes/`(AI Infra 面试复习资料，第 9 章代码在 5090 上测过)和 `other/`(其他项目，如 `other/expertplex-apk/`)。

用户目标:流片前用"模拟芯片 + 编译器"跑模型做实验,编译器要求基于 MLIR。

**Why:** 本机没有 Python;用 uv 安装脚本 / 下载 gh 便携版都被 auto mode 分类器拦截(下载后执行)。
**How to apply:** 代码写在本地,用 tar|ssh 同步到 5090(见 [gpu-test-servers](gpu-test-servers.md))的 `~/tspc`,用 `~/tspc/venv/bin/python` 运行(venv 里有 xdsl 0.77 + numpy + pytest)。

xDSL 0.77 的坑:`Block.add_op` 返回 None;`MatmulOp` 要从 `xdsl.dialects.linalg.ops` 导入;`Context` 在 `xdsl.context`;SSA 名以 `_数字` 结尾时,会被当成去重后缀去掉(`%we1_3` 的 name_hint 变成 `we1`)。

2026-11-29 第二轮已完成:多芯片(C2C、PP×TP)、MoE(route + read_ind,时序与路由无关)、add/lut/bias/padding、PyTorch 前端(torch.fx)、解析性能模型(对比周期级模拟,平均误差 5.3%)。26 个测试全部通过。带 torch 的测试用 `~/tspc/venvt`(system-site-packages,能用 miniforge 的 torch 2.9)。
投机解码(specdec.py,只在性能模型层面做;DDTree = 块扩散 drafter + 最优树,DSpark = DeepSeek 的半自回归 drafter + 置信度动态决定验证长度):70B/320 片下验证 N≤8 几乎免费,N>16 后被 TP all-gather 的链路带宽卡住,所以大树方法的价值取决于互联带宽。
注意力已做(2026-11-29,lower_attention.py):KV 自然布局,q 装进 MXM 当权重、K 行流过 → 分数的 lane 对应 query → softmax 三遍都是逐 lane 运算,无需跨 lane 规约;AV 前用 SXM 转置器转置概率(KV 自然布局下这一次转置绕不开)。完整 decoder 块已跑通,共 38 个测试。代价 ≈ 3·L + ⌈L/320⌉·max(40,J) + 450 拍,其中 3·L 不随 TP 减少,70B 修正为 517 tok/s。
RMSNorm 和投机解码真跑已完成(2026-11-29):
- RMSNorm 的跨 lane 求和用 MXM 全 1 矩阵实现,x² 拆成两个字节以保证精确。
- specrun.py 里链式和树式投机解码的输出与贪心解码逐 token 一致,测试共 45 个。
- 实测:树式 3×2 加速 1.56×,目标模型验证 9 个 token 只多 9%。瓶颈在 drafter 的固定延迟,说明块式 drafter(DFlash/DSpark)契合这种芯片。

FP8 数据通路已完成(格式写在张量类型 f8E4M3FN 上;MXM 按 2^-9 整数单位精确累加)。
- 真实模型 JackFram/llama-160m 有巨大激活(残差流从 54 跳到 1905),W8A8 时 top-1 只有 6.8%;FP8 激活 + int8 逐通道权重达到 84%,生成文本前 13 个 token 与 float 一致。
- examples/hf_quant_diag.py 是格式诊断工具。

调度器曾有 bug:同一累加器 slot 的多次 matvec 乱序(RMSNorm 全 1 矩阵不换 tile 时触发),已改为按 (芯片, plane, slot) 强制程序顺序。

真实模型投机解码实测(llama-68m 起草 → llama-160m 验证,FP8,模拟芯片):链式 k=3 加速 2.06×,τ=3.75,输出与贪心一致。160m 单 token 程序有 127 万条指令,编译 166 秒,整个流程墙钟 18 分钟、内存峰值 25 GB。drafter 约占总时间的一半,主要花在 lm_head 上。

zoo.py 读 HF config.json,支持 DeepSeek V3~V4.1(MLA / DSA / CSA·HCA)和 Qwen3~3.8(GDN、MoE);参数量与公开数字误差小于 2%。各模型的 config 存放在 5090 的 ~/tspc/zoo_configs。

torch_tpu(google-pytorch/torch_tpu)可借鉴的点:持久化编译缓存(已做)、一层编译多层复用(已做)、按 320 分桶、调度/内存校验器、OpInfo 对拍、FX 规范化(fold_gqa)。

2026-11-29 第三轮(提交 f02b0bc、447ad03、b5cfbeb,共 76 个测试):
- 编译提速:真正的大头是 xDSL 每构造一个属性都要校验(要缓存属性对象),以及调度器逐拍试探(改成端口占满就跳转)。
- 层模板复用(stack.py):靠 L<层号> 分层,只编译第 0 层和 head,链接器盖章。160m 编译从 166s 降到 17s,内存从 25GB 降到 4GB,周期数不变;投机解码全流程从 18 分钟降到 5 分 20 秒。
- MLA、GDN(float32 状态放在 VXM + SXM 广播)、DSA/CSA 稀疏注意力(route 直接读 VXM slot 做 top-k,read_ind 取行)都已在模拟芯片上真跑。
- 发现:GDN 对 q/k 的精度敏感。o 小时,输出端逐 head 的 RMSNorm 会放大误差;4 层纯 GDN 在 FP8 下 cos 只有 0.96,纯注意力是 0.99。
- 坑:随机初始化必须仿照真模型(dt_bias = softplus⁻¹(dt)),否则衰减对门控输入过度敏感,会得出误导性的结论。
- 改 lowering.py 时要注意:perl 正则里的 `(...)` 是分组不是字面括号,曾因此把元组改坏。

NVFP4 权重已上模拟芯片(提交 de1320c,共 79 个测试):新增 install4 指令,一个向量装两行。
- 单个矩阵乘的加速随尺寸增大逐步接近 2×。
- 160m 单 token 只快 1.23×,因为单 token 时间里只有约一半花在装权重上。
- FP4 让投机解码的 τ 从 3.75 降到 2.67,所以 FP4 + 投机解码反而比 int8 + 投机解码慢。
README 的路线图已重写成"已完成 / 已知限制 / 按优先级的路线图"三部分,第 1 项是注意力提速。

注意力提速已完成(提交 d358d7f、17bcdee、57d8e45,共 84 个测试)。
- 两遍 softmax:每层快 1.28~1.40×。
- 序列并行:上下文 8k、8 片时快 4.9×。70B 估算从 517 提到 654 tok/s。
- 坑:单个 prompt 测出的 τ 波动极大,同一对模型在不同 prompt 上 τ 从 1.9 到 3.7。之前"FP4 拉低接受率"的结论就是因此出错,已改用 examples/specdec_tau.py 按 8 个 prompt 统计。
- 调度器曾有 bug:一组指令在同一拍需要的端口数超过容量时会死循环,现已改为直接报错。

16 位激活已完成(提交 07a7efd、629f8b0;格式为双 E4M3,即 hi + lo/16,IR 里写作 bf16)。
- 最大收益是 16 位 logits:FP8 logits 的前几名常被舍成同一个值,argmax 因此失真。160m 一致率从 73.8% 升到 77.1%,68m 从 81.7% 升到 91.3%,周期几乎不变。
- GDN 误差的真因:门控 RMSNorm 的 eps=1e-6 在 o≈0 附近近似阶跃,不是 q/k 精度问题,之前的判断已更正。
- 评估方法:必须用约 400 个 teacher-forced 位置评估,70 个位置的样本会被噪声带偏。
- 未解之谜:校准余量 ×2 时,在芯片数值语义下 160m 反而变差。

2026-11-30 第四轮(提交 0651141、5648bae、422b77f,共 104 个测试,已推送):层模板复用跨 stage / 混合层型 / 多跳路由 / 不展开指令表;单 token 时间拆解(breakdown.py);注意力其余部分(query 分块、稀疏 B>1、indexer 流式 top-k、V4 HCA 整层 decode 循环 frontend_v4.py)。
- 8B 周期级 406 µs vs 性能模型 339 µs:模型的注意力是准的,但漏掉了 RMSNorm / 残差加 / 逐元素乘,还低估了层间等待(这两项约占一层 29%)。160m 上 FP4 只快 1.23× 的原因:装权重减半后,固定延迟不再被藏住。
- 坑:install_tile 用 zero_row 补满 320 行时,全 0 行都在同一个 slice 上,读口串行(indexer 每 tile 198 拍)。只要输入向量多余的 lane 为 0,就只需装前 di 行(降到 32 拍)。旧的 indexer 代价模型因此高估了约 10 倍,V3.2 在 128k 上下文时的优势从 1.43× 改为 2.44×。
- 坑:一条 VXM 指令最多 16 个 ALU,conv 每个抽头占 2 个,所以 K>8 必须分组经 slot 接力。r=128 的 HCA 压缩器原本因此编不过。
- 坑:测试里的独立参考如果用未截断的 scale,而 MLIR 打印的是 .6e,会差 1 ULP,calibrate 要先按打印精度舍入。
- 70B 用 320 片时,最后一个 stage 的 2 层 + lm_head 超出 SRAM,改用 head_alone=True,共 328 片。

2026-11-30 第五轮(提交 0f3f821、387661c、ef04248、03311ee,共 112 个测试):
- GDN 投机解码:状态结果声明成 [N·dk, H·dv] 就返回每个 token 之后的状态;drafter 要存快照回滚(只缩短长度不够)。GDN 验证 8 个 token 要 2.45×,注意力只要 1.11×。
- LayerNorm:int8 时方差精确。坑:一个读出的值不能同时喂东边的 VXM 和西边的 MXM,要读两次;刚性组按首条指令的顺序排,同一个 slot 上的先后关系必须靠发射顺序保证。
- MoE 专家张量并行(按 F 切,float32 部分和按芯片顺序合并):大专家快 1.6×,小专家反而亏两跳链路。不做专家分散式 EP 的原因:batch=1 时延迟不降。
- 70B 用 640 片的周期级结果:1748 µs/token,冗余计算之后降到 1661;8B 从 406 降到 366。两者都只比性能模型高约 8%。
- 最有用的诊断是 idle_gaps:空闲由哪条指令结束。中型 TP=8 模型的等待大头是链路到达。norm 和序列并行合并改为"各芯片各算一遍"(冗余计算换一跳链路),一层快了 20%。

- 相邻层细粒度交错:实测上限只有 1%(整体编译 vs 层模板)。影子缓冲只有一层,跨层只能预装每个 plane 一个 tile;装权重免费时一层仍要 78% 的时间。关键路径(critical_path 按刚性组回溯)显示:单 token 的时间 = 装权重 + 横穿芯片 + K 方向累加串行。结论:不做跨层交错,单 token 延迟的杠杆在硬件和 batch。

- 硬件扫描(提交 e776aff):装权重 8→16 行/拍,单芯片 1.21×,TP=8 1.08×;影子缓冲 8 个,1.18× / 1.11×(主要是层内预装);全部拉满也只有 1.37× / 1.16×。
- Megatron 行切分(k_shards/k_fmt):float32 部分和(4 个字节平面)的流量恰好抵掉省下的两跳;只切 down、用 16 位或 FP8 部分和才有净收益,8B 快 4~5%,70B 只快 0.5%(d 大,部分和多)。o_proj 切了反而亏。坑:低精度部分和要留 2^ceil(log2 S) 余量;FP8 llama-160m 多一次 16 位舍入就有 17% 的 argmax 变化,精度只能和 float 比,不能和量化版比。

- 按 head 切(提交 98bff5d):QKV 谁要谁算 + o_proj 按 head 组行切分(k_block),每层链路从 5 跳降到 2 跳;但每颗芯片要扫全部位置,上下文约 500 以下才比序列并行快。
- 融合:残差加融进前面的矩阵乘输出(数值不变),RMSNorm 权重折进后面的 W、r 在 requant_r 时乘上;单芯片快 7.9%,TP=8 快 5.1%。最佳组合下 8B 331 µs(比性能模型的 339 还快),70B 1618 µs。坑:"requant_relu".startswith("requant_r") 为真,按前缀判断函数名会出错。

- 第六轮(cd580f3 ~ 37b44ff,共 212 个测试,torch 环境):
  - GDN 验证提速:调度器区分 slot 的读和写(只读的指令之间不必排队),纯 GDN 验证 8 个 token 从 2.45× 降到 1.92×。剩下的瓶颈是逐行经 SXM 广播,stream 不够用。
  - GDN 树式投机解码:gdn / conv1d 带 parents。坑:逐个分支起草时快照要连 KV cache 一起存;spec_tree 原来把实数 logits 转成 int16 排序,是 bug。
  - torch_tpu:按 N 分桶 + 多进程并行编译;driver.verify 是只查时序的模拟,8B 展开 5270 万条指令 130 s 校验通过;OpInfo 63 个样例,抓到 FP8 矩阵乘的 bias 单位 bug。
  - FX 规范化(frontend_fx):HF 的 symbolic_trace 在 transformers 4.57 + torch 2.9 下不能用,改用 torch.export。ATen 图里有 _assert_tensor_metadata 节点要跳过,cat 的输入在列表参数里,要用 all_input_nodes。

- 按 head 切 × 序列并行(03f566e、160acc1):实现了也逐字节对拍过,但从来没赢过。原因是它既付组内合并那一跳,每颗芯片扫的位置又比纯序列并行多。验证 16 个 token 时也是纯序列并行最好,与性能模型的预测相反(扫全部位置每个位置 2 拍,代价更大)。规则:约 500 以下的单 token decode 用纯按 head 切,其余用纯序列并行。

- DFlash(提交 21436d3,examples/dflash_float.py):公开权重是 z-lab 的 Qwen3-{4B,8B}-DFlash-b16 等,5090 的 HF 缓存里已有 Qwen3-8B 和 8B 版 drafter。官方代码要 trust_remote_code,自动审核拦下了(执行下载的代码),所以自己按 modeling_dflash.py 实现,只读权重。Qwen3-8B 上 8 个 prompt 平均 τ = 3.48。

- DFlash 上芯片(51c6446 Qwen3 q/k norm,076aa59 DFlash + 给新手的设计规格 docs/dflash_spec.md):目标程序额外输出特征层(同一个残差加按共享 FP8 scale 再写一份);drafter 拆成 ctx 程序(特征 -> 每层 K/V 进 cache)和块程序(5 层 QuantLlama,双向 mask,共用目标 lm_head 码字);host 循环 specrun.spec_dflash。小模型 sim 逐字节 + 完整循环 = 贪心。
  - 坑:Qwen3-8B 首 token 是 attention sink,第 7 层起残差约 22000,其余 token 最大约 60~730;按张量 FP8 scale 会把其余 token 中位数(约 0.36)压进次正规或 0。对策:首 token 单独一段程序、单独 scale(variant + share k/v),其余 token 用不含首 token 的校准。
  - 坑:融合残差加时读口冲突的搬运指令原来追加在组后面,调度器先排组,组内的读排到搬运写之前(读未初始化)。层模板编译时走不到,整体编译才暴露;已改为插到组头之前(_group_head)。
  - 参考实现:累加上界 < 2^53 时用 float64 BLAS 精确算,8B 权重展开缓存约 61 GB(上限 96 GB)。
  - 结果:芯片数值(16 位残差)τ = 3.56,GPU bf16 浮点 3.48,量化不掉 τ;但按周期只快 1.23×:目标模型 N=16 验证 1053 us = 2.27× 单 token(463 us),drafter 块程序 156 us,ctx 8~10 us,一轮 = 2.63 个单 token。8B 每 stage 1 层时多行验证比 70B 估算(1.34×)贵得多。下一步:验证长度按轮可变(N=4/8 档)。
  - 不拆首 token 时芯片 Qwen3-8B 第一个 token 就错(prompt 其余行 K/V 也坏);拆开后 16 位残差 24 token 与 GPU 全同。
  - 坑:16 位激活 hi/lo 两条 VXM 同组同拍出结果,都发往别的芯片会撞 tx 口(d≥640 且 TP≥2 才出现);lo 先落 SRAM 另起一组发。
  - 参考实现上 GPU(tspc/gpu_ref.py):x 拆 3 个 7 位数字 × int8 权重用 torch._int_mm,逐位精确;8B 评测 8 prompt 约 1 小时(CPU 其余算子是瓶颈)。

- V4.1 Engram(2026-12-01,frontend_engram.py、tsp.engram_gate、conv1d dilation,未提交):用户说的"N-gram"指 V4.1-Flash 的 Engram,不是 prompt-lookup 投机解码。
  - V4.1 只公开 config;按 github deepseek-ai/Engram 的 engram_demo_v1.py 实现。逐位核对通过:表行数 = 每层 24 个从 16,000,000 往上互不相同的素数(和 384006168 / 384016682);V4.1-Flash 的 tokenizer.json 按参考实现归一化(带 "^ $" 哨兵那版)压缩正好 99092(不带哨兵 99250)。
  - 结果:真实尺寸块 TP=8 模拟 8.1 µs,性能模型 +7%;V4.1-Flash +14.9 µs/token(1698→1656 tok/s);第 1 层预取窗口 12.7 µs,host 只需 20 MB/s;大表进 SRAM 要多 947 片。核心周期拟合 ENGRAM_FIT(18 点,平均误差 2.8%)。
  - 把 4 路分到不同芯片:N=5 快 4%,N=1 慢 12%,已撤回。d=1280、M=4 时只投影的程序模拟 1755 拍、模型 927:推断是 5 个窄矩阵各从 chip 0 起排、plane 只轮转,部分芯片闲置(没细查,没改)。
  - 坑:全套测试要用 venvt(venv 没有 torch,会 skip 4 个、少收集 GPU 测试);262 个全过。

**尚未做**:V3.2 的 top-2048 超出索引寄存器(64 个),只在性能模型里估算。

首批结论(装权重速率、各单元延迟均为假设参数):batch=1 时 MXM 占用只有 1-2%,受限于装权重的速率加上数据横穿芯片约 160 拍的固定延迟;分界点在 batch≈320/r。70B 估算:batch=1 的延迟取决于每层能并行用到多少个 plane(TP 宽度),而不是总芯片数;装权重速率超过 16 行/拍后被 stream 条数封顶。
