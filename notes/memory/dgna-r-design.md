---
name: dgna-r-design
description: "重新设计的 GPU NUMA 探测方法 DGNA-R(噪声基线 + first-touch 翻转判据),含 5090 实测验证"
type: project
---

2026-07-28 在读完 DGNA 论文(arXiv:2607.19922)、踩完自己的坑、对照 microbench-blackwell 之后,重新设计的 GPU NUMA 探测方法。代码在本机 scratchpad `dgna/{dgna.cu,analyze.py}`,服务器 `/tmp/dgnar/`。

**相比原论文的两个核心改进:**
1. **噪声基线**:同一个 SM 重复测,得到 self-distance = 不可约噪声。任何跨 SM 差异必须显著超过它才算结构。论文没有这个,导致在噪声大的卡上(如 Orin)GMM 会把噪声拟合成「第二个 NUMA 峰」——我之前就被骗过,靠反复重跑才排除。**5090 实测噪声基线 = 31.2 cycles。**
2. **first-touch 翻转判据(决定性)**:让 SM_p 独走全链完成 first-touch 放置 → 各 SM 测延迟 → 换 SM_p 重来。**真 NUMA 必须翻转**(快慢组互换),不翻转就不是节点亲和性。比看分布形状可靠得多。用 Jaccard 重叠度量化:接近 0 = 翻转 = NUMA;接近 1 = 不翻转 = 无 NUMA。

**其他设计要点:**
- 比较**中心化的 per-address 延迟剖面**而非绝对延迟(消除 DVFS/各 SM 时钟漂移),并算 Pearson r:同节点正相关、跨节点**反相关**。反相关对数为 0 = 单分区。
- **靠链长隔离层级,不靠指令修饰符**:链 = L2/2 必然 L1 miss+L2 hit;链 = 4×L2 必然到 DRAM。保持论文「只用普通访存指令」的纯粹性(不用 `__ldcg`,也不用 microbench 的 `.cg`)。
- **随机 shuffle 的 128B cache-line 链**(学 microbench),破预取和 DRAM 行缓冲局部性。
- **timer 正确写法**:`clock64()` → `ld.global.u64` → **`asm volatile("mov.u64 %0,%1")` 消费结果** → `clock64()`。必须有 volatile asm 真正消费 load 结果,否则计时器提前退休读出恒定假值(我第一版栽在这,第二版用 cvt 丢了结果同样失效)。
- **GPC 自动发现**:thread block cluster 只能在单个 GPC 内跨 SM,用并查集聚合 → 精确 GPC 划分。
- 首遍必弃(TLB/页表冷启动,Orin 上 940 vs 233)。

**5090 实测结论(三条独立证据一致,判定无 NUMA):**
- 距离/噪声比 = **1.15x**(跨 SM 差异≈噪声)
- 所有 SM 对 Pearson **r = +0.60~+0.80,零反相关**
- first-touch 翻转测试 **Jaccard = 1.00**(完全不翻转)
- 附带发现:**5090 有 11 个 GPC**(3×14 + 8×16 = 170 SM),SM ID 步长 22。恒定的「8 快 vs 3 慢」分组不随 placer 变化,对应那 3 个只有 14 SM 的残缺 GPC(floorsweeping 屏蔽坏块),是 SM 固有属性而非节点亲和。

**第三个必备改进:漂移检测(2026-07-28 被真实假阳性逼出来的)**
topo 模式为保护 first-touch 而禁用 warm,导致页表预热成本泄漏进测量。Orin 上延迟从 1322 单调衰减到 390,**翻转测试据此报出 "NUMA CONFIRMED" 假阳性**。识破线索:相关系数 r=+1.00(所有 SM 剖面完全相同,与"两个节点"自相矛盾)+ 原始数据里延迟只跟行序走、不跟 placer 走。
修复两处:(a) dgna.cu 在所有 placement 之前**用一次性全页遍历预热页表**(之后 flush_l2 让 line 回 DRAM,不破坏 first-touch);(b) analyze.py 加 `drift_check()`——首/末四分位延迟落差 >30% 或 行序-延迟秩相关 |rho|>0.6 就判 INVALID 拒绝解读。修复后 Orin 的 split gap 从 233 降到 **1.6**(噪声比 0.06x),正确判为无 NUMA。

**三台统一口径实测结果:**
| GPU | 噪声基线 | 跨SM距离比 | 相关性 r | 翻转 Jaccard | 判定 |
|---|---|---|---|---|---|
| RTX 5090 (sm_120, 96MB L2, 170SM, **11 GPC**) | 31.2 | 1.15x | +0.60~+0.80 | 1.00 | 无 NUMA |
| Jetson Thor (sm_110, 32MB L2, 20SM, **3 GPC**=6/6/8) | 73.4 | 0.83x | +0.17~+0.43 | 0.40~0.80 | 无 NUMA |
| Jetson Orin (sm_87, 4MB L2, 16SM, 无cluster API) | 25.6 | 0.84x | +1.00 | 0.33~0.60 | 无 NUMA |
Thor 的 GPC 划分(6/6/8)与 microbench-blackwell 那份独立实现完全一致,交叉验证通过。三台全部「跨SM距离 < 噪声基线」且「零反相关对」。

用法:`./dgna --mode {gpc|noise|profile|topo}`,再 `python3 analyze.py --noise n.csv --profile p.csv --topo t.csv`。analyze.py 纯 stdlib(Jetson 无 numpy/sklearn)。**Orin(sm_87)无 thread block cluster**,GPC 发现自动降级(需 prop.major>=9 判断 + __CUDA_ARCH__ 条件编译,否则编译报错)。相关:[jetson-numa-dgna](jetson-numa-dgna.md)、[gpu-test-servers](gpu-test-servers.md)。
