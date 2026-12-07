---
name: groq-isca22-scaleout
description: "Groq ISCA'22 多芯片 TSP 论文(DOI 10.1145/3470496.3527405)给出的链路真实参数,以及与 tspc target.py 默认值的差距"
type: reference
---

论文 PDF 在本机 `<本机路径>/3470496.3527405.pdf`(本机无 PDF 工具;在 5090 上用 pdftotext 提取,副本在 `~/paper_read/`)。2026-12-01 分析过。

可直接拿来校准 [tspc-groq-compiler](tspc-groq-compiler.md) 的数字:
- 链路 4 lane,最高 30 Gbps/lane,但脚注 2 说"一般都跑 25 Gbps" → 12.5 GB/s 线速;320 B 向量加 8 B 包头(编码效率 97.5%)→ 有效约 12.2 GB/s。tspc 默认 `c2c_gbps=15.0` 用的是 30 Gbps 上限,c2c_ser 20 拍,按论文应为 24 拍。
- 每跳 722 ns(§5.6,256 片 all-reduce 3 跳 2.166 µs)。tspc 默认 `c2c_latency_ns=500` 是假设值。
- 每片 7 条本地 + 4 条全局链路;8 片 node 全互联;33 node 两两 1 条链路 = 264 片、≤3 跳;rack 72 片,最大 145 rack = 10,440 片、≤5 跳。
- HAC 周期 252 拍;node 内链路往返测得均值约 217 拍,极差 209~228(这是同步精度的下限)。
- 非最短路分流在 8 KB 以下无收益(图 10),≈ 每跳延迟 × 链路带宽。

**How to apply:** 用户问 tspc 多芯片结论是否可靠时,先提醒链路参数偏乐观;可用 `Target().with_(c2c_gbps=12.2, c2c_latency_ns=722)` 做敏感性对比。
