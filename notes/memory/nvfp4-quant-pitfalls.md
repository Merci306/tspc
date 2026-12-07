---
name: nvfp4-quant-pitfalls
description: NVFP4/E2M1 量化路径的两个 1-ULP 陷阱(triton 除法、RNE 平局方向)与验证方法学
type: project
---

在 5090 上给 CuTe-LLM 框架写 NVFP4 激活量化时踩的两个**方向相反的 1 ULP** 陷阱,
排查花了大半天,值得复用。交付物 `<本机资料目录>/CuTe-LLM-三设备/`
(见 README §3.5),相关 [eagle-cuda-profiling](eagle-cuda-profiling.md)、[gpu-test-servers](gpu-test-servers.md)。

**1. Triton 的 `/` 比 torch fp32 除法大 1 ULP**(29% 元素位模式不同)。
`tl.math.div_rn` 才逐位相同;**`tl.fdiv(..., ieee_rounding=True)` 完全无效**
(与 `/` 位模式逐一相同,别指望它)。triton 3.7.1 实测。

**2. E2M1 的平局方向是 round-to-nearest-EVEN,不是截断。**
硬件 `cvt`(= `cute.testing.convert`)在精确中点取**偶 code**:
`0.25→0  0.75→2  1.25→2  1.75→4  2.50→4  3.50→6  5.00→6`(7/7 符合 RNE,0/7 符合截断)。
而 `torch.bucketize(right=False)` 把落在 edge 上的值归下界。修法:把**奇数号**
edge 下调 1 个 fp32 ULP(`torch.nextafter(mid, -inf)`);偶数号中点是 2 的幂的倍数,
平局取偶时本就归下界,不用调。**bf16 激活有 1.222% 元素正好落在中点上**,不是理论问题。

**方法学(比 bug 本身更值得记):**
- **fp32 随机输入验不出这类 bug** —— fp32 商几乎不命中中点会侥幸全过。必须
  bf16 输入 + 专门构造的中点值(先钉住 amax 使 scale=1.0,再把中点值直接放进块内)。
- **黄金标准本身会变** —— 中途参考实现被另一会话的 agent 改了,导致"torch 侧输出
  在两次运行间变了"这种看似不可能的现象。比对前先核 md5。
- 我有两个假设被数据推翻(`ieee_rounding` 能修、编译器折叠了 fp8 往返)。
  **停止猜测、dump 中间值逐位比对**才是收敛的转折点。
- 量化路径的正确性标准必须是**逐字节相同**,不能是"误差很小" —— 错 1 个 nibble
  就是错 1 个权重。
