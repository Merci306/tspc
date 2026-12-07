---
name: int8-beats-fp4-e2e
description: CuTe-LLM 里 int8(E 路线)端到端反超 NVFP4/MXF4 —— 赢在封装薄而非 kernel 快
type: project
---

在 CuTe-LLM 三设备项目里新增 E 路线(int8 W8A8),**端到端打赢了两条 FP4 路线**,
但原因不是算得快。交付物 `<本机资料目录>/CuTe-LLM-三设备/`
(README §3.7 / §3.8),相关 [nvfp4-quant-pitfalls](nvfp4-quant-pitfalls.md)、[gpu-test-servers](gpu-test-servers.md)。

**核心结论:裸 kernel 峰值与端到端收益之间隔着整个封装层。**

| | 裸 kernel | 端到端 decode | 差距来源 |
|---|---|---|---|
| C nvfp4 | 1169 TFLOPS | 0.49× | 打包+SF swizzle+每形状重编译+不能 graph |
| **E int8** | 579 TOPS(**慢 2×**) | **1.33×** | 几乎无封装 |

int8 免掉了 nibble 打包、6 维 SF swizzle、按 M 的 JIT 重编译,且**能 CUDA Graph 化**。
SNR 还高一倍(40.7-41.2 dB vs FP4 的 20 dB)。5090 decode 1.33×、Thor 2.24×、
显存 1.85×。

**四条可复用的技术点:**

1. **`torch._int_mm` 的 B 必须传转置视图,不能 `.contiguous()`** ——
   实测 66.8 vs 213.9 µs(**3.2×**)。IMMA 要 `stride=(1,K)` 列主序,
   contiguous 反而强制走慢路径。这解释了 Orin 那个「int8 慢于 fp16」的老悬案。
   另:`_int_mm` 要求 M **严格大于** 16(M=16 就报错)。

2. **decode(M=1)不要凑 `_int_mm`,写专用 W8A16 GEMV** ——
   pad 到 17 + 量化 + 反量化三笔手续费(11+15.6+13.5 µs)都与 M=1 无关,
   合计比 bf16 还慢。自写 GEMV + **激活不量化**后反超 1.87-4.27×,
   且精度更好(只有权重量化误差)。**这条思路也能救 C 路线的 tile_m=128 pad 浪费。**

3. **CUDA Graph 只能救 launch-bound,且 CuTeDSL 用不了** ——
   nsys 判据:E 的 `cudaLaunchKernel` 单次成本与 torch 几乎相同、调用次数更少,
   说明开销在**它之前的 Python**(triton launcher/dispatch)。graph 后 E 得 1.92×、
   B 只有 1.16×。但 **CuTeDSL kernel 发在 legacy default stream(0x0)上,
   PyTorch 必须在非默认 side stream 捕获 → kernel 根本没进图**,
   D 路线表现为「快 2.80× 但输出全零、token 一致 1/32」。
   捕获前 `zero_()` 输出 buffer、replay 后查 `abs().sum()==0` 即可判定。

4. **Graph 捕获期间不能有任何同步** —— `RotaryEmbedding.get()` 里的
   `positions.max().item()` 是 D2H 同步,导致 `cudaErrorStreamCaptureInvalidated`,
   **而且报错发生在后续调用上**,看着像别处坏了。

**方法学(比结论更值得记):**

- **「快了但结果错」比「慢」更危险。** 本轮踩了两次同形状的坑:自写 GEMV 漏了
  M 维(M=1 全对、M>1 全错,输出 `'7!!!!!'` 但速度好看)、D 路线 graph 2.80×
  却是不算 GEMM 换来的。**性能数字必须和正确性判据一起看。**
  GEMV kernel 只测 M=1 等于没测 M 维,**必须测 M=2**。
- **两个假设被数据推翻**:猜 graph 乱码是「中间张量地址被录死」(实测三次调用
  地址完全稳定,caching allocator 复用)、旧记录说「每个 M 形状重编译 ~11 s」
  (实测 0.7-1.0 s/组合 × 15 个组合 = 22.3 s)。**停止猜测、直接量**。
- **同一优化在不同设备结论相反**:graph 在 5090 是 1.92×、Thor 只有 1.01×
  (Thor 20 SM + 232 GB/s,是真算不过来而非等主机);int8 在 5090 是大 M 才赢、
  Thor 是 M=1 赢最多(带宽差 7.7×)。**瓶颈判定必须逐设备做。**
- 共用机器上收尾时遇到 OOM,查出是**别人的 ollama 占 31.5/32 GB**。
  比对 `ps -o lstart=` 与结果文件时间戳确认测量在占用之前,数据才可信。
