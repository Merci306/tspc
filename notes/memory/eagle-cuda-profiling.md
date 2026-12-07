---
name: eagle-cuda-profiling
description: EAGLE 草稿头 CUDA 实现 + 5090/Thor profiling 项目的产物与核心结论
type: project
---

在用户 GPU 服务器上做的 EAGLE 投机解码草稿头 CUDA 实现 + profiling 研究(2026-07 起)。交付物在 `<本机资料目录>/`:`eagle_gemm.cu`(WMMA GEMM+cuBLAS 基线+可调 tile)、`eagle_diag.cu`(naive/smem-scalar/smem-vec 四版对比)、`eagle_torch.py`(PyTorch 基线)、`EAGLE_cuda_profiling报告.md`、`EAGLE_kernel诊断7问.md`、`EAGLE_5090_vs_Thor跨设备对比.md`、各 `eagle_*.csv`。服务器环境见 [gpu-test-servers](gpu-test-servers.md)。

EAGLE-7B 草稿头 = fc(2H→H, signature layer)+ 单层 decoder + lm_head;H=4096 I=11008 V=32000 MHA;每草稿步 S=8~10 token(树≤60)。核心结论:小 S 解码是**访存瓶颈**(除 lm_head 外多为 L2-bound),Tensor Core M=16 tile 量化让 S=1~15 同价;shared-memory tiling 在小 S **有害**(0.5–0.7×)、大 S 才有益;向量化 load 稳定 +1.2–1.4×;PyTorch(cublasLt)比手调 cublasGemmEx 快 1.4–2.4×;权重量化是最大杠杆(足迹 95% 是权重)。cuBLAS 13.3 比 12.8 在 S=64 甜点提速最多(gate_proj 2.2×),S=8 几乎无变化。Thor 相对 5090"算力弱 1.6× 但带宽弱 7.7×",EAGLE 小 S 在 Thor 受罚最重(慢 5–8.6×)。

**int8 权重量化验证(eagle_int8.cu):推论成立。** lm_head 权重-读带宽物理下界 fp16→int8 = 精确 2.0×(5090 1.98× / Thor 2.01×);我的 W8A16 kernel 在 Thor 上兑现 1.8–2.0×,5090 上只 1.1–1.7×(富余带宽下我的 kernel S≥8 撞计算限制)。**越缺带宽的设备量化收益越接近理论 2×,Thor 是最该量化的设备**。per-channel int8 relerr ~4e-3 足够。cuBLAS fp16 lm_head 已打满带宽(被权重字节卡死),理想 int8 kernel 能到约一半延迟。
