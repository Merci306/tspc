# CuTe-LLM 三设备框架 Skill

## 概述

本项目使用 **CUTLASS CuTeDSL** 手写 CUDA kernel，实现 Qwen3-8B 大模型推理框架，横跨三代 NVIDIA 架构（Ampere/Blackwell边缘/Blackwell GeForce）进行性能对比。

**核心原则：赢的不是 kernel 最快的那条，是封装最薄的那条。**

---

## 三台设备信息

| 属性 | Orin | 5090 | Thor |
|---|---|---|---|
| **架构** | sm_87 (Ampere) | sm_120a (Blackwell GeForce) | sm_110a (Blackwell 边缘) |
| **SM 数** | 16 | 170 | 20 |
| **显存** | 统一 LPDDR5 | 32GB GDDR7 ~1792 GB/s | 统一 LPDDR5X 123GB, 实测 232 GB/s |
| **L2** | 4MB | 100MB | 32MB |
| **smem/SM** | 164KB (默认 48KB) | 100KB (optin 99KB) | 228KB (默认 48KB) |
| **驱动/CUDA** | 540.4.0 / 12.6 | 580.65.06 / 13.x | 580.00 / 13.0 |
| **部署方式** | Docker | conda (miniforge) | 宿主机直接跑 |
| **attention 可用** | 5/7 (无 fa4/fa2_cute) | 6/7 (无 fa) | **7/7 全部** |
| **linear backend** | 仅 B | A/B/C/**E** | B/D/**E** |
| **量化 GEMM 最优** | fp16 | **NVFP4 1169 TFLOPS** | **MXF4 338 TFLOPS** |
| **int8 _int_mm** | 6.3 TOPS (慢路径) | **579 TOPS** | **236 TOPS** |
| **Qwen3-8B tok/s** | 9.1 (B) | **99.9** (E+graph) | 24.1 (E) |

### 登录方式
- 账号和密码放在环境变量里，不写进仓库
- 使用 OpenSSH 的 `SSH_ASKPASS` + `SSH_ASKPASS_REQUIRE=force` 无交互喂密码

---

## 架构能力矩阵（ptxas `-cubin` 实测）

```
                          Orin     5090     Thor    B200
                         sm_87   sm_120a  sm_110a  sm_100a
mma bf16 m16n8k16          OK       OK       OK       OK
mma int8 (s8)              OK       OK       OK       OK
mma int4 (s4)              OK       OK        ?       OK
mma fp8 e4m3               NO       OK       OK       OK
mma mxf4 block_scale       NO       OK        -        NO
cp.async (ldgsts)          OK       OK       OK       OK
TMA (cp.async.bulk)        NO       OK       OK       OK
cluster                    NO       OK       OK       OK
tcgen05 (异步TC + TMEM)     NO       NO       OK       OK
tcgen05.mma block_scale    NO       NO       OK       OK
```

---

## 5 种 Linear Backend

| Backend | 名称 | 描述 | 可用设备 |
|---|---|---|---|
| **A** | cute_bf16 | CuTeDSL dense_gemm | 仅 5090 (sm_120) |
| **B** | torch | nn.Linear, cuBLAS 基线 (1.00x) | 三设备通用 |
| **C** | nvfp4 | warp 级 mma.sync.block_scale (v16+E4M3) | 仅 5090 |
| **D** | mxf4 | tcgen05 异步 blockscaled (v32+E8M0) | 仅 Thor (sm_110) |
| **E** | int8 | W8A8 对称量化, `torch._int_mm` | 5090 + Thor |

### 推荐配置

| 设备 | 量化 | 推荐路线 |
|---|---|---|
| Orin | int8/int4 | B (torch) |
| 5090 | NVFP4/int8 | **E+graph** (int8 + CUDA Graph) |
| Thor | MXF4/int8 | **E** (int8) |

### 关键性能数据

- **int8 _int_mm**: 5090 579 TOPS (2.96×), Thor 236 TOPS (2.90×)
- **NVFP4**: 5090 上 1169 TFLOPS, 是 bf16 的 5.95×
- **MXF4**: Thor 上 338 TFLOPS (需 patch)
- **E 路线端到端**: 5090 decode 1.33×, Thor decode 2.24×, 显存 1.85×, SNR 40 dB

---

## 项目结构

```
CuTe-LLM-三设备/
├── README.md                          # 主文档
├── HANDOFF_nvfp4优化.md               # NVFP4 优化交接文档
├── profiling_paths.md                 # 三设备 profiling 路径
├── int8_bench.py                      # int8 四路径对照 (三设备通用)
├── thor_8b_bench.py                   # Qwen3-8B 端到端基准
├── prof_decode.py                     # profiling decode 脚本
├── nsys_gapcalc.py                    # nsys gap 计算
├── thor_blockscaled_fp8.py            # Thor blockscaled fp8/fp4 探测
├── cute_llm/
│   ├── __init__.py
│   ├── backend.py                     # A/B/C/D/E 切换 + attention 转发
│   ├── gemm.py                        # A 路线: CuTeDSL bf16 GEMM
│   ├── nvfp4.py                       # C 路线: NVFP4 量化 linear
│   ├── mxf4_thor.py                   # D 路线: MXF4 Thor linear
│   ├── int8_linear.py                 # E 路线: int8 linear
│   ├── attention.py                   # 7 种 attention + 逐设备探测
│   ├── model.py                       # Qwen3 前向 (与 HF 逐位一致)
│   ├── graph_decode.py                # CUDA Graph decode
│   ├── quant_triton.py                # Triton 量化 kernel
│   ├── quant_triton_int8.py           # Triton int8 量化
│   ├── quant_triton_mxf4.py           # Triton MXF4 量化
│   └── cutlass_sm110_compat.py        # Thor sm_110 兼容性补丁
```

---

## 使用方式

### 切换 Backend

```python
from cute_llm.backend import make_linear, get_attention, set_backend, backend_status

# 查看当前设备可用 backend
status = backend_status()
print(status)  # {'torch': (True, ...), 'nvfp4': (True, ...), ...}

# 切换 backend
set_backend("E")  # 或 "A", "B", "C", "D"
# 或通过环境变量: CUTE_LLM_BACKEND=E

# 创建 linear
lin = make_linear(weight)  # 按当前 backend 自动选择

# 获取 attention
attn = get_attention("fa4")  # 或 "fa2", "sdpa", "sdpa_flash", ...
```

### 检查设备可用性

```python
from cute_llm.gemm import is_available as cute_bf16_available
from cute_llm.nvfp4 import is_available as nvfp4_available
from cute_llm.mxf4_thor import is_available as mxf4_available
from cute_llm.int8_linear import is_available as int8_available

# 或统一检查
from cute_llm.attention import attention_status
status = attention_status()  # 逐设备探测 attention 可用性
```

---

## 核心量化格式

### NVFP4 (C 路线 - 5090 独占)
- **权重**: Float4E2M1FN (4-bit)
- **激活**: Float4E2M1FN
- **Scale**: 每 16 个元素一个 Float8E4M3FN
- **Tile**: (128, 128, 128) - 唯一最优 tile
- **关键**: sf_vec_size=16 要求 sf_dtype=Float8E4M3FN

### MXF4 (D 路线 - Thor)
- **Scale**: 每 32 个元素一个 Float8E8M0FNU
- **Tile**: tcgen05 异步 TC + TMEM
- **关键**: Thor 走 `tcgen05.mma...block_scale` (非 warp 级 sync)

### int8 (E 路线 - 5090 + Thor)
- **权重**: 对称 int8
- **激活**: 对称 int8
- **SNR**: ~40 dB (FP4 只有 20 dB)
- **优势**: 免打包/SF swizzle/每形状重编译，可 CUDA Graph 化

---

## 已知陷阱

### 1. `-0.0` 符号判断
```python
# 正确: 用 torch.signbit
sign = torch.signbit(x)

# 错误: x < 0 会把 -0.0 当成 0.0
# E2M1 中 -0.0 编码是 0x8, 用 < 0 会得到 0x0
```

### 2. 非连续张量 copy_
```python
# _SFBuffer 的容器是非连续张量
# 必须用 stride-aware 的 .copy_(), 不能往 view(uint8) 线性灌字节
# 会数据错位导致输出全零, rel_mean=1.0
```

### 3. float4_e2m1fn_x2 view 长度
```python
# view(uint8) 长度会翻倍 (每个 _x2 元素算 2 字节)
# 真实数据只占前 r*c/2 字节
```

### 4. CuTeDSL 初始化后 cuBLAS handle 冲突
```python
# GPU 空着但 cuBLAS 会 CUBLAS_STATUS_ALLOC_FAILED
# 所有测试脚本开头必须先跑一次小 matmul 占住 handle:
_ = torch.randn(64,64,device="cuda",dtype=torch.bfloat16) @ torch.randn(64,64,device="cuda",dtype=torch.bfloat16)
torch.cuda.synchronize()
```

### 5. Thor ncu 静默失败
```bash
# /usr/bin/ncu 在 sm_110 上静默返回 "No kernels"
# 必须用绝对路径:
/opt/nvidia/nsight-compute/2026.1.0/ncu
```

### 6. Triton ptxas on Thor
```bash
# Triton 自带 ptxas 是 CUDA 12.8, 不认识 sm_110a
export TRITON_PTXAS_PATH=/usr/local/cuda-13.2/bin/ptxas
```

### 7. RotaryEmbedding max_pos 参数
```python
# ⚠️ RotaryEmbedding.get() 现在接受 max_pos 参数
# 不要用 positions.max().item() - 那是 D2H 同步, 会让 CUDA Graph 捕获失败
```

### 8. Buffer 创建时机
```python
# 建 buffer 必须包在 torch.inference_mode(False) 里
# generate() 带 @torch.inference_mode(), 在 inference_mode 下建出的张量
# 是 "inference tensor", 之后对它 copy_() 会报错
```

---

## Profiling 工具路径

| 设备 | nsys | ncu |
|---|---|---|
| **5090** | `/usr/local/cuda-13.2/bin/nsys` | `/opt/nvidia/nsight-compute/2026.1.0/ncu` |
| **Thor** | `/usr/local/bin/nsys` | `/opt/nvidia/nsight-compute/2026.1.0/ncu` |
| **Orin** | `/usr/local/bin/nsys` | `/opt/nvidia/nsight-compute/2024.3.1/ncu` |

### nsys 用法
```bash
TMPDIR=/tmp/nsysout \
/usr/local/bin/nsys profile \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -t cuda,nvtx -o /tmp/nsysout/report --force-overwrite true \
  python your_script.py

# 分析
nsys stats --report cuda_gpu_kern_sum report.nsys-rep
nsys stats --report cuda_api_sum report.nsys-rep
nsys stats --report gpu_gaps_sum report.nsys-rep
```

### ncu 用法
```bash
/opt/nvidia/nsight-compute/2026.1.0/ncu --target-processes all \
  -c 20 -o /tmp/out/report --force-overwrite python your_script.py
```

---

## Attention 实现

| 名称 | 描述 | 最快设备 |
|---|---|---|
| **fa2_cute** | CuTeDSL Ampere FA2 (419 us) | 5090 |
| **fa4** | flash_attn_4 (464 us) | Thor |
| **sdpa** | torch SDPA-Flash (477 us) | 通用 |
| **sdpa_flash** | torch SDPA-Flash | 通用 |
| **sdpa_mem** | torch SDPA-Memory | 通用 |
| **sdpa_math** | torch SDPA-Math | 通用 |
| **fa** | CuTeDSL FA3 | Thor |

---

## 性能基准

### Qwen3-8B 最优配置

| 设备 | 配置 | tok/s |
|---|---|---|
| Orin | B (torch) | 9.1 |
| 5090 | E+graph | **99.9** |
| Thor | E | 24.1 |

### NVFP4 开销分解 (M=512 N=12288 K=4096)

```
quantize_nvfp4(act)     126.5 us   <- 最大项
_FP4Buffer.load(aq)      75.8 us
kernel only              64.4 us
_SFBuffer.load(asf)      22.6 us
sf_swizzle_gpu           11.1 us
NVFP4Linear.forward     326.0 us   (实测总计)
```

---

## 优化方向

### NVFP4 (C 路线)
1. `quantize_and_pack` 里 `blocks / scale` 产生大临时张量 → in-place 或 fuse
2. `_FP4Buffer.load` 的 `packed.reshape(-1)` 拷贝 → 可能可省
3. `forward` 里的 `torch.cuda.current_stream().synchronize()` → 是否必需
4. `torch.compile` 或 Triton 重写整个 quantize+pack

### int8 (E 路线)
- 端到端最优: 5090 decode 1.33×, Thor decode 2.24×
- 显存 1.85×, SNR 40 dB
- 可 CUDA Graph 化 (C/D 因 CuTeDSL stream 约束不能)

---

## 方法学要点

1. **microbench 与端到端差 4800× 时**: 先怀疑一次性成本被摊进均值，而非找 kernel bug
2. **定位手段**: 在真实循环里逐次计时并看分布 (中位 vs 最大)
3. **平局判定**: 分歧步的 top1-top2 gap ≈ 0 是良性；若 gap >> 噪声却仍翻转，才是 bug
4. **跨设备交叉验证**: 不同架构给出同样分歧模式 → 排除某台机器 kernel 有 bug

---

## 源文件索引

| 文件 | 功能 |
|---|---|
| [`cute_llm/backend.py`](cute_llm/backend.py) | A/B/C/D/E 切换 + attention 转发 |
| [`cute_llm/nvfp4.py`](cute_llm/nvfp4.py) | C 路线: NVFP4 量化 linear |
| [`cute_llm/mxf4_thor.py`](cute_llm/mxf4_thor.py) | D 路线: MXF4 Thor linear |
| [`cute_llm/int8_linear.py`](cute_llm/int8_linear.py) | E 路线: int8 linear |
| [`cute_llm/gemm.py`](cute_llm/gemm.py) | A 路线: CuTeDSL bf16 GEMM |
| [`cute_llm/attention.py`](cute_llm/attention.py) | 7 种 attention + 逐设备探测 |
| [`cute_llm/model.py`](cute_llm/model.py) | Qwen3 前向 (与 HF 逐位一致) |
| [`cute_llm/graph_decode.py`](cute_llm/graph_decode.py) | CUDA Graph decode |
| [`cute_llm/quant_triton.py`](cute_llm/quant_triton.py) | Triton 量化 kernel |
| [`thor_blockscaled_fp8.py`](thor_blockscaled_fp8.py) | Thor blockscaled fp8/fp4 探测 |

---

## 状态 (2026-08-11)

- **框架可用**, 5090/Thor 上默认应走 E (int8) + CUDA Graph
- Orin 只有 B 可用
- Qwen3-8B 前向与 HF 逐位一致
- 7 种 attention 全部接通
- 三设备端到端全部跑通 (0.6B + 8B)
