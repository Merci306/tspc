# ExpertPlex APK 移植（RTX 5090 / Jetson Thor）

把论文 ExpertPlex（[arXiv 2607.18002](https://arxiv.org/abs/2607.18002)）的 Adaptive Persistent Kernel（APK）搬到消费级 Blackwell 上的实现与实验代码。APK 是一个常驻的持久 kernel，在 tile 边界检查抢占标志、改挑 decode 的 tile，让 decode 不必等整个 prefill kernel 跑完。

- 实测结论和被否证的假设见 [`FINDINGS.md`](FINDINGS.md)（2026-08 写于 5090，第八节是 Thor 的跨架构实测）。
- 把抢占接进 CUTLASS 持久 kernel 的设计和约束见 [`INTEGRATION.md`](INTEGRATION.md)。
- 这里只收源代码和文档。编译出的可执行文件、`.o` / `.so`、运行日志都没有上传；Marlin 的生成文件（`sm*_kernel_*.cu`、`kernel_selector.h`）由 `generate_kernels.py` 重新生成。
- 服务器 IP、用户名和本机路径已全部删去（脚本里的路径改成了 `~/...`），其余内容未改。

## 目录

| 目录 | 内容 | 时间 | 原位置 |
|---|---|---|---|
| `microbench/` | 可行性探针和 APK 原型（p1–p10 等） | 2026-08 | 5090 与 Thor 的 `~/claude_fa_test/apk/` |
| `demo/` | 拆成模块、带 Makefile 的演示版 | 2026-08 至 10 | `~/apk_demo/`（两台机器相同，`apk_demo.cu`、`apk_probe.cu` 只在 5090 上） |
| `vllm-marlin/` | 把 tile 级抢占接进 vLLM 的 Marlin MoE kernel，在 Thor 上编译、测试 | 2026-11 | Thor 的 `~/apk_thor_build/`、`~/apk_thor/` 和 `~/thor_*apk*.py`，5090 的 `~/apk_vllm/` |

### microbench/

| 文件 | 作用 |
|---|---|
| `p1_caps.cu` | 协议所需硬件能力的功能性验证：cluster、DSMEM（`mapa`）、TMA multicast、全驻留、长时间 kernel、CUDA Graph。纯 PTX，同一份源码可编到 sm_120 / sm_110 / sm_87 / sm_86 |
| `p2_apk.cu` | APK 原型：两级 fan-out 抢占，对照优先级流和满载基线。用的是 Thor 上的版本：比 5090 版多了"不能给 leader 加独立 deadline"的说明，以及 `argv[3]` 只跑一种 tile 大小（Thor 上同一进程第二次启动持久 kernel 必失败，要一个配置一个进程） |
| `p3_apk_opt.cu` | p2 加 epoch 和 fan-out 两项优化的消融版（结论：抢占延迟没变，归因错了） |
| `p4_coherence.cu` | 直接测信号原语：跨 SM release→acquire、relaxed、DSMEM、多 CTA atomicAdd |
| `p5_apk_shard.cu` | 把 tile 认领计数器分片的尝试（被否证，FINDINGS 第六节记录了其中的 bug） |
| `p6_tmem.cu` | tcgen05 的 TMEM 分配探针（Thor）。用的是 Thor 上修正后的版本：`tcgen05.alloc` 只由一个 warp 执行。结果仍不可信，见 FINDINGS 第七节 |
| `p7_peak.cu` | Tensor Core 峰值：寄存器内连续 `mma.sync`，不碰显存 |
| `p8_fp4peak.cu` | block-scaled FP4 峰值（sm_120 的 `mma.sync ... block_scale` 路径） |
| `p9_realtile.cu` | 在真实 NVFP4 tile 时长（26–79 µs）下重测抢占协议 |
| `p10_greenctx.cu` | Green Context 的隔离效果和一次重划分的代价 |
| `iso_a.cu` | 编译期 `__cluster_dims__` 的最小隔离测试 |
| `smid_map.cu` | 持久 grid 中 blockIdx → SM 的实际映射 |
| `tile_time.py` | 测真实 NVFP4 GEMM 的单 tile 时长；依赖 CuTe-LLM 框架（未包含） |

编译（5090）：`nvcc -arch=sm_120a -std=c++17 -O3 -lcuda -o p2_apk p2_apk.cu`；p8 的 FP4 路径加 `-DFP4_SYNC`。
编译（Thor）：必须写 `-gencode=arch=compute_110a,code=sm_110a`。`-arch=sm_110a` 会被 nvcc 丢掉 `a` 后缀，ptxas 报 tcgen05 "not supported"，看起来像硬件不支持（p6 文件头里的示例命令是这种错误写法）。
运行：`./p2_apk <SM 占用比例> <kernel 寿命秒>`，例如 `./p2_apk 0.25 60`。持久 kernel 占满全部 SM 会拖垮 SSH 和显示，默认只用一部分 SM，kernel 内有 `%globaltimer` 的绝对 deadline，防止跑飞占死 GPU。

### demo/

| 文件 | 作用 |
|---|---|
| `common.cuh` | 公共定义：tile 描述、操作队列、抢占信号结构、tile 尺寸 |
| `persistent_kernel.cu` | 两个优先级队列的持久 GEMM，tile 边界检查抢占信号 |
| `preempt_signal.cu` | 三级信号传播（host → CTA 0 → 各 cluster → cluster 内）的延迟测量 |
| `sm_allocator.cu` | 论文式 (4) 的动态 SM 分配 |
| `moe_simulator.cu` | MoE 路由模拟与 grouped GEMM 的 tile 调度 |
| `benchmark.cu` | APK、静态划分、chunked prefill 三种方案的 decode 延迟和 prefill 吞吐对比 |
| `precision_test.cu` | 验证 tile 级调度不改变数值结果 |
| `apk_demo.cu` | 单文件最小演示：流优先级与持久 kernel 的抢占延迟对比 |
| `apk_probe.cu` | 在 device 上打时间戳测抢占延迟，去掉 host 侧观测开销 |

编译：`make SM=120`（5090）或 `make SM=110`（Thor）。Makefile 只有 `preempt_signal`、`sm_allocator`、`moe_simulator`、`benchmark` 四个目标；`precision_test.cu`、`apk_demo.cu`、`apk_probe.cu` 用同样的参数单独编译。

### vllm-marlin/

| 路径 | 内容 |
|---|---|
| `marlin_moe_wna16/` | vLLM `csrc/moe/marlin_moe_wna16` 加上 APK 改动，Thor 上实际编进 `_moe_C_apk_sm110.so` 的版本。相对 vLLM 只改了 `ops.cu`（约 18 行）和 `marlin_template.h`（约 22 行），改动处都标了 `APK:`：每个 kernel 启动时把 host pinned 标志读进 shared memory，主循环每 4 次迭代再查一次，prefill kernel 看到抢占标志就提前退出主循环；`apk_set_marlin_preempt()` 供 Python 设置标志地址 |
| `marlin_moe_wna16_min/` | 精简版：只手写实例化 3 种 kernel（GPTQ INT4、INT4 channelwise、NVFP4），`kernel_selector.h` 按 vLLM ff9b7d3a 的 4-ScalarTypeId 格式手写 |
| `apk_kernels/` | 5090 上写给 vLLM 的独立 APK MoE GEMM（`apk_moe_gemm.cu` 标量 FMA 版，`apk_moe_prod.cu` 两级 fan-out 版）和 Python 封装 `apk_moe.py`（运行时用 nvcc 把 `apk_moe_gemm.cu` 编成 `.so`）。Thor 脚本会尝试加载 `apk_moe_prod_sm110.so`（对应 `apk_moe_prod.cu`），但 Thor 上没有编出这个文件，脚本退回到普通的 pinned 内存标志 |
| `scripts/` | Thor 上的 Python 层封装和基准：`apk_thor.py`（hook vLLM 的 `fused_marlin_moe`，加载 `.so` 设置 tile 级抢占）、`bench_thor_apk.py`、`thor_moe_apk_bench*.py`（Qwen1.5-MoE-A2.7B 形状，比较 flag=0 / 1 的 MoE 层延迟）、`thor_apk_sweep.py`、`thor_apk_token_sweep.py` |

- Marlin 代码来自 vLLM，原文件头的 Apache-2.0 许可声明保留不变。
- 当时编译 `_moe_C_apk_sm110.so` 的命令没有保存下来。需要重建时，先在 `marlin_moe_wna16/` 里运行 `generate_kernels.py` 生成各 `sm80_kernel_*.cu` 和 `kernel_selector.h`，再与 `ops.cu` 一起按 vLLM 的方式编译。
- 脚本假设文件在 home 目录下的固定位置（`~/apk_thor_build/` 下的 `.so`、`~/models/` 下的模型、`~/.local` 的 site-packages），换机器要改。
