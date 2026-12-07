// Tensor Core 峰值实测 —— 纯 mma.sync 背靠背，操作数和累加器全在寄存器里。
//
// 目的：给 README 的「量化 GEMM 4096³」表补一列「占硬件峰值百分比」。
// 没有峰值做分母，就分不清「kernel 写得好」和「硬件本来就小」。
//
// 设计要点（每条都影响数字可信度）：
//   1. **零内存流量** —— 循环体里只有 mma，没有 global/shared 访问。
//      任何访存都会把结果拉低成访存瓶颈，而不是算力峰值。
//   2. **打断依赖链** —— NACC 个独立累加器轮转。否则相邻 mma 串行等 latency，
//      测出来是「延迟的倒数」而不是吞吐。
//   3. **阻止死代码消除** —— 累加值必须以某种方式影响 global 写。
//      条件永假但编译器无法证明，所以循环不会被删。这是这类 microbench
//      最经典的翻车方式（测出天文数字就是循环被优化掉了）。
//   4. 循环次数编译期常量 + unroll，循环开销不进分母。
//
// 编译（按设备选 arch，fp8 只有 sm_89+ 有）：
//   Thor: /usr/local/cuda-13.2/bin/nvcc -arch=sm_110a -O3 -DFP8_OK=1 -o tc_peak tc_peak.cu
//   Orin: /usr/local/cuda-12.6/bin/nvcc -arch=sm_87   -O3            -o tc_peak tc_peak.cu
//   5090: ~/miniforge3/bin/... 或 /usr/local/cuda-13.2/bin/nvcc -arch=sm_120a -O3 -DFP8_OK=1 ...
//
// ⚠️⚠️ **这个基准只测 `mma.sync`（同步 warp 级管道）的峰值。**
// 在有 tcgen05 的设备（Thor sm_110 / B200 sm_100）上，cuBLAS 走的是**异步
// Tensor Core**，实达吞吐会**超过**本基准测出的"峰值"——那不是测量错误，
// 是测错了管道。Thor 实测：mma.sync 峰值 60.9 TFLOPS，而 cuBLAS 实达 81.9。
// ncu 反推 cuBLAS 每条 tensor 指令做 780336 FLOP = 190× 一条 mma.sync。
// **判据：实达 > 本基准峰值，就说明该设备的主力管道不是 mma.sync。**
// Orin (sm_87) 没有 tcgen05，所以那里本基准就是真峰值（实测吻合 ~100%）。
//
// ⚠️ 两个测量陷阱（都实际踩到，见 README §2.1.0）：
//   1. **循环被 DCE 会给出天文数字**。NACC=32/WPB=16 那组报 196416 TFLOPS，
//      `-Xptxas -v` 显示 bf16 kernel 只用 20 个寄存器（正常 148）——整个
//      mma 循环被删了。判据：寄存器数骤降 + 吞吐超过物理可能。
//   2. **累加器太少测的是延迟不是吞吐**。NACC 2→16 时 Thor bf16 从 52.9
//      爬到 60.9。必须扫到不再涨才算摸到峰值。
//
// 可调（编译期）：-DNACC=<独立累加器数> -DWPB=<每 block warp 数> -DITER=<循环数>
#include <cstdio>
#include <unistd.h>      // usleep —— 负载中采样时钟用
#include <cuda_runtime.h>

#ifndef ITER
#define ITER 2048
#endif
#ifndef NACC
#define NACC 16      // 实测 Thor 上 2->16 还在涨（52.9->60.9），16 已接近饱和
#endif
#ifndef WPB
#define WPB 16       // 每 block warp 数
#endif
#ifndef BPSM
#define BPSM 8       // 每 SM block 数
#endif

#define CK(x) do{ cudaError_t e=(x); if(e){ printf("CUDA err: %s @%d\n", \
  cudaGetErrorString(e), __LINE__); return 1; } }while(0)

// ------------------------------------------------ float 累加型 (bf16/fp16/fp8)
#define MK_F(NAME, INSN, AINIT, BINIT)                                        \
__global__ void NAME(float *out) {                                            \
  float c[NACC][4]; unsigned a[NACC][4], b[NACC][2];                          \
  _Pragma("unroll")                                                           \
  for (int i = 0; i < NACC; i++) {                                            \
    for (int j = 0; j < 4; j++) { c[i][j] = 0.f; a[i][j] = (AINIT) + i + j; }  \
    for (int j = 0; j < 2; j++) b[i][j] = (BINIT) + i + j;                    \
  }                                                                           \
  _Pragma("unroll 4")                                                         \
  for (int it = 0; it < ITER; it++) {                                         \
    _Pragma("unroll")                                                         \
    for (int i = 0; i < NACC; i++)                                            \
      asm volatile(INSN " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
        : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3])           \
        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),              \
          "r"(b[i][0]), "r"(b[i][1]));                                        \
  }                                                                           \
  float s = 0;                                                                \
  for (int i = 0; i < NACC; i++) for (int j = 0; j < 4; j++) s += c[i][j];     \
  if (s == -1.5e38f) out[threadIdx.x] = s;  /* 永假，但阻止 DCE */             \
}

MK_F(k_bf16, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", 0x3f803f80u, 0x3f803f80u)
MK_F(k_fp16, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",   0x3c003c00u, 0x3c003c00u)
#if FP8_OK
MK_F(k_fp8,  "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32", 0x38383838u, 0x38383838u)
#endif

// ------------------------------------------------ int 累加型 (int8)
__global__ void k_s8(int *out) {
  int c[NACC][4]; unsigned a[NACC][4], b[NACC][2];
#pragma unroll
  for (int i = 0; i < NACC; i++) {
    for (int j = 0; j < 4; j++) { c[i][j] = 0; a[i][j] = 0x01010101u + i + j; }
    for (int j = 0; j < 2; j++) b[i][j] = 0x01010101u + i + j;
  }
#pragma unroll 4
  for (int it = 0; it < ITER; it++) {
#pragma unroll
    for (int i = 0; i < NACC; i++)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[i][0]), "+r"(c[i][1]), "+r"(c[i][2]), "+r"(c[i][3])
        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
          "r"(b[i][0]), "r"(b[i][1]));
  }
  int s = 0;
  for (int i = 0; i < NACC; i++) for (int j = 0; j < 4; j++) s += c[i][j];
  if (s == 0x7fffffff) out[threadIdx.x] = s;
}

// ------------------------------------------------ fp32 FFMA 对照（非 TC）
__global__ void k_ffma(float *out) {
  float acc[8], x = 1.0000001f;
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i] = i * 0.5f;
#pragma unroll 8
  for (int it = 0; it < ITER * 4; it++) {
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = fmaf(acc[i], x, 0.5f);
  }
  float s = 0;
  for (int i = 0; i < 8; i++) s += acc[i];
  if (s == -1.5e38f) out[threadIdx.x] = s;
}

static int g_sm, g_grid, g_block, g_warps;
static double g_clk;

#define BENCH(KERN, PTRTYPE, FLOP_PER_WARP_ITER, LABEL, UNIT)                 \
do {                                                                          \
  void *d; CK(cudaMalloc(&d, 4096));                                           \
  for (int i = 0; i < 3; i++) KERN<<<g_grid, g_block>>>((PTRTYPE)d);           \
  CK(cudaDeviceSynchronize());                                                 \
  cudaEvent_t ev0, ev1; cudaEventCreate(&ev0); cudaEventCreate(&ev1);          \
  cudaEventRecord(ev0);                                                        \
  for (int i = 0; i < REPS; i++) KERN<<<g_grid, g_block>>>((PTRTYPE)d);        \
  /* 在负载中采样时钟 —— Jetson 跑起来会降频，空闲值当分母会算出 >100% 规格。 \
     8 次 × 2ms 跨越整个计时窗口，取最低值 */                                  \
  double clk_load = sample_clock_under_load(8, 2000);                          \
  cudaEventRecord(ev1); CK(cudaEventSynchronize(ev1));                         \
  float ms; cudaEventElapsedTime(&ms, ev0, ev1); cudaFree(d);                  \
  if (clk_load > 0) g_clk = clk_load;                                          \
  double fl = (double)g_warps * ITER * NACC * (FLOP_PER_WARP_ITER) * REPS;     \
  double t = fl / (ms * 1e-3) / 1e12;                                          \
  double per = t * 1e12 / g_sm / g_clk;                                        \
  /* 自检:每 SM 每 clk 超过 8192 FLOP 在任何现有架构上都不可能,               \
     必然是循环被 DCE 掉了(实测踩过:报 196416 TFLOPS、寄存器从 148 掉到 20)。 \
     宁可显式报错,也不要把空 kernel 的数字当峰值写进文档。*/                  \
  if (per > 8192.0) {                                                          \
    printf("  %-16s %10s      %8s  ** 无效: %.0f FLOP/SM/clk 超物理上限,\n",   \
           LABEL, "DCE?", "-", per);                                           \
    printf("  %-16s 循环很可能被优化掉了 —— 用 -Xptxas -v 查寄存器数是否骤降\n", ""); \
  } else                                                                       \
    printf("  %-16s %10.1f %s   %8.1f\n", LABEL, t, UNIT, per);                \
} while (0)

#define REPS 30

// CUDA 13 删掉了 cudaDeviceProp::clockRate。且 Jetson 上它本来就不准
// （nvidia-smi 的 clocks.max.sm 也报 N/A）—— 以 devfreq 的 cur_freq 为准。
//
// ⚠️ **必须在负载中采样，不能空闲时读一次。** Thor 实测空闲 1575 MHz、
// 跑起来掉到 1503 MHz。用空闲值当分母会把 FLOP/SM/clk 算高，
// 出现 "FFMA = 121% 规格" 这种超物理上限的荒谬值 —— 那不是硬件超频，
// 是分母用错了。本程序在每次 BENCH 的计时窗口内采样，取实际值。
static double read_clock_hz() {
  const char *paths[] = {
    "/sys/class/devfreq/gpu-gpc-0/cur_freq",     // Thor
    "/sys/class/devfreq/17000000.gpu/cur_freq",  // Orin
    "/sys/class/devfreq/gpu.0/cur_freq",
  };
  for (int i = 0; i < 3; i++) {
    FILE *f = fopen(paths[i], "r");
    if (!f) continue;
    double v = 0;
    if (fscanf(f, "%lf", &v) == 1 && v > 0) { fclose(f); return v; }
    fclose(f);
  }
  int khz = 0;
  cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0);   // 桌面卡走这条
  return khz * 1e3;
}

// 负载中采样时钟。调用时 kernel 已排队在跑（异步 launch），
// 所以读到的是真实工作频率而非空闲频率。
// 取**最低**值:降频后的频率才是算 FLOP/SM/clk 的正确分母,
// 用空闲值会算出 ">100% 规格" 那种荒谬结果（Thor 实测 1575 -> 1503 MHz）。
static double sample_clock_under_load(int n_samples, int gap_us) {
  double lo = 0;
  for (int i = 0; i < n_samples; i++) {
    double v = read_clock_hz();
    if (v > 0 && (lo == 0 || v < lo)) lo = v;
    if (gap_us > 0) usleep(gap_us);
  }
  return lo;
}

int main() {
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  g_sm = p.multiProcessorCount;
  g_clk = read_clock_hz();
  g_block = 32 * WPB;
  g_grid = g_sm * BPSM;
  g_warps = g_grid * (g_block / 32);

  printf("=== %s  sm_%d%d  SM=%d  clock=%.0f MHz (devfreq cur_freq) ===\n",
         p.name, p.major, p.minor, g_sm, g_clk / 1e6);
  printf("ITER=%d NACC=%d grid=%d block=%d (%d warps) REPS=%d\n\n",
         ITER, NACC, g_grid, g_block, g_warps, REPS);
  printf("  %-16s %10s      %8s\n", "精度", "峰值", "FLOP/SM/clk");
  printf("  --------------------------------------------------\n");

  BENCH(k_bf16, float*, 4096.0, "bf16 m16n8k16", "TFLOPS");
  BENCH(k_fp16, float*, 4096.0, "fp16 m16n8k16", "TFLOPS");
  BENCH(k_s8,   int*,   8192.0, "int8 m16n8k32", "TOPS  ");
#if FP8_OK
  BENCH(k_fp8,  float*, 8192.0, "fp8  m16n8k32", "TFLOPS");
#endif
  // FFMA: 每 warp 每 iter = 32 线程 × 8 fma × 2 flop，且外层多跑 4×
  {
    void *d; CK(cudaMalloc(&d, 4096));
    for (int i = 0; i < 3; i++) k_ffma<<<g_grid, g_block>>>((float*)d);
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < REPS; i++) k_ffma<<<g_grid, g_block>>>((float*)d);
    cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1); cudaFree(d);
    double fl = (double)g_warps * 32.0 * (ITER * 4) * 8 * 2.0 * REPS;
    double t = fl / (ms * 1e-3) / 1e12;
    printf("  %-16s %10.1f TFLOPS   %8.1f  <- 非 TC 对照\n",
           "fp32 FFMA", t, t * 1e12 / g_sm / g_clk);
  }
  printf("\n注: FLOP/SM/clk 是每 SM 每时钟的 FLOP 数，用来对照架构规格\n");
  printf("    (如 bf16 TC 每 SM 每 clk 理论 1024 FLOP = 512 FMA)\n");
  return 0;
}
