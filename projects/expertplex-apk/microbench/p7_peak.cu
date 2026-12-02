// Tensor-core PEAK throughput: back-to-back mma.sync with zero memory traffic.
//
// Why this and not a GEMM: a cuBLAS/CUTLASS GEMM figure is an ACHIEVED number that folds in
// memory bandwidth, tiling and epilogue. To know what fraction of the machine a kernel is
// actually using we need the instruction-issue ceiling. So: keep every operand in registers,
// issue NACC INDEPENDENT MMAs per iteration (independent so this measures throughput, not
// dependent-chain latency), and never touch memory inside the timed loop.
//
// Reported per shape: TFLOP/s, and FLOP/cycle/SM -- the clock-normalised figure, which is
// comparable against the architectural spec regardless of boost clock or SM count.
//
// Portable across sm_87 (Orin, Ampere) / sm_110 (Thor) / sm_120 (5090). Each shape is gated on
// the arch that introduced it AND on a runtime launch check, so an unavailable shape reports
// SKIP with the actual error instead of poisoning the whole run.
//
// NOT measured here: block-scaled FP4 peak. That needs mma.sync...block_scale (sm_120) or
// tcgen05.mma...block_scale + TMEM (sm_100/sm_110), which take scale-factor operands and a
// different register layout -- a separate probe. See the note printed at the end.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); exit(1);} } while(0)

#define NACC     8       // independent accumulator chains per warp (hides TC latency)
#define THREADS  128     // 4 warps per CTA

__global__ void k_cal(long long cycles, int* sink) {
  long long t0 = clock64(); int a = threadIdx.x;
  while (clock64() - t0 < cycles) a = a*1664525 + 1013904223;
  if (threadIdx.x == 0) *sink = a;
}

// ---------------------------------------------------------------- fp16 -> f32
// m16n8k16: 16*8*16*2 = 4096 FLOP per warp-level instruction
__global__ void k_f16f32(int iters, float* sink) {
  unsigned a0=0x3C003C00u,a1=0x3C003C00u,a2=0x3C003C00u,a3=0x3C003C00u;   // 1.0h
  unsigned b0=0x3C003C00u,b1=0x3C003C00u;
  float d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0.f;d[j][1]=0.f;d[j][2]=0.f;d[j][3]=0.f; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  float s=0.f;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]+d[j][1]+d[j][2]+d[j][3];
  if (s == 1.2345e-31f) sink[0]=s;          // never true; keeps the chain live
}

// ---------------------------------------------------------------- fp16 -> f16
__global__ void k_f16f16(int iters, float* sink) {
  unsigned a0=0x3C003C00u,a1=0x3C003C00u,a2=0x3C003C00u,a3=0x3C003C00u;
  unsigned b0=0x3C003C00u,b1=0x3C003C00u;
  unsigned d[NACC][2];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0u; d[j][1]=0u; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                   "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                   : "+r"(d[j][0]),"+r"(d[j][1])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  unsigned s=0u;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]^d[j][1];
  if (s == 0xDEADBEEFu) sink[0]=1.f;
}

// ---------------------------------------------------------------- bf16 -> f32
__global__ void k_bf16(int iters, float* sink) {
#if __CUDA_ARCH__ >= 800
  unsigned a0=0x3F803F80u,a1=0x3F803F80u,a2=0x3F803F80u,a3=0x3F803F80u;   // 1.0bf16
  unsigned b0=0x3F803F80u,b1=0x3F803F80u;
  float d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0.f;d[j][1]=0.f;d[j][2]=0.f;d[j][3]=0.f; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  float s=0.f;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]+d[j][1]+d[j][2]+d[j][3];
  if (s == 1.2345e-31f) sink[0]=s;
#endif
}

// ---------------------------------------------------------------- int8 -> s32
// m16n8k32: 16*8*32*2 = 8192 OP per warp-level instruction
__global__ void k_s8(int iters, float* sink) {
#if __CUDA_ARCH__ >= 800
  unsigned a0=0x01010101u,a1=0x01010101u,a2=0x01010101u,a3=0x01010101u;
  unsigned b0=0x01010101u,b1=0x01010101u;
  int d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0;d[j][1]=0;d[j][2]=0;d[j][3]=0; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+r"(d[j][0]),"+r"(d[j][1]),"+r"(d[j][2]),"+r"(d[j][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  int s=0;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]^d[j][1]^d[j][2]^d[j][3];
  if (s == 0x7EADBEEF) sink[0]=1.f;
#endif
}

// ---------------------------------------------------------------- fp8 e4m3 -> f32
// sm_89+. m16n8k32: 8192 FLOP per warp-level instruction.
__global__ void k_fp8(int iters, float* sink) {
#if (__CUDA_ARCH__ >= 890)
  unsigned a0=0x38383838u,a1=0x38383838u,a2=0x38383838u,a3=0x38383838u;   // 1.0 e4m3
  unsigned b0=0x38383838u,b1=0x38383838u;
  float d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0.f;d[j][1]=0.f;d[j][2]=0.f;d[j][3]=0.f; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
                   : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
  }
  float s=0.f;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]+d[j][1]+d[j][2]+d[j][3];
  if (s == 1.2345e-31f) sink[0]=s;
#endif
}

struct Shape { const char* name; void(*fn)(int,float*); double flop_per_mma; int min_arch; };

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  const int arch = p.major*100 + p.minor*10;
  printf("# %s  sm_%d%d  SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);

  int* d_ci; CK(cudaMalloc(&d_ci, 4));
  double ghz = 0;
  { cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    k_cal<<<1,128>>>(50000000LL, d_ci); CK(cudaDeviceSynchronize());
    std::vector<double> g;
    for (int t=0;t<3;++t){
      CK(cudaEventRecord(a)); k_cal<<<1,128>>>(300000000LL,d_ci); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      g.push_back(300000000.0/(ms*1e6));
    }
    std::sort(g.begin(),g.end()); ghz = g[1];
    int rep=-1; cudaDeviceGetAttribute(&rep,cudaDevAttrClockRate,0); cudaGetLastError();
    printf("# clock: reported=%.3f GHz  MEASURED=%.4f GHz  (3 trials %.4f-%.4f)\n",
           rep/1e6, ghz, g.front(), g.back());
  }

  const Shape shapes[] = {
    {"fp16 -> f32  m16n8k16", k_f16f32, 4096.0, 750},
    {"fp16 -> f16  m16n8k16", k_f16f16, 4096.0, 750},
    {"bf16 -> f32  m16n8k16", k_bf16,   4096.0, 800},
    {"int8 -> s32  m16n8k32", k_s8,     8192.0, 800},
    {"fp8e4m3->f32 m16n8k32", k_fp8,    8192.0, 890},
  };

  float* d_sink; CK(cudaMalloc(&d_sink, 16));
  printf("\n%-24s %-12s %-14s %-10s %s\n",
         "shape", "TFLOP/s", "FLOP/cyc/SM", "occ", "note");

  for (const Shape& s : shapes) {
    if (arch < s.min_arch) {
      printf("%-24s %-12s %-14s %-10s needs sm_%d\n", s.name, "SKIP", "-", "-", s.min_arch/10);
      continue;
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,(void*)s.fn,THREADS,0)!=cudaSuccess || occ<1) {
      printf("%-24s %-12s occupancy query failed\n", s.name, "SKIP");
      cudaGetLastError(); continue;
    }
    const int grid = occ * p.multiProcessorCount;
    s.fn<<<grid,THREADS>>>(100, d_sink);                 // warm + runtime availability check
    if (cudaDeviceSynchronize() != cudaSuccess) {
      printf("%-24s %-12s %s\n", s.name, "SKIP", cudaGetErrorName(cudaGetLastError()));
      cudaGetLastError(); continue;
    }
    const int iters = 20000;
    double best = 0;
    for (int r=0;r<3;++r) {
      cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a)); s.fn<<<grid,THREADS>>>(iters,d_sink); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      const double warps = (double)grid * (THREADS/32);
      const double flop  = warps * (double)iters * NACC * s.flop_per_mma;
      best = std::max(best, flop/(ms*1e-3)/1e12);
      cudaEventDestroy(a); cudaEventDestroy(b);
    }
    printf("%-24s %-12.1f %-14.0f %-10d grid=%d\n",
           s.name, best, best*1e12/(ghz*1e9)/p.multiProcessorCount, occ, grid);
  }

  printf("\n# FLOP/cyc/SM is clock-normalised -- compare it to the architectural spec.\n");
  printf("# Block-scaled FP4 peak is NOT measured here: it needs mma.sync...block_scale\n");
  printf("# (sm_120) or tcgen05.mma...block_scale + TMEM (sm_100/sm_110), which take\n");
  printf("# scale-factor operands and a different layout. Separate probe required.\n");
  return 0;
}
