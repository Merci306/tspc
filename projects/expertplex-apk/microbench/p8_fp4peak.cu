// Block-scaled FP4 PEAK throughput -- the number missing from p7_peak.cu.
//
// FP4 does not use the plain mma.sync shapes p7 measured. It splits into two mutually
// exclusive instruction paths, and each machine has exactly one of them:
//
//   sm_120 (RTX 5090):  mma.sync.aligned.m16n8k64...block_scale   accumulator in REGISTERS
//   sm_100/sm_110:      tcgen05.mma...block_scale                 accumulator in TMEM
//
// This probe issues whichever one the target has, back to back, with all operands resident
// in registers (sm_120 path) so the result is an instruction-issue ceiling rather than a
// GEMM's achieved figure.
//
// Why this matters here: a previous run measured Thor's bf16 mma.sync ceiling at 60.6 TFLOPS
// while a real cuBLAS bf16 GEMM on the same machine achieves 82 -- i.e. above the "peak".
// That is not a paradox, it is proof the mma.sync path is NOT Thor's main tensor-core unit.
// Peak on sm_110 has to be measured through tcgen05, or not claimed at all.
//
// m16n8k64 block_scale: 16*8*64*2 = 16384 FLOP per warp-level instruction.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); exit(1);} } while(0)

#define NACC     8
#define THREADS  128

__global__ void k_cal(long long cycles, int* sink) {
  long long t0 = clock64(); int a = threadIdx.x;
  while (clock64() - t0 < cycles) a = a*1664525 + 1013904223;
  if (threadIdx.x == 0) *sink = a;
}

// ---------------------------------------------------------------- sm_120: mma.sync block_scale
// Operands: A = 4 regs of packed e2m1 (32 nibbles), B = 2 regs, plus scale-factor regs and
// the (byte-id, thread-id) selectors that pick which SF lane applies.
__global__ void k_fp4_sync(int iters, float* sink) {
#if defined(FP4_SYNC)
  // 0x22 = two e2m1 values of 1.0 packed per byte (e2m1 1.0 == 0b0010)
  unsigned a0=0x22222222u,a1=0x22222222u,a2=0x22222222u,a3=0x22222222u;
  unsigned b0=0x22222222u,b1=0x22222222u;
  unsigned sfa=0x7F7F7F7Fu, sfb=0x7F7F7F7Fu;      // e4m3 ~1.0 scale factors
  float d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0.f;d[j][1]=0.f;d[j][2]=0.f;d[j][3]=0.f; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};"
        : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb));
  }
  float s=0.f;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]+d[j][1]+d[j][2]+d[j][3];
  if (s == 1.2345e-31f) sink[0]=s;
#endif
}

// Fallback shape without the scale_vec::4X modifier, in case the assembler wants the
// plain nvf4 form. Reported separately so a failure of one does not hide the other.
__global__ void k_fp4_sync_alt(int iters, float* sink) {
#if defined(FP4_SYNC)
  unsigned a0=0x22222222u,a1=0x22222222u,a2=0x22222222u,a3=0x22222222u;
  unsigned b0=0x22222222u,b1=0x22222222u;
  unsigned sfa=0x7F7F7F7Fu, sfb=0x7F7F7F7Fu;
  float d[NACC][4];
  #pragma unroll
  for (int j=0;j<NACC;++j){ d[j][0]=0.f;d[j][1]=0.f;d[j][2]=0.f;d[j][3]=0.f; }
  #pragma unroll 1
  for (int i=0;i<iters;++i) {
    #pragma unroll
    for (int j=0;j<NACC;++j)
      asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale"
        ".f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0, 0}, {%11}, {0, 0};"
        : "+f"(d[j][0]),"+f"(d[j][1]),"+f"(d[j][2]),"+f"(d[j][3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb));
  }
  float s=0.f;
  #pragma unroll
  for (int j=0;j<NACC;++j) s+=d[j][0]+d[j][1]+d[j][2]+d[j][3];
  if (s == 1.2345e-31f) sink[0]=s;
#endif
}

struct Shape { const char* name; void(*fn)(int,float*); double flop; };

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s  sm_%d%d  SMs=%d\n", p.name, p.major, p.minor, p.multiProcessorCount);

  int* d_ci; CK(cudaMalloc(&d_ci, 4));
  double ghz = 0;
  { cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    k_cal<<<1,128>>>(50000000LL,d_ci); CK(cudaDeviceSynchronize());
    std::vector<double> g;
    for (int t=0;t<3;++t){
      CK(cudaEventRecord(a)); k_cal<<<1,128>>>(300000000LL,d_ci); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      g.push_back(300000000.0/(ms*1e6));
    }
    std::sort(g.begin(),g.end()); ghz=g[1];
    printf("# clock MEASURED=%.4f GHz (3 trials %.4f-%.4f)\n", ghz, g.front(), g.back());
  }

#if !defined(FP4_SYNC)
  printf("\nCHECK fp4_mma_sync: NOT COMPILED IN.\n");
  printf("=> Build with -DFP4_SYNC on an sm_120a target. On sm_100a/sm_110a the FP4 path is\n");
  printf("   tcgen05.mma...block_scale with a TMEM accumulator, which cannot be driven from\n");
  printf("   registers the way this probe does -- it needs tcgen05.alloc + tcgen05.cp staging.\n");
  return 0;
#else
  const Shape shapes[] = {
    {"fp4 nvf4  m16n8k64 sv4X", k_fp4_sync,     16384.0},
    {"fp4 mxf4  m16n8k32",      k_fp4_sync_alt,  8192.0},
  };
  float* d_sink; CK(cudaMalloc(&d_sink,16));
  printf("\n%-28s %-12s %-14s %s\n", "shape", "TFLOP/s", "FLOP/cyc/SM", "note");
  for (const Shape& s : shapes) {
    int occ=0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,(void*)s.fn,THREADS,0)!=cudaSuccess||occ<1){
      printf("%-28s %-12s occupancy query failed\n", s.name, "SKIP"); cudaGetLastError(); continue; }
    int grid = occ*p.multiProcessorCount;
    s.fn<<<grid,THREADS>>>(100,d_sink);
    if (cudaDeviceSynchronize()!=cudaSuccess){
      printf("%-28s %-12s %s\n", s.name, "SKIP", cudaGetErrorName(cudaGetLastError()));
      cudaGetLastError(); continue; }
    double best=0;
    for (int r=0;r<3;++r){
      cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a)); s.fn<<<grid,THREADS>>>(20000,d_sink); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      double warps=(double)grid*(THREADS/32);
      best=std::max(best, warps*20000.0*NACC*s.flop/(ms*1e-3)/1e12);
      cudaEventDestroy(a); cudaEventDestroy(b);
    }
    printf("%-28s %-12.1f %-14.0f occ=%d grid=%d\n",
           s.name, best, best*1e12/(ghz*1e9)/p.multiProcessorCount, occ, grid);
  }
  return 0;
#endif
}
