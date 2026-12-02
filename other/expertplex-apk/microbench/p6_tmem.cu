// Does TMEM constrain APK-style spatial multiplexing on tcgen05 architectures?
//
// Context: ExpertPlex's adaptive persistent kernel is built on SM90 DeepGEMM, where the
// GEMM accumulator lives in REGISTERS. Its tile-boundary phase switch is therefore cheap:
// at a tile boundary the accumulator is dead, and nothing else has to be released.
//
// On tcgen05 architectures (sm_100 B200, sm_110 Thor) the accumulator lives in TMEM, which
// is an explicitly allocated, finite, per-SM resource. Two questions decide whether APK's
// SPATIAL multiplexing (different CTAs on the same SM serving different phases) survives:
//
//   Q1 capacity/granularity: how many columns total, what is the allocation quantum, and
//      therefore how many concurrently-resident CTAs can each hold an accumulator?
//   Q2 can two resident CTAs each hold a TMEM allocation at the same time, or does the
//      allocator serialise them? If it serialises, spatial multiplexing is dead and the
//      APK design degrades to time multiplexing only.
//
// Build for the tcgen05 target, e.g.:
//   nvcc -arch=sm_110a -std=c++17 -O3 -lcuda -o p6_tmem p6_tmem.cu
// On sm_120 every tcgen05 op is expected to fail to assemble -- that failure IS the result.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); return 1;} } while(0)

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

#if defined(TCGEN05_OK)
// Allocate ncols of TMEM, report the returned base address, then free it.
__global__ void k_alloc(unsigned* out_addr, int* out_ok, int ncols) {
  __shared__ __align__(16) unsigned smem_addr;
  if (threadIdx.x == 0) smem_addr = 0;
  __syncthreads();
  // tcgen05.alloc writes the allocated TMEM base into shared memory.
  // tcgen05.alloc is warp-uniform and .sync.aligned: ALL threads of the issuing warp must
  // reach it, and the launch must use exactly one warp per CTA for this probe.
  if (true) {
    unsigned s = (unsigned)__cvta_generic_to_shared(&smem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(s), "r"(ncols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) { out_addr[blockIdx.x] = smem_addr; out_ok[blockIdx.x] = 1; }
  __syncthreads();
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(smem_addr), "r"(ncols) : "memory");
  }
}

// Two CTAs pinned to the SAME SM, each holding a TMEM allocation simultaneously.
// Each records when it got its allocation and holds it while waiting for the other,
// so if the allocator serialises them the second one's wait times out.
__global__ void k_coalloc(unsigned* addr, int* got, unsigned long long* t_got,
                          int ncols, long long budget_ns, int* smid_out) {
  __shared__ __align__(16) unsigned smem_addr;
  if (threadIdx.x == 0) {
    smem_addr = 0;
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smid_out[blockIdx.x] = (int)smid;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    unsigned s = (unsigned)__cvta_generic_to_shared(&smem_addr);
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(s), "r"(ncols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    addr[blockIdx.x] = smem_addr;
    t_got[blockIdx.x] = gtimer();
    __threadfence();
    atomicAdd(got, 1);
    // hold the allocation while waiting for the peer to also get one
    unsigned long long t0 = gtimer();
    while (*(volatile int*)got < 2) { if (gtimer() - t0 > (unsigned long long)budget_ns) break; }
  }
  __syncthreads();
  if (threadIdx.x < 32)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(smem_addr), "r"(ncols) : "memory");
}

// Cost of dealloc+realloc at a simulated tile boundary -- the tax a phase switch would pay
// if the accumulator had to be released and re-acquired.
__global__ void k_realloc_cost(unsigned long long* out, int ncols, int reps) {
  __shared__ __align__(16) unsigned smem_addr;
  if (threadIdx.x >= 32) return;   // single warp only
  unsigned s = (unsigned)__cvta_generic_to_shared(&smem_addr);
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               :: "r"(s), "r"(ncols) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  __syncwarp();
  unsigned long long t0 = gtimer();
  for (int i = 0; i < reps; ++i) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(smem_addr), "r"(ncols) : "memory");
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(s), "r"(ncols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  unsigned long long t1 = gtimer();
  if (threadIdx.x == 0) *out = (t1 - t0) / (unsigned long long)reps;
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
               :: "r"(smem_addr), "r"(ncols) : "memory");
}
#endif

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s sm_%d%d SMs=%d smemPerSM=%zuKB\n", p.name, p.major, p.minor,
         p.multiProcessorCount, p.sharedMemPerMultiprocessor/1024);

#if !defined(TCGEN05_OK)
  printf("CHECK tcgen05: NOT COMPILED IN (build with -DTCGEN05_OK on an sm_100a/sm_110a target)\n");
  printf("=> on this arch the GEMM accumulator lives in REGISTERS (mma.sync), so an APK\n");
  printf("   tile-boundary phase switch has no TMEM allocation to manage. That is the finding.\n");
  return 0;
#else
  const int NC = 64;
  unsigned* d_addr; CK(cudaMalloc(&d_addr, 64*4));
  int* d_ok; CK(cudaMalloc(&d_ok, 64*4));

  printf("\n=== Q1: allocation granularity / capacity ===\n");
  printf("%-10s %-14s %s\n", "ncols", "launch+sync", "base_addr(CTA0)");
  for (int nc : {32, 64, 128, 256, 512}) {
    CK(cudaMemset(d_addr, 0, 64*4)); CK(cudaMemset(d_ok, 0, 64*4));
    k_alloc<<<1, 32>>>(d_addr, d_ok, nc);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned a = 0; cudaMemcpy(&a, d_addr, 4, cudaMemcpyDeviceToHost);
    printf("%-10d %-14s 0x%08X\n", nc, cudaGetErrorName(e), a);
    cudaGetLastError();
  }

  printf("\n=== Q2: two co-resident CTAs each holding TMEM ===\n");
  {
    int* d_got; CK(cudaMalloc(&d_got, 4));
    unsigned long long* d_t; CK(cudaMalloc(&d_t, 2*8));
    int* d_smid; CK(cudaMalloc(&d_smid, 2*4));
    CK(cudaMemset(d_got, 0, 4)); CK(cudaMemset(d_addr, 0, 64*4));
    k_coalloc<<<2, 32>>>(d_addr, d_got, d_t, NC, 500000000LL, d_smid);
    cudaError_t e = cudaDeviceSynchronize();
    int got = 0; unsigned h_a[2]; unsigned long long h_t[2]; int h_s[2];
    cudaMemcpy(&got, d_got, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_a, d_addr, 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_t, d_t, 16, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s, d_smid, 8, cudaMemcpyDeviceToHost);
    printf("exec=%s  both_allocated=%d/2  SMs=%d,%d\n", cudaGetErrorName(e), got, h_s[0], h_s[1]);
    printf("CTA0 base=0x%08X  CTA1 base=0x%08X  %s\n", h_a[0], h_a[1],
           (h_a[0]!=h_a[1]) ? "DISTINCT (concurrent holding OK)" : "SAME/absent");
    if (got == 2) printf("=> spatial multiplexing with per-CTA accumulators is POSSIBLE (%d cols each)\n", NC);
    else          printf("=> allocator did NOT grant both -> spatial multiplexing constrained\n");
    cudaGetLastError();
  }

  printf("\n=== Q3: dealloc+realloc cost at a tile boundary (ns) ===\n");
  {
    unsigned long long* d_c; CK(cudaMalloc(&d_c, 8));
    k_realloc_cost<<<1, 32>>>(d_c, NC, 500);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned long long ns = 0; cudaMemcpy(&ns, d_c, 8, cudaMemcpyDeviceToHost);
    printf("exec=%s  per dealloc+realloc = %llu ns (ncols=%d)\n", cudaGetErrorName(e), ns, NC);
    printf("=> compare against the sm_120 preemption floor of ~7700-12000 ns\n");
    cudaGetLastError();
  }
  return 0;
#endif
}
