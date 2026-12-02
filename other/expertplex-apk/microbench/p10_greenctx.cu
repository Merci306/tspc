// Green Context as a phase-isolation mechanism -- the last row of ExpertPlex Table 1 that is
// both available and unmeasured on this machine.
//
// The paper's claim: Green Context partitions each GPU by phase and FIXES those resources for
// the duration of a kernel, so it cannot track resource changes across operations or the
// layerwise variation in routed expert load. Reported cost: prefill 4.07x slower.
//
// What this measures on sm_120:
//   G1 what the driver actually grants -- SM partition granularity and the rounding rule
//   G2 whether two green contexts really get DISJOINT SMs (verified by reading %smid, not
//      by trusting the API)
//   G3 the isolation quality: a decode-like kernel in one partition while a prefill-like
//      kernel saturates the other, vs the same decode alone
//   G4 the cost the paper actually attacks: how long it takes to CHANGE the split, which is
//      what a per-layer MoE load shift would require
//
// Reference points already measured on this same GPU (see FINDINGS.md):
//   CUDA stream priority: decode 65.8x exclusive at 1ms prefill, 413x at 5ms
//   APK tile-level preemption: decode ~28us regardless of prefill length; notice 1.7-4.3us
//   real NVFP4 tile: 26-79us

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <set>
#include <algorithm>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define DRV(x) do { CUresult r=(x); if(r!=CUDA_SUCCESS){ const char* s=nullptr; \
  cuGetErrorString(r,&s); printf("DRV_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,s?s:"?"); \
  return 1;} } while(0)
#define DRVW(x) do { CUresult r=(x); if(r!=CUDA_SUCCESS){ const char* s=nullptr; \
  cuGetErrorString(r,&s); printf("  (warn) %s -> %s\n",#x,s?s:"?"); } } while(0)

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

// Records which SM each CTA landed on, then holds it for `hold_ns` so partitions coexist.
extern "C" __global__ void k_probe(int* smid, unsigned long long hold_ns) {
  if (threadIdx.x == 0) {
    unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    smid[blockIdx.x] = (int)s;
    unsigned long long t0 = gtimer();
    while (gtimer() - t0 < hold_ns) __nanosleep(1000);
  }
}

// prefill-like: long, throughput-oriented, saturates whatever it is given
extern "C" __global__ void k_prefill(int* sink, unsigned long long hold_ns) {
  unsigned long long t0 = gtimer(); int a = threadIdx.x;
  while (gtimer() - t0 < hold_ns) { for (int i=0;i<64;++i) a = a*1664525 + 1013904223; }
  if (threadIdx.x == 0 && blockIdx.x == 0) sink[0] = a;
}

// decode-like: short, latency-critical
extern "C" __global__ void k_decode(int* sink, int iters) {
  int a = threadIdx.x;
  for (int i=0;i<iters;++i) a = a*1664525 + 1013904223;
  if (threadIdx.x == 0) atomicAdd(sink, a & 1);
}

static double pct(std::vector<double> v, double q){
  if (v.empty()) return 0; std::sort(v.begin(), v.end());
  return v[std::min(v.size()-1,(size_t)(v.size()*q))];
}

int main() {
  DRV(cuInit(0));
  CUdevice dev; DRV(cuDeviceGet(&dev, 0));
  char name[128]; DRV(cuDeviceGetName(name, sizeof(name), dev));
  int nsm=0; DRV(cuDeviceGetAttribute(&nsm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
  int drv=0; cuDriverGetVersion(&drv);
  printf("# %s  SMs=%d  driver API=%d\n", name, nsm, drv);

  // ---------------------------------------------------------------- G1: what is grantable
  CUdevResource full;
  DRV(cuDeviceGetDevResource(dev, &full, CU_DEV_RESOURCE_TYPE_SM));
  printf("\n=== G1: SM partition granularity ===\n");
  printf("full device resource: %u SMs\n", full.sm.smCount);
  printf("%-12s %-10s %-14s %s\n", "request", "groups", "granted/group", "note");

  for (int req : {1, 2, 4, 8, 16, 32, 64, 85}) {
    CUdevResource split[64];
    unsigned int ngroups = 64;
    CUdevResource remainder;
    CUresult r = cuDevSmResourceSplitByCount(split, &ngroups, &full, &remainder, 0, req);
    if (r != CUDA_SUCCESS) {
      const char* s=nullptr; cuGetErrorString(r,&s);
      printf("%-12d %-10s %-14s %s\n", req, "-", "-", s?s:"?");
      continue;
    }
    printf("%-12d %-10u %-14u remainder=%u\n", req, ngroups,
           ngroups ? split[0].sm.smCount : 0, remainder.sm.smCount);
  }

  // ---------------------------------------------------------------- G2:真的隔离吗
  printf("\n=== G2: do two green contexts get DISJOINT SMs? (verified via %%smid) ===\n");
  {
    CUdevResource split[32]; unsigned int ngroups = 32; CUdevResource rem;
    // Ask for a quarter, NOT a half. G1 showed the driver rounds up to a multiple of the
    // 8-SM granularity and then keeps only whole groups: requesting nsm/2 = 85 yields ONE
    // group of 88 with 82 SMs stranded in the remainder, so there is no second partition to
    // test against. A quarter leaves at least 2 usable groups on any SM count here.
    int want = nsm / 4;
    CUresult r = cuDevSmResourceSplitByCount(split, &ngroups, &full, &rem, 0, want);
    if (r != CUDA_SUCCESS || ngroups < 2) {
      const char* s=nullptr; cuGetErrorString(r,&s);
      printf("split(%d) failed or <2 groups (ngroups=%u, %s) -- cannot test disjointness\n",
             want, ngroups, s?s:"?");
    } else {
      printf("split into %u groups of %u SMs each\n", ngroups, split[0].sm.smCount);
      CUgreenCtx gctx[2]; CUstream gs[2]; int* d_smid[2];
      bool ok = true;
      for (int i = 0; i < 2 && ok; ++i) {
        CUdevResourceDesc desc;
        if (cuDevResourceGenerateDesc(&desc, &split[i], 1) != CUDA_SUCCESS) { ok=false; break; }
        if (cuGreenCtxCreate(&gctx[i], desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) { ok=false; break; }
        if (cuGreenCtxStreamCreate(&gs[i], gctx[i], CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) { ok=false; break; }
      }
      if (!ok) printf("green ctx / stream creation FAILED\n");
      else {
        const int G = split[0].sm.smCount * 2;   // 2 CTAs per SM worth of blocks
        for (int i=0;i<2;++i) cudaMalloc(&d_smid[i], G*4);
        for (int i=0;i<2;++i) cudaMemset(d_smid[i], -1, G*4);
        // launch both concurrently, each holding for 300ms so they truly coexist
        for (int i=0;i<2;++i) {
          void* args[] = { &d_smid[i], nullptr };
          unsigned long long hold = 300000000ULL;
          void* a2[] = { &d_smid[i], &hold };
          CUfunction f = nullptr;   // use runtime API launch on the green stream instead
          (void)args; (void)f;
          k_probe<<<G, 64, 0, (cudaStream_t)gs[i]>>>(d_smid[i], hold);
        }
        cudaDeviceSynchronize();
        std::set<int> s0, s1;
        std::vector<int> h(G);
        cudaMemcpy(h.data(), d_smid[0], G*4, cudaMemcpyDeviceToHost);
        for (int v : h) if (v >= 0) s0.insert(v);
        cudaMemcpy(h.data(), d_smid[1], G*4, cudaMemcpyDeviceToHost);
        for (int v : h) if (v >= 0) s1.insert(v);
        std::vector<int> inter;
        std::set_intersection(s0.begin(),s0.end(),s1.begin(),s1.end(),std::back_inserter(inter));
        printf("ctx0 ran on %zu distinct SMs, ctx1 on %zu, OVERLAP = %zu\n",
               s0.size(), s1.size(), inter.size());
        printf("=> %s\n", inter.empty() ? "DISJOINT (real spatial partition)"
                                        : "OVERLAPPING (partition not enforced!)");
      }
    }
  }

  // ---------------------------------------------------------------- G3: isolation quality
  printf("\n=== G3: decode latency under a saturating prefill in the OTHER partition ===\n");
  {
    int* d_sink; cudaMalloc(&d_sink, 4); cudaMemset(d_sink, 0, 4);
    const int DEC_ITERS = 200000;                 // ~ tens of us of work

    // baseline: decode alone on the whole GPU
    std::vector<double> ex;
    for (int r=0;r<20;++r) {
      cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
      cudaEventRecord(a); k_decode<<<16,128>>>(d_sink, DEC_ITERS); cudaEventRecord(b);
      cudaDeviceSynchronize(); float ms=0; cudaEventElapsedTime(&ms,a,b);
      ex.push_back(ms*1000.0);
      cudaEventDestroy(a); cudaEventDestroy(b);
    }
    double excl = pct(ex,0.5);
    printf("decode alone, whole GPU: p50 = %.2f us\n", excl);

    CUdevResource split[32]; unsigned int ngroups=32; CUdevResource rem;
    int want = nsm/4;   // see G2: nsm/2 collapses to a single group
    if (cuDevSmResourceSplitByCount(split,&ngroups,&full,&rem,0,want)==CUDA_SUCCESS && ngroups>=2) {
      CUgreenCtx g0,g1; CUstream s0,s1; CUdevResourceDesc d0,d1;
      if (cuDevResourceGenerateDesc(&d0,&split[0],1)==CUDA_SUCCESS &&
          cuDevResourceGenerateDesc(&d1,&split[1],1)==CUDA_SUCCESS &&
          cuGreenCtxCreate(&g0,d0,dev,CU_GREEN_CTX_DEFAULT_STREAM)==CUDA_SUCCESS &&
          cuGreenCtxCreate(&g1,d1,dev,CU_GREEN_CTX_DEFAULT_STREAM)==CUDA_SUCCESS &&
          cuGreenCtxStreamCreate(&s0,g0,CU_STREAM_NON_BLOCKING,0)==CUDA_SUCCESS &&
          cuGreenCtxStreamCreate(&s1,g1,CU_STREAM_NON_BLOCKING,0)==CUDA_SUCCESS) {

        // decode alone but confined to its half -- isolates "smaller partition" from "contention"
        std::vector<double> half_alone;
        for (int r=0;r<20;++r) {
          cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
          cudaEventRecord(a,(cudaStream_t)s0);
          k_decode<<<16,128,0,(cudaStream_t)s0>>>(d_sink, DEC_ITERS);
          cudaEventRecord(b,(cudaStream_t)s0);
          cudaEventSynchronize(b); float ms=0; cudaEventElapsedTime(&ms,a,b);
          half_alone.push_back(ms*1000.0);
          cudaEventDestroy(a); cudaEventDestroy(b);
        }
        printf("decode in its half, other half IDLE:  p50 = %.2f us (%.2fx)\n",
               pct(half_alone,0.5), pct(half_alone,0.5)/excl);

        // now with the other half saturated by a long prefill
        std::vector<double> contended;
        for (int r=0;r<20;++r) {
          k_prefill<<<split[1].sm.smCount*4,128,0,(cudaStream_t)s1>>>(d_sink, 3000000ULL); // 3ms
          usleep(300);
          cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
          cudaEventRecord(a,(cudaStream_t)s0);
          k_decode<<<16,128,0,(cudaStream_t)s0>>>(d_sink, DEC_ITERS);
          cudaEventRecord(b,(cudaStream_t)s0);
          cudaEventSynchronize(b); float ms=0; cudaEventElapsedTime(&ms,a,b);
          contended.push_back(ms*1000.0);
          cudaEventDestroy(a); cudaEventDestroy(b);
          cudaStreamSynchronize((cudaStream_t)s1);
        }
        printf("decode in its half, other half BUSY:  p50 = %.2f us p90 = %.2f (%.2fx exclusive)\n",
               pct(contended,0.5), pct(contended,0.9), pct(contended,0.5)/excl);
        printf("=> isolation quality: %.2fx vs its own idle-half baseline\n",
               pct(contended,0.5)/pct(half_alone,0.5));

        // ------------------------------------------------------------ G4: cost to RESPLIT
        printf("\n=== G4: cost to CHANGE the split (what a per-layer load shift needs) ===\n");
        std::vector<double> respl;
        for (int r=0;r<10;++r) {
          cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
          int want = (r%2) ? nsm/4 : nsm/2;
          CUdevResource sp[8]; unsigned int ng=8; CUdevResource rm;
          CUdevResourceDesc dd; CUgreenCtx gg; CUstream ss;
          cudaEventRecord(a);
          cuDevSmResourceSplitByCount(sp,&ng,&full,&rm,0,want);
          cuDevResourceGenerateDesc(&dd,&sp[0],1);
          cuGreenCtxCreate(&gg,dd,dev,CU_GREEN_CTX_DEFAULT_STREAM);
          cuGreenCtxStreamCreate(&ss,gg,CU_STREAM_NON_BLOCKING,0);
          cudaEventRecord(b);
          cudaEventSynchronize(b); float ms=0; cudaEventElapsedTime(&ms,a,b);
          respl.push_back(ms*1000.0);
          cuStreamDestroy(ss); cuGreenCtxDestroy(gg);
          cudaEventDestroy(a); cudaEventDestroy(b);
        }
        printf("split+create+stream: p50 = %.2f us  p90 = %.2f us  max = %.2f us\n",
               pct(respl,0.5), pct(respl,0.9), pct(respl,1.0));
        printf("compare: APK preemption NOTICE = 1.7-4.3 us, real NVFP4 tile = 26-79 us\n");
        printf("=> changing a green-context split costs %.1fx an APK preemption\n",
               pct(respl,0.5)/3.0);
      } else {
        printf("green ctx creation failed for G3/G4\n");
      }
    }
  }
  printf("\n# done\n");
  return 0;
}
