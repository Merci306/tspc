// APK feasibility probe 1: capability matrix for the ExpertPlex adaptive-persistent-kernel protocol.
// Pure PTX for cluster/DSMEM/TMA -- deliberately avoids <cooperative_groups.h>, which breaks
// nvcc 13.2 stub generation ("'::cuda' has not been declared") on this toolchain.
// All geometry queried at runtime so the same source builds for sm_120 / sm_110 / sm_87 / sm_86.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); return 1;} } while(0)
#define CKW(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ printf("  (warn) %s -> %s\n",#x,cudaGetErrorString(e)); cudaGetLastError(); } } while(0)

#define HAS_CLUSTER (__CUDA_ARCH__ >= 900)

static void attr(const char* name, cudaDeviceAttr a, int dev) {
  int v = -1;
  cudaError_t e = cudaDeviceGetAttribute(&v, a, dev);
  if (e != cudaSuccess) { printf("ATTR %-38s = <unsupported:%s>\n", name, cudaGetErrorName(e)); cudaGetLastError(); }
  else                  { printf("ATTR %-38s = %d\n", name, v); }
}

// ---------------------------------------------------------------- P2 cluster + DSMEM
__global__ void __cluster_dims__(2,1,1) k_dsmem(int* out) {
#if HAS_CLUSTER
  __shared__ int slot;
  unsigned rank, nrank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(nrank));
  if (threadIdx.x == 0) slot = 0xA000 + rank;
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
  if (rank == 0 && threadIdx.x == 0) {
    unsigned own = (unsigned)__cvta_generic_to_shared(&slot), peer, v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(own), "r"(1u));
    asm volatile("ld.shared::cluster.b32 %0, [%1];" : "=r"(v) : "r"(peer));
    out[0] = (int)v; out[1] = slot; out[2] = (int)nrank;
  }
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
#else
  if (blockIdx.x==0 && threadIdx.x==0) { out[0]=-1; out[1]=-1; out[2]=-1; }
#endif
}

__global__ void k_clusterN(int* hits) {
#if HAS_CLUSTER
  unsigned nrank; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(nrank));
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
  if (threadIdx.x == 0) atomicAdd(hits, (int)nrank);
#endif
}

// ---------------------------------------------------------------- P3 TMA
// (a) 1-D bulk global->shared with mbarrier completion.
__global__ void k_tma_bulk(const int* src, int* dst, int nbytes) {
#if HAS_CLUSTER
  extern __shared__ __align__(16) char smem[];
  __shared__ __align__(8) uint64_t bar;
  unsigned sbar = (unsigned)__cvta_generic_to_shared(&bar);
  unsigned sbuf = (unsigned)__cvta_generic_to_shared(smem);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sbuf), "l"(src), "r"(nbytes), "r"(sbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"(nbytes));
    unsigned done = 0;
    while (!done) asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                               : "=r"(done) : "r"(sbar));
  }
  __syncthreads();
  int n = nbytes / 4;
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = ((int*)smem)[i];
#else
  if (threadIdx.x == 0) dst[0] = -1;
#endif
}

// (c) TMA multicast: one issuing CTA fills the shared buffer of ALL CTAs in the cluster.
__global__ void __cluster_dims__(2,1,1) k_tma_mcast(const int* src, int* dst, int nbytes) {
#if HAS_CLUSTER
  extern __shared__ __align__(16) char smem[];
  __shared__ __align__(8) uint64_t bar;
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  unsigned sbar = (unsigned)__cvta_generic_to_shared(&bar);
  unsigned sbuf = (unsigned)__cvta_generic_to_shared(smem);
  int n = nbytes / 4;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ((int*)smem)[i] = 0;   // poison
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sbar));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
  if (rank == 0 && threadIdx.x == 0) {
    // multicast mask covers both CTAs of the cluster
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                 " [%0], [%1], %2, [%3], %4;"
                 :: "r"(sbuf), "l"(src), "r"(nbytes), "r"(sbar), "h"((unsigned short)0x3) : "memory");
  }
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sbar), "r"(nbytes));
    unsigned done = 0;
    while (!done) asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                               : "=r"(done) : "r"(sbar));
  }
  __syncthreads();
  // each CTA writes what IT received into its own slice -- both must have the data
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[rank * n + i] = ((int*)smem)[i];
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");
#else
  if (threadIdx.x == 0) dst[0] = -1;
#endif
}

// ---------------------------------------------------------------- P4 persistent kernel
__global__ void k_resident(int* arrived, int* smid_of_block, int expect, long long budget) {
  if (threadIdx.x == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smid_of_block[blockIdx.x] = (int)smid;
    atomicAdd(arrived, 1);
    long long t0 = clock64();
    while (*(volatile int*)arrived < expect) { if (clock64() - t0 > budget) break; __nanosleep(200); }
  }
}

// PP word: kernel spins on host-pinned zero-copy memory. This is the paper's system-scope signal.
__global__ void k_host_flag(int* pp, long long* obs, int nsig, long long budget, int fill_grid) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    if (fill_grid) { long long t0 = clock64(); while (clock64() - t0 < budget) __nanosleep(2000); }
    return;
  }
  for (int s = 1; s <= nsig; ++s) {
    long long t0 = clock64();
    int v = 0;
    for (;;) {
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(v) : "l"(pp) : "memory");
      if (v >= s) break;
      if (clock64() - t0 > budget) { obs[s-1] = -1; return; }
    }
    obs[s-1] = clock64() - t0;
  }
}

__global__ void k_long(long long cycles, int* sink) {
  long long t0 = clock64(); int acc = (int)threadIdx.x;
  while (clock64() - t0 < cycles) acc = acc * 1664525 + 1013904223;
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = acc;
}

// ---------------------------------------------------------------- P5 mbarrier
__global__ void k_mbarrier(int* ok) {
  __shared__ __align__(8) uint64_t bar;
  __shared__ int payload;
  unsigned sbar = (unsigned)__cvta_generic_to_shared(&bar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sbar), "r"(blockDim.x));
    payload = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) payload = 0xB0B;                  // "decision" from pipeline warp 0
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sbar) : "memory");
  unsigned done = 0;
  while (!done) asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                             : "=r"(done) : "r"(sbar));
  if (threadIdx.x == blockDim.x - 1) *ok = payload;       // last warp must observe it
}

int main() {
  int dev = 0; CK(cudaSetDevice(dev));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
  int drv=0, rt=0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
  int cmode=-1; cudaDeviceGetAttribute(&cmode, cudaDevAttrComputeMode, dev); cudaGetLastError();
  printf("=== DEVICE ===\n%s  sm_%d%d  SMs=%d  driver=%d runtime=%d\n",
         p.name, p.major, p.minor, p.multiProcessorCount, drv, rt);
  printf("integrated=%d computeMode=%d L2=%.1fMB smemPerSM=%zuKB\n\n",
         p.integrated, cmode, p.l2CacheSize/1048576.0, p.sharedMemPerMultiprocessor/1024);

  printf("=== P1 ATTRIBUTES ===\n");
  attr("ClusterLaunch",                    cudaDevAttrClusterLaunch, dev);
  attr("MaxBlocksPerMultiprocessor",       cudaDevAttrMaxBlocksPerMultiprocessor, dev);
  attr("MaxThreadsPerMultiProcessor",      cudaDevAttrMaxThreadsPerMultiProcessor, dev);
  attr("MaxSharedMemoryPerMultiprocessor", cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  attr("MaxSharedMemoryPerBlockOptin",     cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  attr("CooperativeLaunch",                cudaDevAttrCooperativeLaunch, dev);
  attr("StreamPrioritiesSupported",        cudaDevAttrStreamPrioritiesSupported, dev);
  attr("UnifiedAddressing",                cudaDevAttrUnifiedAddressing, dev);
  attr("CanMapHostMemory",                 cudaDevAttrCanMapHostMemory, dev);
  attr("HostNativeAtomicSupported",        cudaDevAttrHostNativeAtomicSupported, dev);
  attr("ConcurrentManagedAccess",          cudaDevAttrConcurrentManagedAccess, dev);
  attr("AsyncEngineCount",                 cudaDevAttrAsyncEngineCount, dev);
  attr("MaxPersistingL2CacheSize",         cudaDevAttrMaxPersistingL2CacheSize, dev);
  attr("MemoryPoolsSupported",             cudaDevAttrMemoryPoolsSupported, dev);
  int lo=0, hi=0; CKW(cudaDeviceGetStreamPriorityRange(&lo,&hi));
  printf("ATTR %-38s = least=%d greatest=%d (%d levels)\n\n", "StreamPriorityRange", lo, hi, lo-hi+1);

  // ---------------- P2
  printf("=== P2 CLUSTER + DSMEM ===\n");
  int* d_out; CK(cudaMalloc(&d_out, 16)); CK(cudaMemset(d_out, 0, 16));
  k_dsmem<<<2,128>>>(d_out);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CHECK cluster_dsmem: FAIL %s\n", cudaGetErrorString(e)); cudaGetLastError(); }
  else { int h[4]; CK(cudaMemcpy(h,d_out,16,cudaMemcpyDeviceToHost));
    if (h[0]==-1) printf("CHECK cluster_dsmem: FAIL arch has no clusters (compiled __CUDA_ARCH__<900)\n");
    else printf("CHECK cluster_dsmem: %s peer=0x%X own=0x%X nrank=%d\n",
                (h[0]==0xA001&&h[1]==0xA000)?"PASS":"FAIL", h[0], h[1], h[2]); }

  int* d_hits; CK(cudaMalloc(&d_hits, 4));
  printf("  cluster-size sweep:\n");
  for (int cs=2; cs<=16; cs*=2) {
    CK(cudaMemset(d_hits,0,4));
    if (cs > 8) CKW(cudaFuncSetAttribute((void*)k_clusterN, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cudaLaunchAttribute la[1]; la[0].id = cudaLaunchAttributeClusterDimension;
    la[0].val.clusterDim.x=cs; la[0].val.clusterDim.y=1; la[0].val.clusterDim.z=1;
    cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(cs,1,1); cfg.blockDim=dim3(128,1,1);
    cfg.attrs=la; cfg.numAttrs=1; cfg.stream=0;
    cudaError_t le = cudaLaunchKernelEx(&cfg, k_clusterN, d_hits);
    cudaError_t se = cudaDeviceSynchronize();
    int h=0; cudaMemcpy(&h,d_hits,4,cudaMemcpyDeviceToHost);
    printf("    cs=%-3d launch=%-20s sync=%-20s sum_nrank=%d %s\n", cs,
           cudaGetErrorName(le), cudaGetErrorName(se), h, (h==cs*cs)?"OK":"");
    cudaGetLastError();
  }
  { int maxCS=0; cudaLaunchConfig_t occfg={};
    occfg.gridDim=dim3(p.multiProcessorCount,1,1); occfg.blockDim=dim3(128,1,1);
    occfg.dynamicSmemBytes=0; occfg.stream=0; occfg.attrs=nullptr; occfg.numAttrs=0;
    cudaError_t oe = cudaOccupancyMaxPotentialClusterSize(&maxCS,(void*)k_clusterN,&occfg);
    if (oe==cudaSuccess) printf("  cudaOccupancyMaxPotentialClusterSize=%d\n", maxCS);
    else { printf("  cudaOccupancyMaxPotentialClusterSize=<%s>\n", cudaGetErrorName(oe)); cudaGetLastError(); } }

  // ---------------- P3 TMA
  printf("\n=== P3 TMA ===\n");
  const int NB = 4096;                       // bytes, 16B-aligned
  int n = NB/4;
  int* h_src = (int*)malloc(NB); for (int i=0;i<n;++i) h_src[i]=0x1000+i;
  int *d_src, *d_dst;
  CK(cudaMalloc(&d_src,NB)); CK(cudaMalloc(&d_dst,2*NB));
  CK(cudaMemcpy(d_src,h_src,NB,cudaMemcpyHostToDevice));
  CK(cudaMemset(d_dst,0,2*NB));
  k_tma_bulk<<<1,256,NB>>>(d_src,d_dst,NB);
  e = cudaDeviceSynchronize();
  { int* h=(int*)malloc(NB); cudaMemcpy(h,d_dst,NB,cudaMemcpyDeviceToHost);
    int bad=0; for(int i=0;i<n;++i) if(h[i]!=h_src[i]) bad++;
    printf("CHECK tma_bulk_1d: %s mismatches=%d/%d exec=%s\n",
           (bad==0&&e==cudaSuccess)?"PASS":"FAIL", bad, n, cudaGetErrorString(e)); free(h); }
  cudaGetLastError();

  CK(cudaMemset(d_dst,0,2*NB));
  k_tma_mcast<<<2,256,NB>>>(d_src,d_dst,NB);
  e = cudaDeviceSynchronize();
  { int* h=(int*)malloc(2*NB); cudaMemcpy(h,d_dst,2*NB,cudaMemcpyDeviceToHost);
    int bad0=0,bad1=0; for(int i=0;i<n;++i){ if(h[i]!=h_src[i]) bad0++; if(h[n+i]!=h_src[i]) bad1++; }
    printf("CHECK tma_multicast: %s cta0_bad=%d cta1_bad=%d (both must be 0) exec=%s\n",
           (bad0==0&&bad1==0&&e==cudaSuccess)?"PASS":"FAIL", bad0, bad1, cudaGetErrorString(e)); free(h); }
  cudaGetLastError();

  // ---------------- clock calibration
  printf("\n=== CLOCK CALIBRATION ===\n");
  int rep=-1; cudaDeviceGetAttribute(&rep,cudaDevAttrClockRate,dev); cudaGetLastError();
  int* d_sink; CK(cudaMalloc(&d_sink,4));
  cudaEvent_t ev0,ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
  k_long<<<1,128>>>(50000000LL,d_sink); CK(cudaDeviceSynchronize());
  double ghz=0;
  for (int t=0;t<3;++t) {
    long long target=200000000LL;
    CK(cudaEventRecord(ev0)); k_long<<<1,128>>>(target,d_sink); CK(cudaEventRecord(ev1));
    CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,ev0,ev1));
    double g=(double)target/(ms*1e6);
    printf("  trial%d: %.4f GHz (%.3f ms)\n", t, g, ms);
    if (t==2) ghz=g;
  }
  printf("reported=%d KHz (%.3f GHz)  USING=%.4f GHz\n", rep, rep/1e6, ghz);

  // ---------------- P4
  printf("\n=== P4 PERSISTENT KERNEL ===\n");
  int occ=0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,(void*)k_resident,128,0));
  int grid=occ*p.multiProcessorCount;
  printf("occ(128thr)=%d blocks/SM -> full-residency grid=%d CTAs\n", occ, grid);
  int *d_arr,*d_smid; CK(cudaMalloc(&d_arr,4)); CK(cudaMalloc(&d_smid,grid*4)); CK(cudaMemset(d_arr,0,4));
  long long budget=(long long)(ghz*1e9*2.0);
  k_resident<<<grid,128>>>(d_arr,d_smid,grid,budget);
  e=cudaDeviceSynchronize();
  int arrived=0; CK(cudaMemcpy(&arrived,d_arr,4,cudaMemcpyDeviceToHost));
  int* h_smid=(int*)malloc(grid*4); CK(cudaMemcpy(h_smid,d_smid,grid*4,cudaMemcpyDeviceToHost));
  { char* seen=(char*)calloc(4096,1); int nsm=0;
    for(int i=0;i<grid;++i) if(h_smid[i]>=0&&h_smid[i]<4096&&!seen[h_smid[i]]){seen[h_smid[i]]=1;nsm++;}
    printf("CHECK full_residency: %s arrived=%d/%d distinct_SMs=%d exec=%s\n",
           (arrived==grid&&e==cudaSuccess)?"PASS":"FAIL", arrived, grid, nsm, cudaGetErrorString(e));
    free(seen); }
  cudaGetLastError();

  const int NSIG=500;
  int *h_pp=nullptr, *d_pp=nullptr;
  CK(cudaHostAlloc((void**)&h_pp,4,cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&d_pp,(void*)h_pp,0));
  *h_pp=0;
  long long* d_obs; CK(cudaMalloc(&d_obs,NSIG*8));
  long long* h_obs=(long long*)malloc(NSIG*8);
  cudaStream_t st; CK(cudaStreamCreate(&st));
  long long fb=(long long)(ghz*1e9*10.0);
  // full grid resident, mimicking a real persistent kernel
  k_host_flag<<<grid,128,0,st>>>(d_pp,d_obs,NSIG,fb,1);
  for (int s=1;s<=NSIG;++s) {
    volatile long long sp=0; for(int i=0;i<50000;++i) sp+=i;
    __atomic_store_n(h_pp, s, __ATOMIC_RELEASE);
  }
  e=cudaStreamSynchronize(st);
  CK(cudaMemcpy(h_obs,d_obs,NSIG*8,cudaMemcpyDeviceToHost));
  { int to=0; double sum=0; long long mn=1LL<<60, mx=0;
    for(int i=0;i<NSIG;++i){ if(h_obs[i]<0){to++;continue;} sum+=h_obs[i];
      if(h_obs[i]<mn)mn=h_obs[i]; if(h_obs[i]>mx)mx=h_obs[i]; }
    int ok=NSIG-to;
    printf("CHECK host_flag_visible: %s observed=%d/%d\n", (to==0&&e==cudaSuccess)?"PASS":"FAIL", ok, NSIG);
    if (ok) printf("  spin-to-observe cycles: mean=%.0f min=%lld max=%lld (%.2f us mean @%.3fGHz)\n",
                   sum/ok, mn, mx, (sum/ok)/(ghz*1000.0), ghz);
    printf("  exec=%s\n", cudaGetErrorString(e)); }
  cudaGetLastError();

  printf("  3-second kernel (watchdog/TDR test)... "); fflush(stdout);
  k_long<<<p.multiProcessorCount,256>>>((long long)(ghz*1e9*3.0),d_sink);
  e=cudaDeviceSynchronize();
  printf("%s (%s)\n", e==cudaSuccess?"PASS":"FAIL", cudaGetErrorString(e));
  cudaGetLastError();

  { cudaGraph_t g; cudaGraphExec_t ge; cudaStream_t cs; CK(cudaStreamCreate(&cs));
    bool ok=true;
    if (cudaStreamBeginCapture(cs,cudaStreamCaptureModeGlobal)!=cudaSuccess) ok=false;
    k_long<<<p.multiProcessorCount,256,0,cs>>>((long long)(ghz*1e6),d_sink);
    if (cudaStreamEndCapture(cs,&g)!=cudaSuccess) ok=false;
    if (ok && cudaGraphInstantiate(&ge,g,nullptr,nullptr,0)!=cudaSuccess) ok=false;
    if (ok) { for(int i=0;i<5;++i) cudaGraphLaunch(ge,cs); if(cudaStreamSynchronize(cs)!=cudaSuccess) ok=false; }
    printf("CHECK cuda_graph_replay: %s (%s)\n", ok?"PASS":"FAIL", cudaGetErrorString(cudaGetLastError())); }

  // ---------------- P5
  printf("\n=== P5 MBARRIER ===\n");
  int* d_ok; CK(cudaMalloc(&d_ok,4)); CK(cudaMemset(d_ok,0,4));
  k_mbarrier<<<1,256>>>(d_ok);
  e=cudaDeviceSynchronize();
  int hok=0; cudaMemcpy(&hok,d_ok,4,cudaMemcpyDeviceToHost);
  printf("CHECK mbarrier_intra_cta: %s payload=0x%X exec=%s\n",
         (hok==0xB0B&&e==cudaSuccess)?"PASS":"FAIL", hok, cudaGetErrorString(e));
  cudaGetLastError();
  printf("\n=== END sm_%d%d ===\n", p.major, p.minor);
  return 0;
}
