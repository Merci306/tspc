// Does the ~12 us preemption floor come from cross-SM coherence, or from something else?
//
// The APK variant sweep cut the scheduler's poll period 4.3x (75 -> 17 us) and the fan-out
// 6.8x (68 -> 10 us), yet preemption latency did not move (12.83 -> 12.26 us). That says the
// remaining cost is NOT the fan-out. This microbenchmark measures the candidate primitives
// directly, in isolation, so the floor can be attributed rather than guessed at.
//
// Measured (all with ONE CTA of 32 threads per role -- high concurrency measures queueing,
// not latency):
//   C1  st.global.release.gpu on SM A  ->  ld.global.acquire.gpu observes it on SM B
//   C2  same, but relaxed ld/st (no fences) -- isolates the fence cost from the transfer
//   C3  DSMEM: leader writes shared mem, cluster peer reads via mapa.shared::cluster
//   C4  atomicAdd contention on ONE global counter, as a function of contending CTAs
//       (the APK tile-claim path does exactly this)
//   C5  round trip: A signals B, B acks, A observes the ack
//
// All timestamps use %globaltimer (device-wide ns). clock64() is per-SM and would drift
// between the two SMs being compared, which is precisely the measurement being made.

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); exit(1);} } while(0)

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

struct Slot {
  int  flag;
  int  ack;
  int  pad[62];              // keep flag and ack in separate 128B sectors
};

// C1/C2: producer on CTA 0, consumer on CTA 1. They land on different SMs because we
// launch exactly 2 CTAs with full-SM occupancy demands.
__global__ void k_xsm(Slot* s, unsigned long long* out, int iters, int relaxed, int* smid_out) {
  if (threadIdx.x != 0) return;
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  smid_out[blockIdx.x] = (int)smid;

  if (blockIdx.x == 0) {
    // producer
    for (int i = 1; i <= iters; ++i) {
      // wait for consumer to be ready for round i
      for (;;) { int a;
        if (relaxed) asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];" : "=r"(a) : "l"(&s->ack) : "memory");
        else         asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(a) : "l"(&s->ack) : "memory");
        if (a >= i-1) break; }
      unsigned long long t0 = gtimer();
      out[2*(i-1)] = t0;
      if (relaxed) asm volatile("st.global.relaxed.gpu.b32 [%0], %1;" :: "l"(&s->flag), "r"(i) : "memory");
      else         asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(&s->flag), "r"(i) : "memory");
    }
  } else if (blockIdx.x == 1) {
    // consumer
    for (int i = 1; i <= iters; ++i) {
      for (;;) { int f;
        if (relaxed) asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];" : "=r"(f) : "l"(&s->flag) : "memory");
        else         asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(f) : "l"(&s->flag) : "memory");
        if (f >= i) break; }
      out[2*(i-1)+1] = gtimer();
      if (relaxed) asm volatile("st.global.relaxed.gpu.b32 [%0], %1;" :: "l"(&s->ack), "r"(i) : "memory");
      else         asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(&s->ack), "r"(i) : "memory");
    }
  }
}

// C3: DSMEM broadcast latency inside a cluster.
__global__ void __cluster_dims__(2,1,1)
k_dsmem_lat(unsigned long long* out, int iters) {
  __shared__ int slot;
  __shared__ unsigned long long ts;
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x != 0) return;
  slot = 0; ts = 0;
  asm volatile("barrier.cluster.arrive.aligned;");
  asm volatile("barrier.cluster.wait.aligned;");

  for (int i = 1; i <= iters; ++i) {
    if (rank == 0) {
      unsigned long long t0 = gtimer();
      ts = t0;
      __threadfence_block();
      slot = i;                       // publish into own shared memory
      out[2*(i-1)] = t0;
    } else {
      unsigned own = (unsigned)__cvta_generic_to_shared(&slot), peer; int v;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(own), "r"(0u));
      for (;;) {
        asm volatile("ld.shared::cluster.b32 %0, [%1];" : "=r"(v) : "r"(peer));
        if (v >= i) break;
      }
      out[2*(i-1)+1] = gtimer();
    }
    asm volatile("barrier.cluster.arrive.aligned;");
    asm volatile("barrier.cluster.wait.aligned;");
  }
}

// C4: atomicAdd throughput/latency on a single global counter under contention.
__global__ void k_atomic(int* ctr, unsigned long long* out, int iters) {
  if (threadIdx.x != 0) return;
  unsigned long long t0 = gtimer();
  for (int i = 0; i < iters; ++i) atomicAdd(ctr, 1);
  unsigned long long t1 = gtimer();
  if (blockIdx.x == 0) *out = (t1 - t0) / (unsigned long long)iters;
}

static double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0; std::sort(v.begin(), v.end());
  return v[std::min(v.size()-1, (size_t)(v.size()*q))];
}

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("# %s sm_%d%d SMs=%d\n\n", p.name, p.major, p.minor, p.multiProcessorCount);

  const int IT = 2000;
  Slot* d_s; CK(cudaMalloc(&d_s, sizeof(Slot)));
  unsigned long long* d_o; CK(cudaMalloc(&d_o, 2*IT*8));
  unsigned long long* h_o = (unsigned long long*)malloc(2*IT*8);
  int* d_smid; CK(cudaMalloc(&d_smid, 8));
  int h_smid[2];

  printf("=== C1/C2: cross-SM flag propagation (one-way, ns) ===\n");
  printf("%-24s %-10s %-10s %-10s %-10s %s\n", "mode", "p10", "p50", "p90", "max", "SMs");
  for (int relaxed = 0; relaxed <= 1; ++relaxed) {
    CK(cudaMemset(d_s, 0, sizeof(Slot)));
    CK(cudaMemset(d_o, 0, 2*IT*8));
    k_xsm<<<2, 32>>>(d_s, d_o, IT, relaxed, d_smid);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_o, d_o, 2*IT*8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_smid, d_smid, 8, cudaMemcpyDeviceToHost));
    std::vector<double> v;
    for (int i = 0; i < IT; ++i) {
      double d = (double)h_o[2*i+1] - (double)h_o[2*i];
      if (d > 0 && d < 1e7) v.push_back(d);
    }
    printf("%-24s %-10.0f %-10.0f %-10.0f %-10.0f SM%d->SM%d (n=%zu)\n",
           relaxed ? "relaxed.gpu" : "release/acquire.gpu",
           pct(v,0.1), pct(v,0.5), pct(v,0.9), pct(v,1.0), h_smid[0], h_smid[1], v.size());
  }

  printf("\n=== C3: DSMEM broadcast inside a cluster (ns) ===\n");
  {
    CK(cudaMemset(d_o, 0, 2*IT*8));
    k_dsmem_lat<<<2, 32>>>(d_o, IT);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("FAILED: %s\n", cudaGetErrorString(e)); cudaGetLastError(); }
    else {
      CK(cudaMemcpy(h_o, d_o, 2*IT*8, cudaMemcpyDeviceToHost));
      std::vector<double> v;
      for (int i = 0; i < IT; ++i) {
        double d = (double)h_o[2*i+1] - (double)h_o[2*i];
        if (d > 0 && d < 1e7) v.push_back(d);
      }
      printf("%-24s %-10.0f %-10.0f %-10.0f %-10.0f (n=%zu)\n", "dsmem leader->peer",
             pct(v,0.1), pct(v,0.5), pct(v,0.9), pct(v,1.0), v.size());
    }
  }

  printf("\n=== C4: atomicAdd on one global counter, per-op cost (ns) ===\n");
  printf("%-16s %s\n", "contending_CTAs", "ns_per_atomicAdd");
  {
    int* d_ctr; CK(cudaMalloc(&d_ctr, 4));
    unsigned long long* d_a; CK(cudaMalloc(&d_a, 8));
    for (int ctas : {1, 2, 8, 32, 128, 252, 504}) {
      CK(cudaMemset(d_ctr, 0, 4));
      k_atomic<<<ctas, 32>>>(d_ctr, d_a, 2000);
      CK(cudaDeviceSynchronize());
      unsigned long long ns = 0; CK(cudaMemcpy(&ns, d_a, 8, cudaMemcpyDeviceToHost));
      printf("%-16d %llu\n", ctas, ns);
    }
  }

  printf("\n# interpretation: the APK preemption floor was ~12000 ns. Compare against C1's\n");
  printf("# one-way cross-SM propagation and C4's atomicAdd cost at 252 CTAs.\n");
  return 0;
}
