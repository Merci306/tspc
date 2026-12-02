// ExpertPlex Adaptive Persistent Kernel (APK) -- minimal faithful prototype for sm_120.
//
// Reproduces, from arXiv 2607.18002 section 4:
//   * ONE long-lived persistent kernel owning the GPU, serving TWO phases (long
//     "prefill" ops, short latency-critical "decode" ops) from two queues.
//   * TILE-granularity scheduling: a tile is the smallest independently completable
//     unit; a CTA switches phase only at a tile boundary. No checkpoint/restore.
//   * The paper's two-level flag fan-out:
//       host writes system-scope PP -> CTA 0 (alone) polls it -> CTA 0 writes one
//       device-scope word p_i per CLUSTER -> each cluster leader reads only its own
//       p_i -> leader broadcasts via DSMEM so all CTAs joined by TMA multicast stay
//       on the same operation.
//   * Bounded preemption = one tile time + one cluster check epoch.
//
// NOT reproduced: real GEMM math (sm_120 has no wgmma), MoE routing, and all of
// section 5 (network). Tile work is a synthetic FMA chain with a duration knob,
// because what is under test is the SCHEDULING protocol's cost.
//
// Measurement notes (these matter):
//   - Cross-SM timestamps use %globaltimer (device-wide ns), NOT clock64(), which is
//     a per-SM counter and drifts between SMs.
//   - Loop exit is decided by CTA 0 and propagated through the same p_i path, so every
//     CTA leaves the cluster barrier uniformly. A divergent break deadlocks the cluster.
//   - Host observes progress through host-mapped readiness words with system-scope
//     release stores; a cudaMemcpy on the legacy stream would serialise against the
//     persistent kernel and deadlock.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  printf("CUDA_FAIL %s:%d %s -> %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e)); exit(1);} } while(0)

#define CLUSTER_SZ    2
#define THREADS     128
#define PH_PREFILL    0
#define PH_DECODE     1
#define PH_STOP      -1

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

// Host-mapped control block: host writes, kernel reads (system scope).
struct Ctl {
  int pp;              // preemption signal
  int stop;
  int decode_seq;      // bumped by host to submit a decode op
  int decode_tiles;
  int prefill_tiles;
  int tile_work;
  int decode_budget;   // q, in clusters
};

// Host-mapped readiness block: kernel writes (system scope), host reads.
struct Rdy {
  int  epoch;               // decode op currently/last served
  int  decode_done;         // tiles retired for that op
  unsigned long long t_observe;  // globaltimer when CTA0 observed the new op
  unsigned long long t_retire;   // globaltimer when its last tile retired
  unsigned long long t_first;    // globaltimer when the FIRST decode tile started
  int  prefill_done;
  int  alive;
  // decomposition of the preemption path (all in ns, from the same globaltimer):
  unsigned long long t_fanout;   // CTA0 finished writing all p_i words
  unsigned long long ep_last;    // duration of CTA0's most recent poll round
  unsigned long long ep_max;     // worst poll-round duration seen since the last op
};

// Device-only hot state.
struct Dev {
  int p[2048];          // per-cluster phase words
  int decode_claim;
  int decode_done;
  int prefill_claim;
  int prefill_done;
  unsigned long long t_first;
  int first_flag;
  int sink;
};

__device__ __forceinline__ int do_tile(int seed, int iters) {
  int a = seed;
  #pragma unroll 8
  for (int i = 0; i < iters; ++i) a = a * 1664525 + 1013904223;
  return a;
}

// ---------------------------------------------------------------- APK
__global__ void __cluster_dims__(CLUSTER_SZ,1,1)
apk(Ctl* ctl, Rdy* rdy, Dev* dv, unsigned long long deadline_ns) {
  __shared__ int s_phase, s_tile;
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));

  const int  cluster_id = blockIdx.x / CLUSTER_SZ;
  const bool is_cta0    = (blockIdx.x == 0);
  const bool is_leader  = (rank == 0);
  int last_seq = 0;
  unsigned long long round_t0 = 0, ep_max = 0;

  if (is_cta0 && threadIdx.x == 0) {
    asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->alive), "r"(1) : "memory");
  }

  for (;;) {
    // ---- (1) CTA 0 alone pays the system-scope tax, then fans out device-scope words.
    // Instrumented so we can decompose the preemption path into:
    //   check epoch (how often CTA0 gets back here) | fan-out cost | cluster pickup | tile drain
    if (is_cta0 && threadIdx.x == 0) {
      unsigned long long t_poll = gtimer();
      if (round_t0) {
        unsigned long long ep = t_poll - round_t0;
        if (ep > ep_max) ep_max = ep;
        asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->ep_last), "l"(ep) : "memory");
      }
      round_t0 = t_poll;

      int stop, pp, dseq;
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(stop) : "l"(&ctl->stop) : "memory");
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(pp)   : "l"(&ctl->pp)   : "memory");
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(dseq) : "l"(&ctl->decode_seq) : "memory");

      if (dseq != last_seq) {                       // a new decode op was submitted
        last_seq = dseq;
        unsigned long long t = gtimer();
        dv->decode_claim = 0; dv->decode_done = 0;
        dv->first_flag = 0;   dv->t_first = 0;
        ep_max = 0;
        __threadfence();
        asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_observe), "l"(t) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->decode_done), "r"(0) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->epoch), "r"(dseq) : "memory");
      }

      bool expired = (gtimer() > deadline_ns);
      int nclusters = gridDim.x / CLUSTER_SZ;
      int q = pp ? ctl->decode_budget : 0;
      for (int c = 0; c < nclusters; ++c) {
        int ph = (stop || expired) ? PH_STOP : ((c < q) ? PH_DECODE : PH_PREFILL);
        asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(&dv->p[c]), "r"(ph) : "memory");
      }
      unsigned long long t_fo = gtimer();
      asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_fanout), "l"(t_fo) : "memory");
      asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->ep_max), "l"(ep_max) : "memory");
    }

    // ---- (2) cluster leader reads ONLY its own p_i, then DSMEM-broadcasts the decision.
    if (is_leader && threadIdx.x == 0) {
      int ph;
      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(ph) : "l"(&dv->p[cluster_id]) : "memory");
      s_phase = ph;
    }
    // NOTE: do NOT add a per-leader deadline check here. Tried it; it breaks the cluster.
    // The leader evaluating `gtimer() > deadline` itself makes the exit round differ between
    // clusters, and worse, once a leader breaks out of the loop it never issues another
    // barrier.cluster.arrive -- so its own rank-1 peer waits at the barrier forever and the
    // launch dies with "unspecified launch failure" (reproduced 3/3 on Thor).
    // The only safe exit is the one CTA 0 broadcasts through p[], which reaches every
    // cluster in the SAME round. The kernel's liveness therefore depends on CTA 0, by design.
    asm volatile("barrier.cluster.arrive.aligned;");
    asm volatile("barrier.cluster.wait.aligned;");

    if (threadIdx.x == 0 && !is_leader) {
      unsigned own = (unsigned)__cvta_generic_to_shared(&s_phase), peer; int v;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(own), "r"(0u));
      asm volatile("ld.shared::cluster.b32 %0, [%1];" : "=r"(v) : "r"(peer));
      s_phase = v;
    }
    __syncthreads();
    const int phase = s_phase;          // CTA-uniform, and cluster-uniform by construction

    // Uniform exit: every CTA of every cluster sees PH_STOP in the same round, so the
    // cluster barrier above is never left with missing participants.
    //
    // The deadline backstop is folded into the LEADER's publish step above, not checked
    // per-CTA here. A per-CTA check would be unsafe: the cluster barrier sits at the top
    // of this loop, so if one CTA broke on its own deadline while its peer did not, the
    // peer would wait at barrier.cluster for a CTA that no longer exists. Only a
    // cluster-uniform decision is safe, and the leader's DSMEM broadcast is exactly that.
    if (phase == PH_STOP) break;

    // ---- (3) claim exactly one tile of the decided phase and run it to completion.
    if (threadIdx.x == 0) {
      if (phase == PH_DECODE) {
        int t = atomicAdd(&dv->decode_claim, 1);
        s_tile = (t < ctl->decode_tiles) ? t : -1;
      } else {
        int t = atomicAdd(&dv->prefill_claim, 1);
        s_tile = (t < ctl->prefill_tiles) ? (t | (1<<30)) : -2;
      }
    }
    __syncthreads();
    const int tile = s_tile;

    if (tile == -2) {
      if (threadIdx.x == 0) atomicExch(&dv->prefill_claim, 0);   // recycle background load
    } else if (tile >= 0) {
      const bool is_dec = (phase == PH_DECODE);
      const int  tid    = tile & ~(1<<30);
      if (is_dec && threadIdx.x == 0) {
        if (atomicExch(&dv->first_flag, 1) == 0) {               // first decode tile to start
          unsigned long long t = gtimer();
          dv->t_first = t; __threadfence();
          asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_first), "l"(t) : "memory");
        }
      }
      int v = do_tile(tid * 7919 + threadIdx.x, ctl->tile_work);
      if (threadIdx.x == 0) {
        dv->sink += (v & 1);
        if (is_dec) {
          int d = atomicAdd(&dv->decode_done, 1) + 1;
          asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->decode_done), "r"(d) : "memory");
          if (d == ctl->decode_tiles) {
            unsigned long long t = gtimer();
            asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_retire), "l"(t) : "memory");
          }
        } else {
          int pdone = atomicAdd(&dv->prefill_done, 1) + 1;
          if ((pdone & 1023) == 0)
            asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->prefill_done), "r"(pdone) : "memory");
        }
      }
    }
    __syncthreads();
  }

  if (is_cta0 && threadIdx.x == 0)
    asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->alive), "r"(0) : "memory");
}

// ---------------------------------------------------------------- baselines & calibration
__global__ void k_decode(int* sink, int tiles, int work) {
  int t = blockIdx.x;
  if (t < tiles) { int v = do_tile(t*7919 + threadIdx.x, work); if (threadIdx.x==0) atomicAdd(sink, v&1); }
}
__global__ void k_prefill(int* sink, int tiles, int work) {
  for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
    int v = do_tile(t*7919 + threadIdx.x, work);
    if (threadIdx.x == 0) atomicAdd(sink, v&1);
  }
}
// A prefill op shaped like the paper's: ONE resident CTA occupies its SM for
// milliseconds (their 16K-token prefill GEMM runs 1.8-2.9 ms while a decode GEMM is
// 17.7-34.7 us, an 84-101x gap). CUDA stream priority cannot evict a resident CTA,
// so only this shape exposes the head-of-line blocking the paper measures.
__global__ void k_prefill_long(int* sink, unsigned long long hold_ns, int work) {
  unsigned long long t0 = gtimer();
  int acc = threadIdx.x;
  while (gtimer() - t0 < hold_ns) acc += do_tile(acc, work);
  if (threadIdx.x == 0) atomicAdd(sink, acc & 1);
}
// Measure ONE tile's duration from inside the kernel, with globaltimer.
__global__ void k_tiletime(int work, int reps, unsigned long long* out, int* sink) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    int acc = 0;
    unsigned long long t0 = gtimer();
    for (int r = 0; r < reps; ++r) acc += do_tile(r, work);
    unsigned long long t1 = gtimer();
    *out = (t1 - t0) / (unsigned long long)reps;
    *sink = acc;
  }
}

static double tile_us(int work, int* d_sink, unsigned long long* d_out) {
  const int REPS = 200;
  k_tiletime<<<1, THREADS>>>(work, REPS, d_out, d_sink);
  CK(cudaDeviceSynchronize());
  unsigned long long ns = 0; CK(cudaMemcpy(&ns, d_out, 8, cudaMemcpyDeviceToHost));
  return ns / 1000.0;
}

// Read the device globaltimer from the host side, so we can set an absolute deadline
// that the persistent kernel enforces itself. Without this a bug in the exit path
// leaves a kernel occupying the whole GPU until reboot.
__global__ void k_now(unsigned long long* out) { if (threadIdx.x==0) *out = gtimer(); }

int main(int argc, char** argv) {
  int dev = 0; CK(cudaSetDevice(dev));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev));
  // Occupy only a fraction of the GPU by default: a persistent kernel on all 170 SMs
  // starves the display/SSH path on a shared workstation.
  double sm_frac  = (argc > 1) ? atof(argv[1]) : 0.5;
  double life_sec = (argc > 2) ? atof(argv[2]) : 60.0;
  // argv[3]: run only this one tile-size index, and skip E2 entirely. On Thor the second
  // persistent-kernel launch in a process always dies with "unspecified launch failure"
  // (100% reproducible, memcheck/synccheck clean), so the sweep has to be driven as one
  // process per configuration there.
  int only_tile = (argc > 3) ? atoi(argv[3]) : -1;
  printf("# device: %s sm_%d%d SMs=%d (using %.0f%% of SMs, kernel life cap %.0fs)\n",
         p.name, p.major, p.minor, p.multiProcessorCount, sm_frac*100, life_sec);

  int* d_sink; CK(cudaMalloc(&d_sink, 4)); CK(cudaMemset(d_sink, 0, 4));
  unsigned long long* d_ns; CK(cudaMalloc(&d_ns, 8));

  // ---- find the FMA-iteration count for each target tile duration (measured in-kernel)
  const double targets[] = {1, 2, 5, 10, 20, 50};
  const int NT = 6;
  int work_of[NT]; double real_us[NT];
  tile_us(1000, d_sink, d_ns);                                     // warm
  printf("# tile-duration calibration (in-kernel globaltimer):\n");
  for (int i = 0; i < NT; ++i) {
    int lo = 1, hi = 400000, best = 1;
    for (int it = 0; it < 20; ++it) {
      int mid = (lo + hi) / 2;
      double us = tile_us(mid, d_sink, d_ns);
      if (us < targets[i]) { best = mid; lo = mid + 1; } else hi = mid - 1;
    }
    work_of[i] = best; real_us[i] = tile_us(best, d_sink, d_ns);
    printf("#   target %5.0f us -> work=%-8d measured=%.3f us\n", targets[i], best, real_us[i]);
  }

  // ---- control blocks in host-mapped memory
  Ctl *h_ctl, *d_ctl; Rdy *h_rdy, *d_rdy;
  CK(cudaHostAlloc((void**)&h_ctl, sizeof(Ctl), cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&d_ctl, h_ctl, 0));
  CK(cudaHostAlloc((void**)&h_rdy, sizeof(Rdy), cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&d_rdy, h_rdy, 0));
  Dev* d_dv; CK(cudaMalloc(&d_dv, sizeof(Dev)));

  int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (void*)apk, THREADS, 0));
  int use_sm = std::max(8, (int)(p.multiProcessorCount * sm_frac));
  int grid = (occ * use_sm / CLUSTER_SZ) * CLUSTER_SZ;
  int nclusters = grid / CLUSTER_SZ;
  if (nclusters > 2048) { nclusters = 2048; grid = 2048 * CLUSTER_SZ; }
  printf("# APK: occ=%d blk/SM, SMs used=%d, grid=%d CTAs, %d clusters of %d\n\n",
         occ, use_sm, grid, nclusters, CLUSTER_SZ);

  // =====================================================================
  // E1: preemption latency vs tile duration.
  //   t_observe -> t_first : fan-out + cluster check epoch + tile drain
  //                          (= the paper's bounded preemption)
  //   t_observe -> t_retire: full decode-op completion
  // =====================================================================
  printf("=== E1: preemption latency vs tile duration (sm_120, %d clusters) ===\n", nclusters);
  printf("# toFirst = observe->first decode tile starts (THE preemption latency)\n");
  printf("# fanout  = observe->CTA0 finished writing all p_i  |  epoch = CTA0 poll period\n");
  printf("%-8s %-8s %-10s %-10s %-10s %-10s %-10s %-10s %s\n",
         "tile_us", "work", "toFirst50", "toFirst90", "toFirstMax", "fanout50", "epoch50", "retire50", "pre/tile");
  for (int i = 0; i < NT; ++i) {
    if (only_tile >= 0 && i != only_tile) continue;
    memset(h_ctl, 0, sizeof(Ctl)); memset(h_rdy, 0, sizeof(Rdy));
    CK(cudaMemset(d_dv, 0, sizeof(Dev)));
    h_ctl->tile_work     = work_of[i];
    h_ctl->decode_tiles  = 16;
    h_ctl->prefill_tiles = 1000000;
    h_ctl->decode_budget = std::max(1, nclusters / 8);
    __sync_synchronize();

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // Absolute self-enforced deadline: the kernel exits on its own even if the host
    // stop path is broken, so a bug cannot wedge the GPU.
    unsigned long long now_ns = 0;
    k_now<<<1,32>>>(d_ns); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&now_ns, d_ns, 8, cudaMemcpyDeviceToHost));
    unsigned long long deadline = now_ns + (unsigned long long)(life_sec * 1e9);
    apk<<<grid, THREADS, 0, st>>>(d_ctl, d_rdy, d_dv, deadline);

    for (int w = 0; w < 500 && !__atomic_load_n(&h_rdy->alive, __ATOMIC_ACQUIRE); ++w) usleep(2000);
    usleep(200000);   // let prefill saturate

    std::vector<double> toFirst, toRetire, fanout, epoch;
    const int NREP = 60;
    for (int r = 1; r <= NREP; ++r) {
      __atomic_store_n(&h_ctl->pp, 0, __ATOMIC_RELEASE);
      usleep(3000);
      h_rdy->t_first = 0; h_rdy->t_retire = 0; h_rdy->t_fanout = 0; __sync_synchronize();
      __atomic_store_n(&h_ctl->decode_seq, r, __ATOMIC_RELEASE);
      __atomic_store_n(&h_ctl->pp, 1, __ATOMIC_RELEASE);
      bool ok = false;
      // Busy-poll rather than usleep: a 20 us sleep is coarser than the effect we
      // are measuring and was the source of the bimodal tail in the first run.
      for (long long spin = 0; spin < 200000000LL; ++spin) {
        if (__atomic_load_n(&h_rdy->epoch, __ATOMIC_ACQUIRE) == r &&
            __atomic_load_n(&h_rdy->decode_done, __ATOMIC_ACQUIRE) >= h_ctl->decode_tiles &&
            __atomic_load_n(&h_rdy->t_retire, __ATOMIC_ACQUIRE) > 0) { ok = true; break; }
      }
      if (!ok) continue;
      unsigned long long o = h_rdy->t_observe, f = h_rdy->t_first,
                         t = h_rdy->t_retire,  fo = h_rdy->t_fanout, ep = h_rdy->ep_last;
      if (f > o) toFirst.push_back((double)(f - o) / 1000.0);      // ns -> us
      if (t > o) toRetire.push_back((double)(t - o) / 1000.0);
      if (fo > o) fanout.push_back((double)(fo - o) / 1000.0);
      if (ep > 0) epoch.push_back((double)ep / 1000.0);
    }
    __atomic_store_n(&h_ctl->stop, 1, __ATOMIC_RELEASE);
    CK(cudaStreamSynchronize(st)); CK(cudaStreamDestroy(st));

    auto pct = [](std::vector<double>& v, double q)->double {
      if (v.empty()) return 0; std::sort(v.begin(), v.end());
      return v[std::min(v.size()-1, (size_t)(v.size()*q))];
    };
    if (toFirst.size() >= 5) {
      double f50 = pct(toFirst,0.5), f90 = pct(toFirst,0.9), fmx = pct(toFirst,1.0);
      printf("%-8.1f %-8d %-10.3f %-10.3f %-10.3f %-10.3f %-10.3f %-10.3f %.2f\n",
             real_us[i], work_of[i], f50, f90, fmx,
             pct(fanout,0.5), pct(epoch,0.5), pct(toRetire,0.5), f50/real_us[i]);
    } else {
      printf("%-8.1f %-8d <only %zu samples>\n", real_us[i], work_of[i], toFirst.size());
    }
  }

  // =====================================================================
  // E2: isolation quality -- decode latency under contention vs alone.
  // The paper's 13.79x priority-stream result comes from HEAD-OF-LINE BLOCKING:
  // CUDA stream priority only orders DISPATCH, it cannot evict CTAs that are
  // already resident. So the effect only appears when the low-priority kernel
  // actually FILLS the GPU. We therefore size the prefill grid to full occupancy
  // and verify saturation, otherwise the comparison is vacuous.
  // =====================================================================
  if (only_tile >= 0) { printf("\n# (single-tile mode: skipping E2)\n# done\n"); return 0; }

  printf("\n=== E2: isolation quality ===\n");
  {
    int W = work_of[3], DT = 16;                     // ~10 us tiles
    int occ_pf = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_pf, (void*)k_prefill, THREADS, 0));
    int full_grid = occ_pf * p.multiProcessorCount;  // exactly fills every SM
    int PT = full_grid * 40;                         // 40 tiles deep per resident CTA
    printf("prefill sized to FULL occupancy: %d blk/SM x %d SM = %d CTAs, %d tiles\n",
           occ_pf, p.multiProcessorCount, full_grid, PT);

    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<double> ex;
    for (int r = 0; r < 30; ++r) {
      CK(cudaEventRecord(a)); k_decode<<<DT,THREADS>>>(d_sink,DT,W); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      ex.push_back(ms*1000.0);
    }
    std::sort(ex.begin(), ex.end());
    double excl = ex[ex.size()/2];
    double pexcl = 1e30;
    for (int r = 0; r < 5; ++r) {
      CK(cudaEventRecord(a)); k_prefill<<<full_grid,THREADS>>>(d_sink,PT,W); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      pexcl = std::min(pexcl, (double)ms*1000.0);
    }
    printf("exclusive decode p50 = %.2f us  |  exclusive full-GPU prefill = %.2f us\n", excl, pexcl);

    int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo,&hi));
    printf("stream priority range: least=%d greatest=%d\n", lo, hi);
    cudaStream_t sHi, sLo;
    CK(cudaStreamCreateWithPriority(&sHi, cudaStreamNonBlocking, hi));
    CK(cudaStreamCreateWithPriority(&sLo, cudaStreamNonBlocking, lo));

    // --- the paper's actual shape: resident CTAs that hold their SM for milliseconds.
    // Sweep the hold time so we can see head-of-line blocking grow with prefill op length.
    printf("\n-- head-of-line blocking vs prefill op length (priority streams) --\n");
    printf("%-12s %-12s %-12s %-12s %s\n", "hold_ms", "decode_p50", "decode_p90", "decode_max", "x_exclusive");
    const double holds[] = {0.1, 0.5, 1.0, 2.0, 5.0};
    for (int hi_i = 0; hi_i < 5; ++hi_i) {
      unsigned long long hold_ns = (unsigned long long)(holds[hi_i] * 1e6);
      std::vector<double> pl;
      for (int r = 0; r < 15; ++r) {
        k_prefill_long<<<full_grid,THREADS,0,sLo>>>(d_sink, hold_ns, 64);
        usleep(200);                                  // ensure it is resident
        CK(cudaEventRecord(a,sHi));
        k_decode<<<DT,THREADS,0,sHi>>>(d_sink,DT,W);
        CK(cudaEventRecord(b,sHi));
        CK(cudaEventSynchronize(b));
        float ms=0; CK(cudaEventElapsedTime(&ms,a,b)); pl.push_back(ms*1000.0);
        CK(cudaStreamSynchronize(sLo));
      }
      std::sort(pl.begin(), pl.end());
      printf("%-12.1f %-12.2f %-12.2f %-12.2f %.2fx\n", holds[hi_i],
             pl[pl.size()/2], pl[(size_t)(pl.size()*0.9)], pl.back(), pl[pl.size()/2]/excl);
    }

    // --- APK under the SAME adversarial load: prefill CTAs that would hold for ms,
    // but inside the persistent kernel they are decomposed into tiles, so decode
    // preempts at the next tile boundary instead of waiting for the whole op.
    printf("\n-- APK under the same adversarial load --\n");
    {
      memset(h_ctl, 0, sizeof(Ctl)); memset(h_rdy, 0, sizeof(Rdy));
      CK(cudaMemset(d_dv, 0, sizeof(Dev)));
      h_ctl->tile_work     = work_of[3];          // 10 us tiles
      h_ctl->decode_tiles  = 16;
      h_ctl->prefill_tiles = 1000000;
      h_ctl->decode_budget = std::max(1, nclusters / 8);
      __sync_synchronize();
      cudaStream_t st2; CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
      unsigned long long now2 = 0; k_now<<<1,32>>>(d_ns); CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&now2, d_ns, 8, cudaMemcpyDeviceToHost));
      apk<<<grid, THREADS, 0, st2>>>(d_ctl, d_rdy, d_dv, now2 + (unsigned long long)(30e9));
      for (int w=0; w<500 && !__atomic_load_n(&h_rdy->alive, __ATOMIC_ACQUIRE); ++w) usleep(2000);
      usleep(200000);
      std::vector<double> al;
      for (int r = 1; r <= 30; ++r) {
        __atomic_store_n(&h_ctl->pp, 0, __ATOMIC_RELEASE);
        usleep(3000);
        h_rdy->t_first = 0; h_rdy->t_retire = 0; __sync_synchronize();
        __atomic_store_n(&h_ctl->decode_seq, r, __ATOMIC_RELEASE);
        __atomic_store_n(&h_ctl->pp, 1, __ATOMIC_RELEASE);
        bool ok=false;
        for (long long s=0; s<200000000LL; ++s)
          if (__atomic_load_n(&h_rdy->epoch,__ATOMIC_ACQUIRE)==r &&
              __atomic_load_n(&h_rdy->t_retire,__ATOMIC_ACQUIRE)>0) { ok=true; break; }
        if (ok && h_rdy->t_retire > h_rdy->t_observe)
          al.push_back((double)(h_rdy->t_retire - h_rdy->t_observe)/1000.0);
      }
      __atomic_store_n(&h_ctl->stop, 1, __ATOMIC_RELEASE);
      CK(cudaStreamSynchronize(st2)); CK(cudaStreamDestroy(st2));
      if (al.size() >= 5) {
        std::sort(al.begin(), al.end());
        printf("APK decode op (16 tiles) completion under continuous prefill: p50=%.2f p90=%.2f max=%.2f us\n",
               al[al.size()/2], al[(size_t)(al.size()*0.9)], al.back());
        printf("   vs exclusive decode %.2f us -> %.2fx\n", excl, al[al.size()/2]/excl);
      } else printf("APK adversarial: only %zu samples\n", al.size());
    }
  }
  printf("\n# done\n");
  return 0;
}
