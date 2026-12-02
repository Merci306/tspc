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
  int opt;             // bit0 = dedicated scheduler CTA, bit1 = O(1) broadcast fan-out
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
#define NSHARD 32     // must be a power of two

struct Dev {
  int bcast;            // OPT-B: single device-scope word = (epoch<<8) | q
  int p[2048];          // per-cluster phase words (baseline path)
  int decode_claim;
  int decode_done;
  int prefill_claim;
  int prefill_done;
  // OPT-C: sharded claim counters, each on its own 128B line to avoid false sharing
  __align__(128) int decode_claim_s[NSHARD * 32];
  __align__(128) int prefill_claim_s[NSHARD * 32];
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

// ---------------------------------------------------------------- APK (optimised)
//
// Two changes vs p2_apk.cu, both attacking the O(n_clusters) fan-out cost that the
// baseline measurement showed sitting on CTA 0's critical path (50-96 us per round,
// which set a ~9.5 us floor on preemption latency and pushed decode overhead to 2.41x):
//
//   OPT-A "dedicated scheduler": CTA 0 does NOT claim tiles. It only polls the
//         system-scope word and fans out. In the baseline CTA 0 had to finish a whole
//         tile before it could poll again, so the check epoch inherited the tile time.
//         Cost: one CTA's worth of throughput (1/504 here).
//
//   OPT-B "broadcast word instead of per-cluster words": rather than writing n_clusters
//         device-scope words, CTA 0 writes ONE device-scope word holding (epoch<<8|q),
//         and each cluster leader derives its own phase from it by comparing its
//         cluster_id against q. This turns an O(n) store loop into O(1).
//         The paper's per-cluster p_i array exists so different clusters can be told
//         different things; but when the decision is "the first q clusters serve decode"
//         that is a pure function of (cluster_id, q), so the array is redundant.
//         We keep the two-level structure (one CTA touches system scope, everyone else
//         reads device scope) which is the part that actually matters.
//
// Both are selectable at runtime so we can measure each contribution separately.
__global__ void __cluster_dims__(CLUSTER_SZ,1,1)
apk(Ctl* ctl, Rdy* rdy, Dev* dv, unsigned long long deadline_ns) {
  __shared__ int s_phase, s_tile;
  unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));

  const int  cluster_id = blockIdx.x / CLUSTER_SZ;
  const bool is_cta0    = (blockIdx.x == 0);
  const bool is_leader  = (rank == 0);
  const int  opt        = ctl->opt;              // bit0 = dedicated CTA0, bit1 = broadcast word
  const bool dedicated  = (opt & 1) != 0;
  const bool bcast      = (opt & 2) != 0;
  const bool shard      = (opt & 4) != 0;   // OPT-C: sharded tile-claim counters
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
        if (shard) for (int k = 0; k < NSHARD; ++k) dv->decode_claim_s[k*32] = 0;
        ep_max = 0;
        __threadfence();
        asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_observe), "l"(t) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->decode_done), "r"(0) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->epoch), "r"(dseq) : "memory");
      }

      bool expired = (gtimer() > deadline_ns);
      int nclusters = gridDim.x / CLUSTER_SZ;
      int q = pp ? ctl->decode_budget : 0;
      if (bcast) {
        // OPT-B: ONE store. Encodes stop + q; each leader derives its own phase.
        int w = (stop || expired) ? -1 : q;
        asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(&dv->bcast), "r"(w) : "memory");
      } else {
        int base = dedicated ? 1 : 0;
        for (int c = 0; c < nclusters; ++c) {
          int ph = (stop || expired) ? PH_STOP
                 : ((c >= base && c < base + q) ? PH_DECODE : PH_PREFILL);
          asm volatile("st.global.release.gpu.b32 [%0], %1;" :: "l"(&dv->p[c]), "r"(ph) : "memory");
        }
      }
      unsigned long long t_fo = gtimer();
      asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_fanout), "l"(t_fo) : "memory");
      asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->ep_max), "l"(ep_max) : "memory");
    }

    // ---- (2) cluster leader reads ONE device-scope word, then DSMEM-broadcasts.
    if (is_leader && threadIdx.x == 0) {
      int ph;
      if (bcast) {
        int w;
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(w) : "l"(&dv->bcast) : "memory");
        // cluster 0 is the scheduler when dedicated, so the decode window is [1, w]
        int base = dedicated ? 1 : 0;
        ph = (w < 0) ? PH_STOP
                     : ((cluster_id >= base && cluster_id < base + w) ? PH_DECODE : PH_PREFILL);
      } else {
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(ph) : "l"(&dv->p[cluster_id]) : "memory");
      }
      s_phase = ph;
    }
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
    if (phase == PH_STOP) break;

    // OPT-A: the scheduler CLUSTER never claims a tile.
    // NOTE: it must be the whole cluster, not just CTA 0. CTA 0 is joined to its cluster
    // peer by barrier.cluster above, so if the peer still ran tiles, CTA 0 would block on
    // that barrier and inherit the peer's tile time anyway -- the exact cost we are
    // trying to remove. Dedicating the cluster costs CLUSTER_SZ CTAs of throughput.
    if (dedicated && cluster_id == 0) { __syncthreads(); continue; }

    // ---- (3) claim exactly one tile of the decided phase and run it to completion.
    //
    // The claim counter is the hot spot, not the fan-out. Measured on this device:
    // one atomicAdd on a single global counter costs 3 ns uncontended but 94 ns at 252
    // contending CTAs and 181 ns at 504. Worse, once a decode op's tiles are exhausted
    // every decode CTA used to spin straight back onto the same counter with no work in
    // between, hammering it. Two fixes, both runtime-selectable via opt bit2:
    //   * SHARD: split the claim counter into NSHARD independent counters, each CTA
    //     starting at its own shard, so contention drops by ~NSHARD.
    //   * BACKOFF: a CTA that finds the queue drained does not immediately re-claim.
    if (threadIdx.x == 0) {
      if (phase == PH_DECODE) {
        int t;
        if (shard) {
          // each CTA prefers its own shard; shards are strided over the tile space
          int sh = cluster_id & (NSHARD-1);
          t = atomicAdd(&dv->decode_claim_s[sh*32], 1) * NSHARD + sh;
        } else {
          t = atomicAdd(&dv->decode_claim, 1);
        }
        s_tile = (t < ctl->decode_tiles) ? t : -1;
      } else {
        int t;
        if (shard) {
          int sh = cluster_id & (NSHARD-1);
          t = atomicAdd(&dv->prefill_claim_s[sh*32], 1) * NSHARD + sh;
        } else {
          t = atomicAdd(&dv->prefill_claim, 1);
        }
        s_tile = (t < ctl->prefill_tiles) ? (t | (1<<30)) : -2;
      }
    }
    __syncthreads();
    const int tile = s_tile;

    if (tile == -1) {
      // decode queue drained. Previously this fell straight through to the next loop
      // iteration and re-hammered the claim counter. Yield instead: the op is done, and
      // spinning here is what was inflating the check epoch at small tile sizes.
      if (shard) __nanosleep(500);
    } else if (tile == -2) {
      if (threadIdx.x == 0) {
        if (shard) { int sh = cluster_id & (NSHARD-1); atomicExch(&dv->prefill_claim_s[sh*32], 0); }
        else atomicExch(&dv->prefill_claim, 0);
      }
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
  // Variant sweep. Four configurations of the SAME kernel, so the contribution of
  // each optimisation to the preemption path is isolated:
  //   0  baseline        : CTA0 also runs tiles, O(n_clusters) per-cluster fan-out
  //   1  +dedicated      : scheduler cluster runs no tiles
  //   2  +broadcast      : O(1) single-word fan-out
  //   3  +both
  // Measured under a CONTINUOUS prefill load, at a fixed 10 us tile.
  // =====================================================================
  struct Variant { int opt; const char* name; };
  const Variant vars[] = {
    {0, "baseline"},
    {3, "ded+bcast"},
    {4, "+shard only"},
    {7, "all three"},
  };

  auto pct = [](std::vector<double> v, double q)->double {
    if (v.empty()) return 0; std::sort(v.begin(), v.end());
    return v[std::min(v.size()-1, (size_t)(v.size()*q))];
  };

  // Run one configuration and return the timing distributions.
  auto run_variant = [&](int opt, int work, int decode_tiles,
                         std::vector<double>& toFirst, std::vector<double>& toRetire,
                         std::vector<double>& fanout, std::vector<double>& epoch, int nrep) {
    memset(h_ctl, 0, sizeof(Ctl)); memset(h_rdy, 0, sizeof(Rdy));
    CK(cudaMemset(d_dv, 0, sizeof(Dev)));
    h_ctl->tile_work     = work;
    h_ctl->decode_tiles  = decode_tiles;
    h_ctl->prefill_tiles = 1000000;
    h_ctl->decode_budget = std::max(1, nclusters / 8);
    h_ctl->opt           = opt;
    __sync_synchronize();

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    unsigned long long now = 0;
    k_now<<<1,32>>>(d_ns); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&now, d_ns, 8, cudaMemcpyDeviceToHost));
    apk<<<grid, THREADS, 0, st>>>(d_ctl, d_rdy, d_dv, now + (unsigned long long)(life_sec*1e9));

    for (int w = 0; w < 500 && !__atomic_load_n(&h_rdy->alive, __ATOMIC_ACQUIRE); ++w) usleep(2000);
    usleep(200000);

    for (int r = 1; r <= nrep; ++r) {
      __atomic_store_n(&h_ctl->pp, 0, __ATOMIC_RELEASE);
      usleep(3000);
      h_rdy->t_first = 0; h_rdy->t_retire = 0; h_rdy->t_fanout = 0; __sync_synchronize();
      __atomic_store_n(&h_ctl->decode_seq, r, __ATOMIC_RELEASE);
      __atomic_store_n(&h_ctl->pp, 1, __ATOMIC_RELEASE);
      bool ok = false;
      for (long long s = 0; s < 200000000LL; ++s) {
        if (__atomic_load_n(&h_rdy->epoch, __ATOMIC_ACQUIRE) == r &&
            __atomic_load_n(&h_rdy->decode_done, __ATOMIC_ACQUIRE) >= decode_tiles &&
            __atomic_load_n(&h_rdy->t_retire, __ATOMIC_ACQUIRE) > 0) { ok = true; break; }
      }
      if (!ok) continue;
      unsigned long long o = h_rdy->t_observe, f = h_rdy->t_first,
                         t = h_rdy->t_retire, fo = h_rdy->t_fanout, ep = h_rdy->ep_last;
      if (f > o) toFirst.push_back((double)(f-o)/1000.0);
      if (t > o) toRetire.push_back((double)(t-o)/1000.0);
      if (fo > o) fanout.push_back((double)(fo-o)/1000.0);
      if (ep > 0) epoch.push_back((double)ep/1000.0);
    }
    __atomic_store_n(&h_ctl->stop, 1, __ATOMIC_RELEASE);
    CK(cudaStreamSynchronize(st)); CK(cudaStreamDestroy(st));
  };

  // ---------------------------------------------------------------- E1
  printf("=== E1: preemption path, 4 variants @ 10us tile, %d clusters ===\n", nclusters);
  printf("# toFirst = observe -> first decode tile STARTS (the preemption latency)\n");
  printf("# fanout  = observe -> scheduler finished publishing the decision\n");
  printf("# epoch   = scheduler poll period\n");
  printf("%-12s %-11s %-11s %-11s %-11s %-11s %s\n",
         "variant", "toFirst50", "toFirst90", "toFirstMax", "fanout50", "epoch50", "retire50");
  double base_first = 0, base_ret = 0;
  for (int v = 0; v < 4; ++v) {
    std::vector<double> tf, tr, fo, ep;
    run_variant(vars[v].opt, work_of[3], 16, tf, tr, fo, ep, 50);
    if (tf.size() < 5) { printf("%-12s <only %zu samples>\n", vars[v].name, tf.size()); continue; }
    double f50 = pct(tf,0.5), r50 = pct(tr,0.5);
    if (v == 0) { base_first = f50; base_ret = r50; }
    printf("%-12s %-11.3f %-11.3f %-11.3f %-11.3f %-11.3f %.3f\n",
           vars[v].name, f50, pct(tf,0.9), pct(tf,1.0), pct(fo,0.5), pct(ep,0.5), r50);
  }
  if (base_first > 0) printf("# (baseline row is the reference for the speedups below)\n");

  // ---------------------------------------------------------------- E2
  printf("\n=== E2: preemption latency vs tile duration, best variant (all three) ===\n");
  printf("%-9s %-9s %-11s %-11s %-11s %-11s %s\n",
         "tile_us", "work", "toFirst50", "toFirst90", "toFirstMax", "epoch50", "pre/tile");
  for (int i = 0; i < NT; ++i) {
    std::vector<double> tf, tr, fo, ep;
    run_variant(7, work_of[i], 16, tf, tr, fo, ep, 40);
    if (tf.size() < 5) { printf("%-9.1f %-9d <only %zu samples>\n", real_us[i], work_of[i], tf.size()); continue; }
    double f50 = pct(tf,0.5);
    printf("%-9.1f %-9d %-11.3f %-11.3f %-11.3f %-11.3f %.2f\n",
           real_us[i], work_of[i], f50, pct(tf,0.9), pct(tf,1.0), pct(ep,0.5), f50/real_us[i]);
  }

  // ---------------------------------------------------------------- E3
  // Decode-op completion under adversarial load vs exclusive execution.
  // This is the number that maps onto the paper's "8% decode overhead".
  printf("\n=== E3: decode overhead vs exclusive (the paper's 8%% / 1.12x claim) ===\n");
  {
    int W = work_of[3], DT = 16;
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<double> ex;
    for (int r = 0; r < 40; ++r) {
      CK(cudaEventRecord(a)); k_decode<<<DT,THREADS>>>(d_sink,DT,W); CK(cudaEventRecord(b));
      CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
      ex.push_back(ms*1000.0);
    }
    double excl = pct(ex,0.5);
    printf("exclusive decode op (16 tiles, no contention) p50 = %.2f us\n\n", excl);
    printf("%-12s %-13s %-13s %-13s %s\n", "variant", "retire_p50", "retire_p90", "retire_max", "x_exclusive");
    for (int v = 0; v < 4; ++v) {
      std::vector<double> tf, tr, fo, ep;
      run_variant(vars[v].opt, W, DT, tf, tr, fo, ep, 40);
      if (tr.size() < 5) { printf("%-12s <only %zu samples>\n", vars[v].name, tr.size()); continue; }
      printf("%-12s %-13.2f %-13.2f %-13.2f %.2fx\n",
             vars[v].name, pct(tr,0.5), pct(tr,0.9), pct(tr,1.0), pct(tr,0.5)/excl);
    }
    printf("\n# reference: CUDA stream priority under a 1 ms resident prefill measured\n");
    printf("#            65.8x exclusive on this machine (see p2_apk run3.log)\n");
  }

  printf("\n# done\n");
  return 0;
}
