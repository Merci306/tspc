// Does the preemption check disappear into the noise at REAL tile sizes?
//
// Everything so far used 10 us synthetic tiles, where the ~8-12 us protocol cost dominated
// and decode overhead landed at 2.58x (paper: 1.08x). But the real NVFP4 kernel's tiles were
// then measured at 26-79 us (tile_time.py, TILE=128x128x128 on 170 SMs). This probe re-runs
// the APK protocol at those real tile durations, before touching the 80KB CUTLASS kernel.
//
// It also drops the paper's two-level fan-out. That design (CTA0 -> per-cluster p_i -> DSMEM)
// exists to amortise system-scope traffic. Measured on this GPU a device-scope flag read costs
// 512 ns, which against a 26 us tile is 2% -- so every CTA just reads the flag directly.
// The simplification is justified by the measured tile/overhead ratio, not assumed.
//
// Design constraint carried over from the CUTLASS kernel this will be grafted into: it is
// warp-specialised, with an MMA warp group and a DMA warp group each running their own
// `while work_tile.is_valid_tile` loop over a SHARED scheduler. Both groups must reach the
// same decision or the mainloop pipeline barrier desyncs. So the flag is read once per CTA
// per tile and published CTA-uniformly through shared memory -- never re-evaluated per warp.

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

#define THREADS 128
#define PH_PREFILL 0
#define PH_DECODE  1
#define PH_STOP   (-1)

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

struct Ctl { int phase; int stop; int decode_seq; int tile_work; int decode_tiles; int blocks_per_sm; };
struct Rdy { int epoch; int decode_done; unsigned long long t_pub, t_first, t_retire; int alive;
             // decomposition, so a bad number can be attributed instead of guessed at:
             unsigned long long t_flip;   // host wrote phase=DECODE (host clock, converted)
             unsigned long long t_seen;   // first CTA whose tile-boundary read saw DECODE
             int workers; };              // CTAs that actually executed a decode tile
struct Dev { int decode_claim, decode_done, prefill_claim, first_flag, seen_flag, workers;
             unsigned long long t_first; int sink; };

__device__ __forceinline__ int do_tile(int seed, int iters) {
  int a = seed;
  #pragma unroll 8
  for (int i = 0; i < iters; ++i) a = a*1664525 + 1013904223;
  return a;
}

// Persistent kernel shaped like the CUTLASS tile loop: claim a tile, run it to completion,
// check the flag at the boundary, repeat. No clusters, no DSMEM -- a flat device-scope read,
// which is what the real integration will use.
__global__ void apk_flat(Ctl* ctl, Rdy* rdy, Dev* dv, unsigned long long deadline_ns) {
  __shared__ int s_phase, s_tile;
  const bool is_cta0 = (blockIdx.x == 0);
  int last_seq = 0;
  int my_epoch = 0;      // per-CTA: which decode op this CTA has already served a tile for
  int seen_epoch = -1;   // per-CTA: which decode op this CTA has already stamped t_seen for
  int my_epoch_seen = 0; // per-CTA cache of ctl->decode_seq, read once per loop iteration

  if (is_cta0 && threadIdx.x == 0)
    asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->alive), "r"(1) : "memory");

  for (;;) {
    // --- tile boundary: ONE device-scope read, published CTA-uniformly via shared memory.
    // This is the exact operation that will be inserted before advance_to_next_work() in
    // both of the CUTLASS kernel's warp-group loops.
    if (threadIdx.x == 0) {
      int ph;
      asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(ph) : "l"(&ctl->phase) : "memory");
      int stop;
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(stop) : "l"(&ctl->stop) : "memory");
      // Plain relaxed load, not an atomic: this is only used to tell one decode op from the
      // next, so a stale value costs at most one extra loop iteration.
      asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];"
                   : "=r"(my_epoch_seen) : "l"(&ctl->decode_seq) : "memory");
      // t_seen - t_pub isolates "how long until someone noticed" from "how long the op took",
      // which the single end-to-end number cannot distinguish.
      // Stamp t_seen at most ONCE PER CTA PER DECODE OP, gated on a purely local counter.
      //
      // This instrumentation was itself the bug that made v2/v3 look catastrophic. Earlier it
      // ran an atomicCAS on a single shared address on every loop iteration for as long as the
      // phase stayed DECODE. With ~488 unbound CTAs spinning at ~1 us that is a few hundred
      // thousand contended atomics per millisecond on one word -- measured cost of a contended
      // atomicAdd here is 94 ns at 252 CTAs, 181 ns at 504 -- which starved the decode tiles
      // sharing those SMs. run went 497 -> 2634 -> 4608 us purely from observer effect.
      // (v1 accidentally avoided it by also gating on first_flag, which the bound CTA sets
      // almost immediately; "fixing" that gate is what uncovered the problem.)
      if (ph == PH_DECODE && seen_epoch != my_epoch_seen) {
        seen_epoch = my_epoch_seen;
        unsigned long long t = gtimer();
        if (atomicCAS(&dv->seen_flag, 0, 1) == 0)
          asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_seen), "l"(t) : "memory");
      }
      if (stop || gtimer() > deadline_ns) ph = PH_STOP;
      s_phase = ph;
    }
    __syncthreads();
    const int phase = s_phase;
    if (phase == PH_STOP) break;

    // CTA 0 additionally republishes the arrival of a new decode op (host-visible timestamps).
    if (is_cta0 && threadIdx.x == 0) {
      int dseq;
      asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(dseq) : "l"(&ctl->decode_seq) : "memory");
      if (dseq != last_seq) {
        last_seq = dseq;
        unsigned long long t = gtimer();
        dv->decode_claim = 0; dv->decode_done = 0; dv->first_flag = 0;
        dv->seen_flag = 0; dv->workers = 0;
        __threadfence();
        asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_pub), "l"(t) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->decode_done), "r"(0) : "memory");
        asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->epoch), "r"(dseq) : "memory");
      }
    }

    if (threadIdx.x == 0) {
      if (phase == PH_DECODE) {
        // STATIC binding, not a race to a shared counter.
        //
        // First version used atomicAdd(&decode_claim) and let all 504 CTAs race for the 16
        // decode tiles. The winners clustered onto a few SMs -- 12 CTAs are resident per SM --
        // so the 16 tiles ran nearly SERIALLY: run=497us where 16 parallel 26us tiles should
        // take ~26us. The protocol was never the problem (notice was 1.31us); the placement was.
        //
        // This is the paper's SM budget q: decode is assigned to a designated set of CTAs,
        // one per SM, rather than to whoever grabs the counter first.
        //
        // The right stride is CONSECUTIVE blockIdx, measured not assumed (smid_map.cu on this
        // GPU): the mapping is 0->SM0, 1->SM1, 2->SM22, 3->SM23, ... i.e. the scheduler goes
        // breadth-first across all SMs before placing a second CTA on any of them. So
        // blockIdx 0..N-1 occupy N distinct SMs.
        // A previous version strided by blocks-per-SM on the assumption that that picked one
        // CTA per SM; measurement showed it hits only 40 distinct SMs out of 42 requested,
        // co-locating decode tiles and serialising them (137x exclusive, one tile unclaimed).
        // CTA 0 is the publisher and must NOT also be a decode worker. It republishes the new
        // epoch inside this same iteration, but my_epoch_seen was loaded at the top of the
        // boundary -- so CTA 0 evaluates the binding against the stale value, skips its tile,
        // and the op stalls one full iteration waiting for a 16th worker that never arrives
        // (observed as workers=15). Bind CTAs 1..decode_tiles instead.
        const bool mine = (blockIdx.x >= 1) && (blockIdx.x <= ctl->decode_tiles);
        // ...and only once per decode op: a statically bound CTA would otherwise re-run its
        // tile on every loop iteration for as long as the phase stays DECODE.
        // my_epoch_seen was already loaded at the top of this boundary; reuse it rather than
        // issuing a second system-scope read per iteration per CTA.
        s_tile = (mine && my_epoch_seen != my_epoch) ? (int)(blockIdx.x - 1) : -1;
        if (s_tile >= 0) my_epoch = my_epoch_seen;
      } else {
        s_tile = atomicAdd(&dv->prefill_claim, 1) | (1<<30);
      }
      // THE SM BUDGET, which the previous three versions all got wrong.
      //
      // The paper's q means "these SMs are given to decode, and prefill gets out of the way".
      // Earlier versions only *added* 16 decode CTAs while all 488 prefill CTAs kept running,
      // so decode tiles contended for the same SM execution units and ran 11x slow
      // (run=4608us for 16 tiles that take 26us each). notice was fine the whole time (1.3us);
      // the damage was never in the preemption protocol.
      //
      // So: while a decode op is outstanding, a CTA that is NOT bound to a decode tile must
      // not start a new prefill tile. It yields at the tile boundary instead. This is
      // cooperative -- it never interrupts a tile in flight, which is exactly the property
      // that makes tile-granularity scheduling cheap (no checkpoint, no recompute).
      if (phase == PH_DECODE && s_tile < 0) s_tile = -1;    // yield, do not take prefill work
    }
    __syncthreads();
    const int tile = s_tile;

    if (tile == -1) { __nanosleep(1000); }          // decode queue drained: back off
    else {
      const bool is_dec = (phase == PH_DECODE);
      if (is_dec && threadIdx.x == 0 && atomicExch(&dv->first_flag,1)==0) {
        unsigned long long t = gtimer();
        asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_first), "l"(t) : "memory");
      }
      if (is_dec && threadIdx.x == 0) atomicAdd(&dv->workers, 1);
      int v = do_tile((tile & ~(1<<30))*7919 + threadIdx.x, ctl->tile_work);
      if (threadIdx.x == 0) {
        dv->sink += (v & 1);
        if (is_dec) {
          int d = atomicAdd(&dv->decode_done,1)+1;
          asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->decode_done), "r"(d) : "memory");
          if (d == ctl->decode_tiles) {
            unsigned long long t = gtimer();
            asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(&rdy->t_retire), "l"(t) : "memory");
          }
        }
      }
    }
    __syncthreads();
  }
  if (is_cta0 && threadIdx.x == 0)
    asm volatile("st.global.release.sys.b32 [%0], %1;" :: "l"(&rdy->alive), "r"(0) : "memory");
}

// Baseline: the same decode work with the GPU to itself.
__global__ void k_decode(int* sink, int tiles, int work) {
  if (blockIdx.x < tiles) { int v = do_tile(blockIdx.x*7919+threadIdx.x, work);
    if (threadIdx.x==0) atomicAdd(sink, v&1); }
}
__global__ void k_now(unsigned long long* o){ if(!threadIdx.x) *o = gtimer(); }
__global__ void k_tiletime(int work, int reps, unsigned long long* out, int* sink) {
  if (!threadIdx.x && !blockIdx.x) {
    int acc=0; unsigned long long t0=gtimer();
    for (int r=0;r<reps;++r) acc += do_tile(r, work);
    *out = (gtimer()-t0)/(unsigned long long)reps; *sink=acc;
  }
}

static double pct(std::vector<double> v, double q){
  if(v.empty()) return 0; std::sort(v.begin(),v.end());
  return v[std::min(v.size()-1,(size_t)(v.size()*q))];
}

int main(int argc, char** argv) {
  CK(cudaSetDevice(0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  double sm_frac = (argc>1)?atof(argv[1]):0.25;
  double life    = (argc>2)?atof(argv[2]):20.0;
  printf("# %s sm_%d%d SMs=%d (using %.0f%%)\n", p.name,p.major,p.minor,p.multiProcessorCount,sm_frac*100);

  int* d_sink; CK(cudaMalloc(&d_sink,4)); CK(cudaMemset(d_sink,0,4));
  unsigned long long* d_ns; CK(cudaMalloc(&d_ns,8));

  // Calibrate work -> the REAL tile durations measured from the NVFP4 kernel.
  const double targets[] = {26.0, 28.7, 79.0};       // gate/up, 4096^3, down / decode
  const char*  tnames[]  = {"26us (gate/up M=2048)", "28.7us (4096^3)", "79us (down/decode)"};
  const int NT = 3;
  int work_of[NT]; double real_us[NT];
  printf("# calibrating synthetic work to the measured NVFP4 tile durations:\n");
  { k_tiletime<<<1,THREADS>>>(1000,1,d_ns,d_sink); CK(cudaDeviceSynchronize());
    for (int i=0;i<NT;++i){
      int lo=1,hi=800000,best=1;
      for(int it=0;it<22;++it){
        int mid=(lo+hi)/2;
        k_tiletime<<<1,THREADS>>>(mid,50,d_ns,d_sink); CK(cudaDeviceSynchronize());
        unsigned long long ns=0; CK(cudaMemcpy(&ns,d_ns,8,cudaMemcpyDeviceToHost));
        if (ns/1000.0 < targets[i]) { best=mid; lo=mid+1; } else hi=mid-1;
      }
      work_of[i]=best;
      k_tiletime<<<1,THREADS>>>(best,50,d_ns,d_sink); CK(cudaDeviceSynchronize());
      unsigned long long ns=0; CK(cudaMemcpy(&ns,d_ns,8,cudaMemcpyDeviceToHost));
      real_us[i]=ns/1000.0;
      printf("#   %-24s work=%-8d measured=%.2f us\n", tnames[i], best, real_us[i]);
    }
  }

  Ctl *h_ctl,*d_ctl; Rdy *h_rdy,*d_rdy;
  CK(cudaHostAlloc((void**)&h_ctl,sizeof(Ctl),cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&d_ctl,h_ctl,0));
  CK(cudaHostAlloc((void**)&h_rdy,sizeof(Rdy),cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&d_rdy,h_rdy,0));
  Dev* d_dv; CK(cudaMalloc(&d_dv,sizeof(Dev)));

  int occ=0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,(void*)apk_flat,THREADS,0));
  int use_sm = std::max(8,(int)(p.multiProcessorCount*sm_frac));
  int grid = occ*use_sm;
  printf("# grid=%d CTAs (%d blk/SM x %d SM)\n\n", grid, occ, use_sm);

  printf("=== decode-op completion under continuous prefill, at REAL tile sizes ===\n");
  printf("# notice = t_seen - t_pub (until some CTA saw the flip at a tile boundary)\n");
  printf("# run    = t_retire - t_first (the 16 decode tiles actually executing)\n");
  printf("# workers = how many CTAs ran a decode tile (16 tiles, %d CTAs contending)\n", grid);
  printf("%-24s %-9s %-9s %-9s %-9s %-9s %-8s %s\n",
         "tile", "excl_us", "apk_p50", "notice", "run", "apk_max", "workers", "x_excl");

  for (int i=0;i<NT;++i) {
    const int DT = 16;
    // exclusive baseline: same 16 tiles, GPU to itself
    std::vector<double> ex;
    { cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for(int r=0;r<20;++r){
        CK(cudaEventRecord(a)); k_decode<<<DT,THREADS>>>(d_sink,DT,work_of[i]); CK(cudaEventRecord(b));
        CK(cudaDeviceSynchronize()); float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
        ex.push_back(ms*1000.0);
      } }
    double excl = pct(ex,0.5);

    memset(h_ctl,0,sizeof(Ctl)); memset(h_rdy,0,sizeof(Rdy)); CK(cudaMemset(d_dv,0,sizeof(Dev)));
    h_ctl->tile_work=work_of[i]; h_ctl->decode_tiles=DT; h_ctl->phase=PH_PREFILL;
    h_ctl->blocks_per_sm=occ;
    __sync_synchronize();

    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    unsigned long long now=0; k_now<<<1,32>>>(d_ns); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(&now,d_ns,8,cudaMemcpyDeviceToHost));
    apk_flat<<<grid,THREADS,0,st>>>(d_ctl,d_rdy,d_dv, now+(unsigned long long)(life*1e9));
    for(int w=0;w<500 && !__atomic_load_n(&h_rdy->alive,__ATOMIC_ACQUIRE);++w) usleep(2000);
    usleep(150000);

    std::vector<double> lat, notice, run; std::vector<double> wrk;
    for (int r=1;r<=25;++r) {
      __atomic_store_n(&h_ctl->phase,PH_PREFILL,__ATOMIC_RELEASE);
      usleep(2000);
      h_rdy->t_first=0; h_rdy->t_retire=0; h_rdy->t_seen=0; __sync_synchronize();
      __atomic_store_n(&h_ctl->decode_seq,r,__ATOMIC_RELEASE);
      __atomic_store_n(&h_ctl->phase,PH_DECODE,__ATOMIC_RELEASE);
      bool ok=false;
      for(long long s=0;s<400000000LL;++s)
        if(__atomic_load_n(&h_rdy->epoch,__ATOMIC_ACQUIRE)==r &&
           __atomic_load_n(&h_rdy->t_retire,__ATOMIC_ACQUIRE)>0){ok=true;break;}
      if(!ok) continue;
      unsigned long long pub=h_rdy->t_pub, seen=h_rdy->t_seen,
                         fst=h_rdy->t_first, ret=h_rdy->t_retire;
      if (ret>pub)  lat.push_back((double)(ret-pub)/1000.0);
      if (seen>pub) notice.push_back((double)(seen-pub)/1000.0);
      if (ret>fst && fst>0) run.push_back((double)(ret-fst)/1000.0);
      Dev hd; CK(cudaMemcpy(&hd,d_dv,sizeof(Dev),cudaMemcpyDeviceToHost));
      wrk.push_back((double)hd.workers);
    }
    __atomic_store_n(&h_ctl->stop,1,__ATOMIC_RELEASE);
    CK(cudaStreamSynchronize(st)); CK(cudaStreamDestroy(st));

    if (lat.size()>=5)
      printf("%-24s %-9.2f %-9.2f %-9.2f %-9.2f %-9.2f %-8.0f %.2fx\n", tnames[i], excl,
             pct(lat,0.5), pct(notice,0.5), pct(run,0.5), pct(lat,1.0),
             pct(wrk,0.5), pct(lat,0.5)/excl);
    else
      printf("%-24s %-9.2f <only %zu samples>\n", tnames[i], excl, lat.size());
  }

  printf("\n# reference points on this same GPU:\n");
  printf("#   synthetic 10us tile      -> 2.58x exclusive (p3_apk_opt)\n");
  printf("#   CUDA stream priority     -> 65.8x at 1ms prefill, 413x at 5ms (p2_apk)\n");
  printf("#   paper (H800, real GEMM)  -> 1.08x\n");
  return 0;
}
