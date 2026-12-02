// 抢占延迟的 device 侧测量 —— 把 host 观测开销从结果里剥掉
//
// 上一版用 host 墙钟测,得到恒定 ~1040 us,且不随 tile 长度变化 ——
// 物理上不可能是 tile 执行时间,是 host 侧轮询/可见性的固定成本。
// 这一版在 device 上打时间戳,把三段拆开:
//
//   t_seen   : CTA 在 tile 边界第一次观察到 preempt=1
//   t_claim  : 该 CTA 完成 atomicCAS 领到 decode tile
//   t_done   : decode tile 算完
//
//   真正的"抢占延迟" = t_done - t_seen(协议 + 一个 tile 的执行)
//   host 观测到的额外量 = host墙钟 - (t_done - t_seen),即测量开销本身
//
// clock64() 转 ns 必须自校准:5090 报 2.467 GHz 实测 2.553 GHz(差 3.5%),
// 这里用"已知时长的 tile"反推频率,不信 attribute。

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                        \
        printf("CUDA error: %s  (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        exit(1); } } while (0)

struct Work {
    int prefill_cursor;
    int decode_claimed;
    int tiles_run;
    unsigned long long t_seen;    // device 侧时间戳(cycles)
    unsigned long long t_claim;
    unsigned long long t_done;
    unsigned long long tile_cycles_sample;   // 一个 tile 实测多少 cycle -> 用来定频
};

struct Flags { int preempt; int shutdown; int decode_done; };

__device__ __forceinline__ float fake_tile(long long iters, float seed)
{
    float x = seed;
#pragma unroll 1
    for (long long i = 0; i < iters; ++i) x = fmaf(x, 1.0000001f, 1e-7f);
    return x;
}

__global__ void persistent_probe(Work* w, Flags* f, int n_prefill_tiles,
                                 long long tile_iters, float* sink)
{
    volatile int* p_preempt  = &f->preempt;
    volatile int* p_shutdown = &f->shutdown;

    __shared__ int s_tile;
    __shared__ int s_is_decode;
    __shared__ unsigned long long s_seen;
    float acc = 0.f;
    bool sampled = false;

    while (true) {
        if (threadIdx.x == 0) {
            int tile = -1, isd = 0;
            unsigned long long seen = 0;
            if (*p_preempt && w->decode_claimed == 0) {
                seen = clock64();                              // 观察到抢占的那一刻
                if (atomicCAS(&w->decode_claimed, 0, 1) == 0) {
                    tile = 0; isd = 1;
                    atomicExch(&w->t_seen,  seen);
                    atomicExch(&w->t_claim, clock64());        // 领到手的那一刻
                }
            }
            if (tile < 0) {
                int q = atomicAdd(&w->prefill_cursor, 1);
                if (q < n_prefill_tiles) tile = q;
            }
            s_tile = tile; s_is_decode = isd; s_seen = seen;
        }
        __syncthreads();
        const int tile = s_tile, isd = s_is_decode;

        if (tile < 0) {
            if (*p_shutdown) break;
            __nanosleep(2000);
            __syncthreads();
            continue;
        }

        // 顺带采一个普通 tile 的真实 cycle 数,用来把 cycles 换成 us
        unsigned long long c0 = 0;
        if (threadIdx.x == 0 && !isd) c0 = clock64();
        acc += fake_tile(tile_iters, 1.0f + tile * 1e-4f);
        __syncthreads();

        if (threadIdx.x == 0) {
            if (!isd && !sampled) {
                atomicExch(&w->tile_cycles_sample, clock64() - c0);
                sampled = true;
            }
            if (isd) {
                atomicExch(&w->t_done, clock64());             // decode tile 算完
                __threadfence_system();
                atomicExch(&f->decode_done, 1);
                __threadfence_system();
            }
            atomicAdd(&w->tiles_run, 1);
        }
    }
    if (acc == 12345.678f) sink[2] = acc;
}

__global__ void warm_kernel(long long iters, float* sink)
{
    float v = fake_tile(iters, threadIdx.x * 1e-3f);
    if (v == 12345.678f) sink[0] = v;
}

static double calibrate_us_per_iter(float* sink, int blocks, int threads)
{
    const long long probe = 20000000LL;
    warm_kernel<<<blocks, threads>>>(1000000LL, sink);
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    warm_kernel<<<blocks, threads>>>(probe, sink);
    CK(cudaDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)probe;
}

static void busy_wait_us(double us)
{
    auto until = std::chrono::steady_clock::now()
               + std::chrono::microseconds((long long)us);
    while (std::chrono::steady_clock::now() < until) { }
}

int main()
{
    CK(cudaSetDevice(0));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    const int threads = 256;
    int bps = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, persistent_probe, threads, 0));
    if (bps < 1) bps = 1;
    const int blocks = prop.multiProcessorCount * bps;

    printf("GPU   : %s  sm_%d%d  %d SM  |  %d blocks/SM -> %d CTA\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, bps, blocks);

    float* sink = nullptr; CK(cudaMalloc(&sink, 16 * sizeof(float)));
    double upi = calibrate_us_per_iter(sink, blocks, threads);

    Work* d_work = nullptr; CK(cudaMalloc(&d_work, sizeof(Work)));
    Flags* h_flags = nullptr; Flags* d_flags = nullptr;
    CK(cudaHostAlloc(&h_flags, sizeof(Flags), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_flags, h_flags, 0));

    int lo = 0, hi = 0; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    cudaStream_t s; CK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, lo));

    printf("\n%-9s %-11s %14s %14s %14s %14s\n",
           "tile(us)", "prefill(ms)", "seen->done", "协议(seen->claim)", "host墙钟", "host开销");
    printf("%s\n", "----------------------------------------------------------------------------------");

    const double tiles[]  = {25.0, 50.0, 100.0};
    const double sweeps[] = {2.0, 10.0};

    for (double tus : tiles) {
        const long long tile_i = (long long)(tus / upi);
        for (double ms : sweeps) {
            int n_tiles = (int)(ms * 1000.0 / tus) * blocks;
            Work hw = {}; hw.prefill_cursor = 0; hw.decode_claimed = 0; hw.tiles_run = 0;
            hw.t_seen = 0; hw.t_claim = 0; hw.t_done = 0; hw.tile_cycles_sample = 0;
            CK(cudaMemcpy(d_work, &hw, sizeof(Work), cudaMemcpyHostToDevice));
            h_flags->preempt = 0; h_flags->shutdown = 0; h_flags->decode_done = 0;
            CK(cudaDeviceSynchronize());

            persistent_probe<<<blocks, threads, 0, s>>>(d_work, d_flags,
                                                        n_tiles, tile_i, sink);
            busy_wait_us(ms * 300.0);

            auto b0 = std::chrono::steady_clock::now();
            h_flags->preempt = 1;
            bool ok = false;
            auto dl = b0 + std::chrono::seconds(20);
            while (std::chrono::steady_clock::now() < dl)
                if (h_flags->decode_done) { ok = true; break; }
            auto b1 = std::chrono::steady_clock::now();
            double host_us = std::chrono::duration<double, std::micro>(b1 - b0).count();

            h_flags->shutdown = 1;
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&hw, d_work, sizeof(Work), cudaMemcpyDeviceToHost));

            // 用"已知时长的 tile"反推 GPU 频率,不信 clockRate attribute
            double ghz = (hw.tile_cycles_sample > 0)
                       ? (double)hw.tile_cycles_sample / (tus * 1000.0)   // cycles per ns
                       : 0.0;
            double seen_done_us  = ghz > 0 ? (double)(hw.t_done  - hw.t_seen)  / (ghz * 1000.0) : -1;
            double proto_us      = ghz > 0 ? (double)(hw.t_claim - hw.t_seen)  / (ghz * 1000.0) : -1;

            if (!ok) { printf("%-9.0f %-11.1f %14s\n", tus, ms, "超时"); continue; }
            printf("%-9.0f %-11.1f %11.1f us %14.2f us %11.1f us %11.1f us\n",
                   tus, ms, seen_done_us, proto_us, host_us, host_us - seen_done_us);
        }
    }
    printf("%s\n", "----------------------------------------------------------------------------------");
    printf("\n判读:\n");
    printf("  seen->done 应约等于一个 tile(随 tile 长度变化)—— 这才是抢占延迟。\n");
    printf("  协议(seen->claim)应是亚微秒~几微秒,且不随 tile 长度变化。\n");
    printf("  host开销 若恒定且远大于 seen->done,说明上一版测到的是观测成本,不是机制成本。\n");

    CK(cudaFreeHost(h_flags)); CK(cudaFree(d_work)); CK(cudaFree(sink));
    return 0;
}
