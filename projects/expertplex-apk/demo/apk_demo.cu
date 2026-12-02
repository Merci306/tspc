// 持久 kernel + tile 边界抢占 —— 最小可跑实现(sm_120 / RTX 5090)
//
// 对照两种机制回答同一个问题:decode 请求到达后,多久能被执行?
//
//   A) 流优先级   : decode 作为独立 kernel 发到高优先级流。
//                   prefill 的 CTA 已驻留,调度器无法驱逐 -> 只能等它退出。
//   B) 持久 kernel: CTA 常驻不退,每个 tile 边界看一次抢占标志,改挑 decode tile。
//                   抢占 != 退出。
//
// ============ 伪代码里看不到、但不做就不工作的几点(都是实际踩出来的)============
//
//  1. 【认领必须每 CTA 一次,不是每线程一次】
//     第一版漏了这条:1020 CTA x 256 线程 = 26 万线程同时 atomicAdd 同一地址,
//     争用把 1 ms 的活拖成 15 ms,tile 计数还被瞬间耗尽。
//     正确结构:线程 0 认领 -> 共享内存广播 -> 整块协作算这个 tile。
//
//  2. 【内存要分两块】tile 认领的原子计数器放**显存**;只有 host<->device 的
//     标志位放 mapped pinned 主机内存。把 atomic 打在零拷贝主机内存上,每次要过
//     PCIe,而且普通 atomic* 在主机内存上不保证跨设备一致(需 atomicAdd_system)。
//
//  3. host 要让**正在运行的 kernel** 看见标志 -> mapped pinned + volatile 读,
//     否则会被缓存或提升到寄存器。
//
//  4. device 置完成标志前后要 __threadfence_system(),否则 host 可能先看到标志、
//     后看到数据。
//
//  5. 标志只在 tile 边界读一次,绝不能进内循环 —— 几百个 CTA 以 µs 周期锤同一
//     地址会把同 SM 的 decode tile 饿死(观察者效应)。
//
//  6. 抢占请求被领走后立刻停止争抢那个计数器(先读再 CAS)。
//
//  7. prefill 必须真正占满所有 SM 槽位,否则 decode 直接找空位插进去,
//     测出来的"隔离度"是假的。
//
//  8. host 等待必须有超时。无超时自旋一旦 device 没置标志就是永久挂死。

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {                        \
        printf("CUDA error: %s  (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        exit(1); } } while (0)

// ---- 显存:热路径的原子计数器 ----
struct Work {
    int prefill_cursor;   // atomic
    int decode_claimed;   // atomic 0/1
    int tiles_run;        // atomic 统计
};

// ---- mapped pinned 主机内存:只放标志 ----
struct Flags {
    int preempt;      // host -> device
    int shutdown;     // host -> device
    int decode_done;  // device -> host
};

__device__ __forceinline__ float fake_tile(long long iters, float seed)
{
    float x = seed;
#pragma unroll 1
    for (long long i = 0; i < iters; ++i) x = fmaf(x, 1.0000001f, 1e-7f);
    return x;
}

// ================= A) 流优先级基线 =================
__global__ void prefill_kernel(long long iters, float* sink)
{
    float v = fake_tile(iters, threadIdx.x * 1e-3f);
    if (v == 12345.678f) sink[0] = v;
}
__global__ void decode_kernel(long long iters, float* sink)
{
    float v = fake_tile(iters, 1.0f);
    if (v == 12345.678f) sink[1] = v;
}

// ================= B) 持久 kernel + tile 边界抢占 =================
__global__ void persistent_kernel(Work* w, Flags* f, int n_prefill_tiles,
                                  long long tile_iters, float* sink)
{
    volatile int* p_preempt  = &f->preempt;
    volatile int* p_shutdown = &f->shutdown;

    __shared__ int s_tile;
    __shared__ int s_is_decode;
    float acc = 0.f;

    while (true) {
        // ---------- tile 边界:唯一的决策点,且只有线程 0 认领 ----------
        if (threadIdx.x == 0) {
            int tile = -1, isd = 0;
            if (*p_preempt && w->decode_claimed == 0) {          // 先读再 CAS,少打原子
                if (atomicCAS(&w->decode_claimed, 0, 1) == 0) {  // 原子在显存上
                    tile = 0; isd = 1;
                }
            }
            if (tile < 0) {
                int q = atomicAdd(&w->prefill_cursor, 1);
                if (q < n_prefill_tiles) tile = q;
            }
            s_tile = tile; s_is_decode = isd;
        }
        __syncthreads();
        const int tile = s_tile, isd = s_is_decode;

        if (tile < 0) {                 // 没活了
            if (*p_shutdown) break;
            __nanosleep(2000);          // 空转退让
            __syncthreads();
            continue;
        }

        // ---------- 整块协作算这块 tile ----------
        acc += fake_tile(tile_iters, 1.0f + tile * 1e-4f);
        __syncthreads();

        if (threadIdx.x == 0) {
            if (isd) {
                __threadfence_system();           // 先让 tile 的写可见
                atomicExch(&f->decode_done, 1);   // 再置完成标志(主机内存)
                __threadfence_system();
            }
            atomicAdd(&w->tiles_run, 1);
        }
    }
    if (acc == 12345.678f) sink[2] = acc;
}

static double calibrate_us_per_iter(float* sink, int blocks, int threads)
{
    const long long probe = 20000000LL;
    prefill_kernel<<<blocks, threads>>>(1000000LL, sink);   // 预热
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    prefill_kernel<<<blocks, threads>>>(probe, sink);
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
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, persistent_kernel, threads, 0));
    if (bps < 1) bps = 1;
    const int blocks = prop.multiProcessorCount * bps;

    printf("GPU        : %s  sm_%d%d  %d SM\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("占用       : %d blocks/SM  ->  %d CTA(占满槽位)\n", bps, blocks);

    float* sink = nullptr; CK(cudaMalloc(&sink, 16 * sizeof(float)));
    double upi = calibrate_us_per_iter(sink, blocks, threads);
    printf("标定       : 1 iter = %.6g us   (%.0f iters ≈ 1 ms)\n", upi, 1000.0 / upi);

    Work* d_work = nullptr; CK(cudaMalloc(&d_work, sizeof(Work)));
    Flags* h_flags = nullptr; Flags* d_flags = nullptr;
    CK(cudaHostAlloc(&h_flags, sizeof(Flags), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&d_flags, h_flags, 0));

    int lo = 0, hi = 0; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    cudaStream_t s_low, s_high;
    CK(cudaStreamCreateWithPriority(&s_low,  cudaStreamNonBlocking, lo));
    CK(cudaStreamCreateWithPriority(&s_high, cudaStreamNonBlocking, hi));
    printf("流优先级   : low=%d  high=%d\n", lo, hi);

    const double tile_us   = 50.0;
    const long long tile_i = (long long)(tile_us / upi);
    const double dec_us    = 20.0;
    const long long dec_i  = (long long)(dec_us / upi);
    printf("tile 时长  : %.0f us    decode tile 计算量: %.0f us\n\n", tile_us, dec_us);

    printf("%-13s %20s %26s\n", "prefill 总长", "A) 流优先级", "B) 持久kernel+tile抢占");
    printf("%s\n", "--------------------------------------------------------------------");

    const double sweep[] = {1.0, 2.0, 5.0, 10.0};
    for (double ms : sweep) {
        // ---------- A) 流优先级 ----------
        long long it = (long long)(ms * 1000.0 / upi);
        CK(cudaDeviceSynchronize());
        prefill_kernel<<<blocks, threads, 0, s_low>>>(it, sink);
        busy_wait_us(ms * 300.0);
        auto a0 = std::chrono::steady_clock::now();
        decode_kernel<<<1, threads, 0, s_high>>>(dec_i, sink);
        CK(cudaStreamSynchronize(s_high));
        auto a1 = std::chrono::steady_clock::now();
        double a_us = std::chrono::duration<double, std::micro>(a1 - a0).count();
        CK(cudaStreamSynchronize(s_low));

        // ---------- B) 持久 kernel + tile 边界抢占 ----------
        // 每 CTA 认领一次,所以总 tile 数 = 目标时长/tile 时长 x CTA 数
        int n_tiles = (int)(ms * 1000.0 / tile_us) * blocks;
        Work hw = {0, 0, 0};
        CK(cudaMemcpy(d_work, &hw, sizeof(Work), cudaMemcpyHostToDevice));
        h_flags->preempt = 0; h_flags->shutdown = 0; h_flags->decode_done = 0;
        CK(cudaDeviceSynchronize());

        persistent_kernel<<<blocks, threads, 0, s_low>>>(d_work, d_flags, n_tiles, tile_i, sink);
        busy_wait_us(ms * 300.0);

        auto b0 = std::chrono::steady_clock::now();
        h_flags->preempt = 1;                                  // <<< 抢占请求
        bool ok = false;
        auto deadline = b0 + std::chrono::seconds(20);          // 必须有超时
        while (std::chrono::steady_clock::now() < deadline) {
            if (h_flags->decode_done) { ok = true; break; }
        }
        auto b1 = std::chrono::steady_clock::now();
        double b_us = std::chrono::duration<double, std::micro>(b1 - b0).count();

        h_flags->shutdown = 1;
        CK(cudaDeviceSynchronize());

        if (ok) printf("%-13.1f %17.1f us %23.1f us\n", ms, a_us, b_us);
        else    printf("%-13.1f %17.1f us %23s\n",      ms, a_us, "超时");
    }
    printf("%s\n", "--------------------------------------------------------------------");
    printf("\n判据:A 随 prefill 变长而线性增长;B 恒定在约一个 tile(%.0f us)。\n", tile_us);

    CK(cudaFreeHost(h_flags)); CK(cudaFree(d_work)); CK(cudaFree(sink));
    return 0;
}
