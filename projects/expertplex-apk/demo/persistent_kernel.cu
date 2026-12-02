// APK: Adaptive Persistent Kernel — tile-level time-multiplexing GEMM
//
// Core idea from ExpertPlex: persistent kernel that processes GEMM tiles
// from two priority queues (decode=high, prefill=low). At each tile boundary
// (no live accumulator/TMA/SMEM state), the kernel checks the preemption
// signal and can switch operation type with ZERO checkpoint/restore cost.
//
// This file: simplified persistent GEMM that demonstrates:
//   1. Persistent CTA grid (one CTA per SM, runs until exit signal)
//   2. Dual-queue tile scheduling (decode priority > prefill)
//   3. Tile-level preemption check at zero-state boundaries
//   4. Per-tile timing for overhead measurement

#include "common.cuh"

// Per-CTA tile execution statistics
struct alignas(64) CTAStats {
    cuda::atomic<int, cuda::thread_scope_device> prefill_tiles;
    cuda::atomic<int, cuda::thread_scope_device> decode_tiles;
    cuda::atomic<int, cuda::thread_scope_device> idle_cycles;
    uint64_t last_preempt_check_time;
};

// Simplified GEMM tile: C[m_start:m_start+TILE_M, n_start:n_start+TILE_N] += A * B
// Uses shared memory double buffering but NO persistent accumulator across tiles
__device__ void execute_gemm_tile(
    const float* __restrict__ A,    // [M, K]
    const float* __restrict__ B,    // [K, N]
    float*       __restrict__ C,    // [M, N]
    int M, int N, int K,
    int m_start, int n_start)
{
    // Tile-local accumulator — lives and dies within this function
    // This is the KEY ExpertPlex insight: no state crosses tile boundaries
    __shared__ float smem_A[TILE_M][TILE_K];
    __shared__ float smem_B[TILE_K][TILE_N];

    int tx = threadIdx.x % TILE_N;
    int ty = threadIdx.x / TILE_N;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        // Load A tile
        for (int i = threadIdx.x; i < TILE_M * TILE_K; i += blockDim.x) {
            int r = i / TILE_K, c = i % TILE_K;
            int gr = m_start + r, gc = k0 + c;
            smem_A[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        // Load B tile
        for (int i = threadIdx.x; i < TILE_K * TILE_N; i += blockDim.x) {
            int r = i / TILE_N, c = i % TILE_N;
            int gr = k0 + r, gc = n_start + c;
            smem_B[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        // Compute
        if (ty < TILE_M && tx < TILE_N) {
            for (int kk = 0; kk < TILE_K; kk++)
                acc += smem_A[ty][kk] * smem_B[kk][tx];
        }
        __syncthreads();
    }

    // Write back — tile-local, no cross-tile accumulation
    int gr = m_start + ty, gc = n_start + tx;
    if (ty < TILE_M && tx < TILE_N && gr < M && gc < N) {
        atomicAdd(&C[gr * N + gc], acc);
    }
}

// The persistent kernel: each CTA loops pulling tiles from queues
__global__ void apk_persistent_gemm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float*       __restrict__ C,
    int M, int N, int K,
    OperationQueue* __restrict__ decode_q,
    OperationQueue* __restrict__ prefill_q,
    PreemptSignal*  __restrict__ signal,
    CTAStats*       __restrict__ stats,
    cuda::atomic<int, cuda::thread_scope_system>* __restrict__ exit_flag,
    uint64_t* __restrict__ tile_timestamps,  // per-tile start/end times
    int max_tiles)
{
    int cta_id = blockIdx.x;
    int tile_count = 0;

    __shared__ int s_got_tile;
    __shared__ TileDesc s_tile;

    while (true) {
        __syncthreads();

        if (threadIdx.x == 0) {
            s_got_tile = 0;

            // Check exit
            if (exit_flag->load(cuda::memory_order_acquire)) {
                s_tile.type = OpType::NONE;
                s_got_tile = -1; // signal exit
            } else {
                // Check preemption
                int preempted = signal->p_cluster[cta_id % 32].load(cuda::memory_order_acquire);

                // Priority: decode > prefill
                TileDesc t;
                bool got = decode_q->pop(t);
                if (!got && !preempted)
                    got = prefill_q->pop(t);

                if (got) {
                    s_tile = t;
                    s_got_tile = 1;
                } else {
                    stats[cta_id].idle_cycles.fetch_add(1, cuda::memory_order_relaxed);
                }
            }
        }

        __syncthreads();

        if (s_got_tile == -1) break; // exit

        if (s_got_tile == 0) {
            __nanosleep(100);
            continue;
        }

        TileDesc tile = s_tile;

        // Record timestamp
        uint64_t t_start;
        if (threadIdx.x == 0)
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));

        // Execute tile — all state is tile-local
        execute_gemm_tile(A, B, C, M, N, K, tile.m_start, tile.n_start);

        uint64_t t_end;
        if (threadIdx.x == 0) {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));

            int idx = cta_id * (max_tiles / gridDim.x) + tile_count;
            if (idx < max_tiles) {
                tile_timestamps[idx * 2] = t_start;
                tile_timestamps[idx * 2 + 1] = t_end;
            }

            if (tile.type == OpType::DECODE)
                stats[cta_id].decode_tiles.fetch_add(1, cuda::memory_order_relaxed);
            else
                stats[cta_id].prefill_tiles.fetch_add(1, cuda::memory_order_relaxed);
        }
        tile_count++;
    }
}

// Host-side: submit tiles to queues and launch persistent kernel
struct APKContext {
    OperationQueue *decode_q, *prefill_q;
    PreemptSignal  *signal;
    CTAStats       *stats;
    cuda::atomic<int, cuda::thread_scope_system> *exit_flag;
    uint64_t       *tile_timestamps;
    float          *d_A, *d_B, *d_C;
    int M, N, K;
    int num_sms;
    int max_tiles;
    cudaStream_t stream;

    void init(int m, int n, int k, int sms) {
        M = m; N = n; K = k; num_sms = sms;
        max_tiles = div_ceil(M, TILE_M) * div_ceil(N, TILE_N) * 4; // room for both queues

        CHECK_CUDA(cudaMallocManaged(&decode_q, sizeof(OperationQueue)));
        CHECK_CUDA(cudaMallocManaged(&prefill_q, sizeof(OperationQueue)));
        CHECK_CUDA(cudaMallocManaged(&signal, sizeof(PreemptSignal)));
        CHECK_CUDA(cudaMalloc(&stats, sizeof(CTAStats) * sms));
        CHECK_CUDA(cudaMallocManaged(&exit_flag, sizeof(cuda::atomic<int, cuda::thread_scope_system>)));
        CHECK_CUDA(cudaMalloc(&tile_timestamps, sizeof(uint64_t) * max_tiles * 2));

        CHECK_CUDA(cudaMalloc(&d_A, sizeof(float) * M * K));
        CHECK_CUDA(cudaMalloc(&d_B, sizeof(float) * K * N));
        CHECK_CUDA(cudaMalloc(&d_C, sizeof(float) * M * N));

        decode_q->reset();
        prefill_q->reset();
        signal->reset();
        CHECK_CUDA(cudaMemset(stats, 0, sizeof(CTAStats) * sms));
        exit_flag->store(0, cuda::memory_order_relaxed);

        CHECK_CUDA(cudaStreamCreate(&stream));
    }

    void submit_prefill_tiles(int m_dim, int n_dim) {
        for (int mi = 0; mi < m_dim; mi += TILE_M) {
            for (int ni = 0; ni < n_dim; ni += TILE_N) {
                TileDesc t;
                t.type = OpType::PREFILL;
                t.request_id = 0;
                t.m_start = mi;
                t.n_start = ni;
                t.k_dim = K;
                t.m_tiles = div_ceil(m_dim, TILE_M);
                t.n_tiles = div_ceil(n_dim, TILE_N);
                prefill_q->push(t);
            }
        }
    }

    void submit_decode_tiles(int m_dim, int n_dim) {
        for (int mi = 0; mi < m_dim; mi += TILE_M) {
            for (int ni = 0; ni < n_dim; ni += TILE_N) {
                TileDesc t;
                t.type = OpType::DECODE;
                t.request_id = 1;
                t.m_start = mi;
                t.n_start = ni;
                t.k_dim = K;
                t.m_tiles = div_ceil(m_dim, TILE_M);
                t.n_tiles = div_ceil(n_dim, TILE_N);
                decode_q->push(t);
            }
        }
    }

    void launch() {
        int threads = TILE_M; // must be >= TILE_M for smem load pattern
        if (threads < 128) threads = 128;
        apk_persistent_gemm<<<num_sms, threads, 0, stream>>>(
            d_A, d_B, d_C, M, N, K,
            decode_q, prefill_q, signal, stats, exit_flag,
            tile_timestamps, max_tiles);
    }

    void stop() {
        exit_flag->store(1, cuda::memory_order_release);
        CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    void print_stats() {
        CTAStats* h_stats = new CTAStats[num_sms];
        CHECK_CUDA(cudaMemcpy(h_stats, stats, sizeof(CTAStats) * num_sms, cudaMemcpyDeviceToHost));

        int total_decode = 0, total_prefill = 0;
        for (int i = 0; i < num_sms; i++) {
            int d = h_stats[i].decode_tiles.load(cuda::memory_order_relaxed);
            int p = h_stats[i].prefill_tiles.load(cuda::memory_order_relaxed);
            total_decode += d;
            total_prefill += p;
        }
        printf("Total decode tiles:  %d\n", total_decode);
        printf("Total prefill tiles: %d\n", total_prefill);
        delete[] h_stats;
    }

    void cleanup() {
        cudaStreamDestroy(stream);
        cudaFree(decode_q);
        cudaFree(prefill_q);
        cudaFree(signal);
        cudaFree(stats);
        cudaFree(exit_flag);
        cudaFree(tile_timestamps);
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
    }
};
