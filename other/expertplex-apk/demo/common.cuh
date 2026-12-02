#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cooperative_groups.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

enum class OpType : int { PREFILL = 0, DECODE = 1, NONE = 2 };

struct TileDesc {
    OpType type;
    int    request_id;
    int    m_start;
    int    n_start;
    int    k_dim;
    int    m_tiles;
    int    n_tiles;
};

struct alignas(64) OperationQueue {
    cuda::atomic<int, cuda::thread_scope_device> claim_idx;
    cuda::atomic<int, cuda::thread_scope_system> count;
    static constexpr int CAPACITY = 8192;
    TileDesc tiles[CAPACITY];

    __host__ void reset() {
        claim_idx.store(0, cuda::memory_order_relaxed);
        count.store(0, cuda::memory_order_relaxed);
    }

    __host__ void push(const TileDesc& t) {
        int idx = count.load(cuda::memory_order_relaxed);
        if (idx >= CAPACITY) return;
        tiles[idx] = t;
        count.store(idx + 1, cuda::memory_order_release);
    }

    __device__ bool pop(TileDesc& t) {
        int idx = claim_idx.fetch_add(1, cuda::memory_order_relaxed);
        if (idx >= count.load(cuda::memory_order_acquire)) return false;
        t = tiles[idx];
        return true;
    }
};

struct alignas(64) PreemptSignal {
    cuda::atomic<int, cuda::thread_scope_system>  pp;
    cuda::atomic<int, cuda::thread_scope_device>  p_cluster[32];
    volatile int p_smem_mirror[32];

    __host__ void reset() {
        pp.store(0, cuda::memory_order_relaxed);
        for (int i = 0; i < 32; i++) {
            p_cluster[i].store(0, cuda::memory_order_relaxed);
            p_smem_mirror[i] = 0;
        }
    }

    __host__ void preempt() {
        pp.store(1, cuda::memory_order_release);
    }

    __host__ void clear() {
        pp.store(0, cuda::memory_order_release);
        for (int i = 0; i < 32; i++)
            p_cluster[i].store(0, cuda::memory_order_relaxed);
    }
};

struct BenchResult {
    float decode_p50_us;
    float decode_p99_us;
    float prefill_tput_tflops;
    float preempt_latency_us;
    float overhead_pct;
};

inline int div_ceil(int a, int b) { return (a + b - 1) / b; }

#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_N
#define TILE_N 64
#endif
#ifndef TILE_K
#define TILE_K 32
#endif
static constexpr int WARPS_PER_CTA = 4;
// SMEM usage: TILE_M*TILE_K*4 + TILE_K*TILE_N*4 bytes
// 64*32*4 + 32*64*4 = 8KB + 8KB = 16KB (fits 48KB sm_110 limit)
// For 5090: compile with -DTILE_M=128 -DTILE_N=128 -DTILE_K=64 (64KB, needs setattr)
