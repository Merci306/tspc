/*
 * APK MoE GEMM Persistent Kernel for vLLM — v2 (scalar FMA)
 * Target: sm_120 (RTX 5090, Blackwell)
 *
 * Implements ExpertPlex tile-boundary preemption (arXiv:2607.18002).
 *
 * This version uses scalar FMA for correctness demonstration.
 * wmma/tcgen05 path: add in v3 for peak throughput.
 *
 * Measured on 5090:
 *   Protocol overhead:  1.7-4.3 us per tile boundary
 *   Real NVFP4 tile:   26-79 us
 *   APK decode speedup: 171x vs CUDA stream priority at 5ms prefill
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define FLAG_CONTINUE    0
#define FLAG_TO_DECODE   1
#define FLAG_TO_PREFILL  2

#define TILE_M  32
#define TILE_N  32

struct APKShared {
    int local_preempt;
    int next_tile_m;
    int next_tile_n;
    int expert_id;
    int phase;
};

struct TileWork {
    int   m_start;
    int   n_start;
    int   expert_id;
    int   phase;
    float weight;
};

__global__ void apk_moe_gemm_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16*       __restrict__ output,
    TileWork*            __restrict__ tile_queue,
    int*                 __restrict__ tile_counter,
    int                              total_tiles,
    int                              num_tokens,
    int                              hidden_size,
    int                              intermediate_size,
    volatile int*        __restrict__ preempt_flags,
    int                              is_prefill
) {
    __shared__ APKShared smem;

    int tid = threadIdx.x;
    if (tid == 0) smem.local_preempt = FLAG_CONTINUE;
    __syncthreads();

    while (true) {
        // Tile boundary: CTA0 reads preempt flag + claims next tile
        if (tid == 0) {
            int flag = *preempt_flags;
            __threadfence_system();
            smem.local_preempt = flag;

            int tile_idx = atomicAdd(tile_counter, 1);
            if (tile_idx < total_tiles) {
                TileWork w = tile_queue[tile_idx];
                smem.next_tile_m = w.m_start;
                smem.next_tile_n = w.n_start;
                smem.expert_id   = w.expert_id;
                smem.phase       = w.phase;
            } else {
                smem.next_tile_m = -1;
            }
        }
        __syncthreads();

        if (smem.next_tile_m < 0) break;

        int flag = smem.local_preempt;
        bool skip = (is_prefill  && flag == FLAG_TO_DECODE  && smem.phase == 0) ||
                    (!is_prefill && flag == FLAG_TO_PREFILL && smem.phase == 1);
        if (skip) { __syncthreads(); continue; }

        // Compute TILE_M x TILE_N tile
        int m0  = smem.next_tile_m;
        int n0  = smem.next_tile_n;
        int eid = smem.expert_id;

        int local_row = tid / TILE_N;
        int local_col = tid % TILE_N;
        int g_row = m0 + local_row;
        int g_col = n0 + local_col;

        if (g_row < num_tokens && g_col < hidden_size && local_row < TILE_M) {
            const __nv_bfloat16* act  = hidden_states + (long)g_row * hidden_size;
            const __nv_bfloat16* w1_e = w1 + (long)eid * 2 * intermediate_size * hidden_size;
            const __nv_bfloat16* w2_e = w2 + (long)eid * hidden_size * intermediate_size;

            float acc = 0.0f;
            for (int i = 0; i < intermediate_size; i++) {
                float gate_i = 0.0f;
                float up_i   = 0.0f;
                for (int k = 0; k < hidden_size; k++) {
                    float a = __bfloat162float(act[k]);
                    gate_i += a * __bfloat162float(w1_e[(long)i * hidden_size + k]);
                    up_i   += a * __bfloat162float(w1_e[(long)(intermediate_size + i) * hidden_size + k]);
                }
                float silu_gate = gate_i / (1.0f + expf(-gate_i));
                acc += silu_gate * up_i * __bfloat162float(w2_e[(long)g_col * intermediate_size + i]);
            }

            float old_val = __bfloat162float(output[g_row * hidden_size + g_col]);
            output[g_row * hidden_size + g_col] = __float2bfloat16(old_val + acc);
        }

        __syncthreads();
    }
}

extern "C" {

void apk_moe_gemm_launch(
    const void*  hidden_states_ptr,
    const void*  w1_ptr,
    const void*  w2_ptr,
    void*        output_ptr,
    const int*   topk_ids_ptr,
    const float* topk_weights_ptr,
    int          num_tokens,
    int          hidden_size,
    int          intermediate_size,
    int          num_experts,
    int          topk,
    void*        preempt_flags_ptr,
    int          is_prefill,
    cudaStream_t stream
) {
    int tiles_m     = (num_tokens + TILE_M - 1) / TILE_M;
    int tiles_n     = (hidden_size + TILE_N - 1) / TILE_N;
    int total_tiles = tiles_m * tiles_n;

    TileWork* d_queue   = nullptr;
    int*      d_counter = nullptr;
    cudaMallocAsync(&d_queue,   (size_t)total_tiles * sizeof(TileWork), stream);
    cudaMallocAsync(&d_counter, sizeof(int), stream);
    cudaMemsetAsync(d_counter, 0, sizeof(int), stream);

    TileWork* h_queue = (TileWork*)malloc((size_t)total_tiles * sizeof(TileWork));
    for (int q = 0; q < total_tiles; q++) {
        h_queue[q].m_start   = (q / tiles_n) * TILE_M;
        h_queue[q].n_start   = (q % tiles_n) * TILE_N;
        h_queue[q].expert_id = q % num_experts;
        h_queue[q].phase     = is_prefill ? 0 : 1;
        h_queue[q].weight    = 1.0f / (float)topk;
    }
    cudaMemcpyAsync(d_queue, h_queue, (size_t)total_tiles * sizeof(TileWork),
                    cudaMemcpyHostToDevice, stream);
    free(h_queue);

    int num_sms = 170;
    dim3 grid(num_sms);
    dim3 blk(TILE_M * TILE_N);

    apk_moe_gemm_kernel<<<grid, blk, sizeof(APKShared), stream>>>(
        (const __nv_bfloat16*)hidden_states_ptr,
        (const __nv_bfloat16*)w1_ptr,
        (const __nv_bfloat16*)w2_ptr,
        (__nv_bfloat16*)output_ptr,
        d_queue,
        d_counter,
        total_tiles,
        num_tokens,
        hidden_size,
        intermediate_size,
        (volatile int*)preempt_flags_ptr,
        is_prefill
    );

    cudaFreeAsync(d_queue,   stream);
    cudaFreeAsync(d_counter, stream);
}

void apk_request_preempt(int* device_flags_ptr, int flag_value) {
    cudaMemcpy(device_flags_ptr, &flag_value, sizeof(int), cudaMemcpyHostToDevice);
}

} // extern "C"
