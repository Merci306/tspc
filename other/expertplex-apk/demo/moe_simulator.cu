// MoE routing simulation + grouped GEMM tile scheduling
// Models the ExpertPlex scenario: multiple experts with varying token counts,
// grouped into tiles for the persistent kernel.
//
// Key metrics:
//   - Load imbalance across experts
//   - Tile fragmentation (wasted compute in partial tiles)
//   - Comparison: per-expert launch vs grouped persistent

#include "common.cuh"
#include <algorithm>
#include <vector>
#include <numeric>
#include <random>

struct ExpertInfo {
    int expert_id;
    int num_tokens;     // tokens routed to this expert
    int hidden_dim;
    int intermediate;   // FFN intermediate dim
};

struct MoEConfig {
    int num_experts;
    int top_k;
    int hidden_dim;
    int intermediate;
    int total_tokens;   // batch * seq_len
};

// Simulate top-k routing with Zipf-like distribution (realistic MoE load imbalance)
std::vector<ExpertInfo> simulate_routing(const MoEConfig& cfg, float zipf_s = 1.0f) {
    std::mt19937 rng(42);

    // Zipf weights for expert popularity
    std::vector<float> weights(cfg.num_experts);
    for (int i = 0; i < cfg.num_experts; i++)
        weights[i] = 1.0f / powf((float)(i + 1), zipf_s);

    float sum = std::accumulate(weights.begin(), weights.end(), 0.0f);
    for (auto& w : weights) w /= sum;

    // Route each token to top_k experts
    std::vector<int> token_counts(cfg.num_experts, 0);
    std::discrete_distribution<> dist(weights.begin(), weights.end());

    for (int t = 0; t < cfg.total_tokens; t++) {
        std::vector<int> selected;
        while ((int)selected.size() < cfg.top_k) {
            int e = dist(rng);
            if (std::find(selected.begin(), selected.end(), e) == selected.end()) {
                selected.push_back(e);
                token_counts[e]++;
            }
        }
    }

    std::vector<ExpertInfo> experts(cfg.num_experts);
    for (int i = 0; i < cfg.num_experts; i++) {
        experts[i].expert_id = i;
        experts[i].num_tokens = token_counts[i];
        experts[i].hidden_dim = cfg.hidden_dim;
        experts[i].intermediate = cfg.intermediate;
    }
    return experts;
}

// Generate tiles for grouped GEMM (APK approach)
int generate_grouped_tiles(
    const std::vector<ExpertInfo>& experts,
    OperationQueue* queue,
    OpType type)
{
    int total_tiles = 0;
    for (auto& e : experts) {
        if (e.num_tokens == 0) continue;

        int m_tiles = div_ceil(e.num_tokens, TILE_M);
        int n_tiles = div_ceil(e.intermediate, TILE_N);

        for (int mi = 0; mi < m_tiles; mi++) {
            for (int ni = 0; ni < n_tiles; ni++) {
                TileDesc t;
                t.type = type;
                t.request_id = e.expert_id;
                t.m_start = mi * TILE_M;
                t.n_start = ni * TILE_N;
                t.k_dim = e.hidden_dim;
                t.m_tiles = m_tiles;
                t.n_tiles = n_tiles;
                queue->push(t);
                total_tiles++;
            }
        }
    }
    return total_tiles;
}

// Per-expert GEMM launch (baseline: one kernel per expert)
__global__ void per_expert_gemm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x % TILE_N;
    int ty = threadIdx.x / TILE_N;

    int m_start = by * TILE_M;
    int n_start = bx * TILE_N;

    __shared__ float smem_A[TILE_M][TILE_K];
    __shared__ float smem_B[TILE_K][TILE_N];

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        for (int i = threadIdx.x; i < TILE_M * TILE_K; i += blockDim.x) {
            int r = i / TILE_K, c = i % TILE_K;
            int gr = m_start + r, gc = k0 + c;
            smem_A[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        for (int i = threadIdx.x; i < TILE_K * TILE_N; i += blockDim.x) {
            int r = i / TILE_N, c = i % TILE_N;
            int gr = k0 + r, gc = n_start + c;
            smem_B[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        if (ty < TILE_M && tx < TILE_N)
            for (int kk = 0; kk < TILE_K; kk++)
                acc += smem_A[ty][kk] * smem_B[kk][tx];
        __syncthreads();
    }

    int gr = m_start + ty, gc = n_start + tx;
    if (ty < TILE_M && tx < TILE_N && gr < M && gc < N)
        C[gr * N + gc] = acc;
}

int main() {
    int dev;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    printf("========================================\n");
    printf("MoE Routing Simulation\n");
    printf("Device: %s (sm_%d%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("========================================\n\n");

    // Qwen3.8-27B-like config: 128 experts, top-2
    MoEConfig configs[] = {
        {64,  2, 3584, 2560, 2048},  // DeepSeek-V3 like
        {128, 2, 3584, 2560, 2048},  // Large MoE
        {8,   2, 4096, 11008, 512},  // Mixtral-like
    };

    const char* config_names[] = {
        "DeepSeek-V3-like (64E, top2)",
        "Large MoE (128E, top2)",
        "Mixtral-like (8E, top2)",
    };

    for (int ci = 0; ci < 3; ci++) {
        auto& cfg = configs[ci];
        printf("--- %s ---\n", config_names[ci]);
        printf("Experts=%d, top_k=%d, tokens=%d, H=%d, FFN=%d\n",
               cfg.num_experts, cfg.top_k, cfg.total_tokens,
               cfg.hidden_dim, cfg.intermediate);

        auto experts = simulate_routing(cfg);

        // Statistics
        std::vector<int> counts;
        for (auto& e : experts) counts.push_back(e.num_tokens);
        std::sort(counts.begin(), counts.end());

        int active = 0;
        for (auto c : counts) if (c > 0) active++;

        printf("Active experts: %d / %d\n", active, cfg.num_experts);
        printf("Token distribution: min=%d, median=%d, max=%d\n",
               counts.front(), counts[counts.size()/2], counts.back());

        float mean = (float)std::accumulate(counts.begin(), counts.end(), 0) / counts.size();
        float variance = 0;
        for (auto c : counts) variance += (c - mean) * (c - mean);
        variance /= counts.size();
        printf("Load imbalance (CV): %.2f\n", sqrtf(variance) / mean);

        // Count tiles
        int total_tiles = 0;
        int wasted_elements = 0;
        for (auto& e : experts) {
            if (e.num_tokens == 0) continue;
            int m_tiles = div_ceil(e.num_tokens, TILE_M);
            int n_tiles = div_ceil(e.intermediate, TILE_N);
            total_tiles += m_tiles * n_tiles;
            int padded_m = m_tiles * TILE_M;
            wasted_elements += (padded_m - e.num_tokens) * e.intermediate;
        }
        int total_elements = 0;
        for (auto& e : experts) total_elements += e.num_tokens * e.intermediate;
        float waste_pct = 100.0f * wasted_elements / (total_elements + wasted_elements);

        printf("Total tiles: %d\n", total_tiles);
        printf("Tile waste (padding): %.1f%%\n", waste_pct);

        // Kernel launch comparison
        printf("\nKernel launches:\n");
        printf("  Per-expert: %d launches (one per active expert)\n", active);
        printf("  Grouped APK: 1 persistent launch (%d tiles in queue)\n", total_tiles);

        // Estimated overhead
        float launch_overhead_us = 5.0f; // typical kernel launch ~5 us
        printf("  Per-expert launch overhead: %.0f us\n", active * launch_overhead_us);
        printf("  APK: ~0 us (persistent, no re-launch)\n");

        // Benchmark: per-expert vs grouped (using dummy GEMM)
        float* d_A, *d_B, *d_C;
        int max_tokens = counts.back();
        int all_tokens_alloc = 0;
        for (auto& e : experts) all_tokens_alloc += e.num_tokens;
        int alloc_m = (all_tokens_alloc > max_tokens) ? all_tokens_alloc : max_tokens;
        CHECK_CUDA(cudaMalloc(&d_A, sizeof(float) * alloc_m * cfg.hidden_dim));
        CHECK_CUDA(cudaMalloc(&d_B, sizeof(float) * cfg.hidden_dim * cfg.intermediate));
        CHECK_CUDA(cudaMalloc(&d_C, sizeof(float) * alloc_m * cfg.intermediate));

        cudaStream_t stream;
        CHECK_CUDA(cudaStreamCreate(&stream));

        // Warmup
        dim3 g(div_ceil(cfg.intermediate, TILE_N), div_ceil(max_tokens, TILE_M));
        per_expert_gemm<<<g, 128, 0, stream>>>(d_A, d_B, d_C,
            max_tokens, cfg.intermediate, cfg.hidden_dim);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Per-expert launch
        cudaEvent_t t0, t1;
        CHECK_CUDA(cudaEventCreate(&t0));
        CHECK_CUDA(cudaEventCreate(&t1));

        CHECK_CUDA(cudaEventRecord(t0, stream));
        for (auto& e : experts) {
            if (e.num_tokens == 0) continue;
            dim3 grid(div_ceil(e.intermediate, TILE_N), div_ceil(e.num_tokens, TILE_M));
            per_expert_gemm<<<grid, 128, 0, stream>>>(
                d_A, d_B, d_C, e.num_tokens, e.intermediate, e.hidden_dim);
        }
        CHECK_CUDA(cudaEventRecord(t1, stream));
        CHECK_CUDA(cudaEventSynchronize(t1));

        float per_expert_ms;
        CHECK_CUDA(cudaEventElapsedTime(&per_expert_ms, t0, t1));
        printf("\nActual per-expert serial: %.3f ms\n", per_expert_ms);

        // Single grouped launch (all tokens concatenated, one big GEMM)
        int all_tokens = 0;
        for (auto& e : experts) all_tokens += e.num_tokens;

        CHECK_CUDA(cudaEventRecord(t0, stream));
        dim3 grid_grouped(div_ceil(cfg.intermediate, TILE_N), div_ceil(all_tokens, TILE_M));
        per_expert_gemm<<<grid_grouped, 128, 0, stream>>>(
            d_A, d_B, d_C, all_tokens, cfg.intermediate, cfg.hidden_dim);
        CHECK_CUDA(cudaEventRecord(t1, stream));
        CHECK_CUDA(cudaEventSynchronize(t1));

        float grouped_ms;
        CHECK_CUDA(cudaEventElapsedTime(&grouped_ms, t0, t1));
        printf("Single grouped GEMM: %.3f ms (%.1fx speedup)\n",
               grouped_ms, per_expert_ms / grouped_ms);

        CHECK_CUDA(cudaEventDestroy(t0));
        CHECK_CUDA(cudaEventDestroy(t1));
        CHECK_CUDA(cudaStreamDestroy(stream));
        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));

        printf("\n");
    }

    return 0;
}
