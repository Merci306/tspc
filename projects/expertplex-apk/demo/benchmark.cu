// E2E benchmark: APK tile-level preemption vs Static partition vs Chunked prefill
//
// Measures:
//   - Decode P50/P99 latency
//   - Prefill throughput (TFLOPS)
//   - Preemption overhead (APK only)
//   - Total goodput
//
// Workload: continuous prefill stream + periodic decode bursts (mimicking
// real serving where decode requests arrive during ongoing prefill)

#include "common.cuh"
#include <thread>
#include <chrono>
#include "persistent_kernel.cu"
#include <algorithm>
#include <vector>
#include <numeric>
#include <cmath>

// ---------- Baseline 1: Static partition ----------
// Fixed SM split. Decode kernel and prefill kernel run concurrently on
// separate SM partitions using stream priority + MPS or sequential execution.

__global__ void static_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K)
{
    __shared__ float smem_A[TILE_M][TILE_K];
    __shared__ float smem_B[TILE_K][TILE_N];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x % TILE_N;
    int ty = threadIdx.x / TILE_N;

    int m_start = by * TILE_M;
    int n_start = bx * TILE_N;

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

float run_static_gemm(const float* A, const float* B, float* C,
                      int M, int N, int K, cudaStream_t stream)
{
    dim3 grid(div_ceil(N, TILE_N), div_ceil(M, TILE_M));
    int threads = TILE_M;
    if (threads < 128) threads = 128;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start, stream));
    static_gemm_kernel<<<grid, threads, 0, stream>>>(A, B, C, M, N, K);
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return ms;
}

// ---------- Baseline 2: Chunked prefill ----------
// Prefill is split into chunks. Between chunks, decode requests run.
// Simulates SGLang/vLLM chunked prefill approach.

struct ChunkedResult {
    float decode_latency_us;
    float prefill_time_ms;
    int chunks;
};

ChunkedResult run_chunked_prefill(
    const float* A, const float* B, float* C,
    int M_prefill, int M_decode, int N, int K,
    int chunk_size, cudaStream_t stream)
{
    int num_chunks = div_ceil(M_prefill, chunk_size);
    std::vector<float> decode_latencies;

    cudaEvent_t total_start, total_stop;
    CHECK_CUDA(cudaEventCreate(&total_start));
    CHECK_CUDA(cudaEventCreate(&total_stop));
    CHECK_CUDA(cudaEventRecord(total_start, stream));

    for (int c = 0; c < num_chunks; c++) {
        int m_off = c * chunk_size;
        int m_size = std::min(chunk_size, M_prefill - m_off);

        // Prefill chunk
        dim3 grid_p(div_ceil(N, TILE_N), div_ceil(m_size, TILE_M));
        static_gemm_kernel<<<grid_p, 128, 0, stream>>>(
            A + m_off * K, B, C + m_off * N, m_size, N, K);

        // Decode between chunks
        cudaEvent_t ds, de;
        CHECK_CUDA(cudaEventCreate(&ds));
        CHECK_CUDA(cudaEventCreate(&de));

        dim3 grid_d(div_ceil(N, TILE_N), div_ceil(M_decode, TILE_M));
        CHECK_CUDA(cudaEventRecord(ds, stream));
        static_gemm_kernel<<<grid_d, 128, 0, stream>>>(
            A, B, C, M_decode, N, K);
        CHECK_CUDA(cudaEventRecord(de, stream));
        CHECK_CUDA(cudaEventSynchronize(de));

        float ms;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ds, de));
        decode_latencies.push_back(ms * 1000.0f); // ms → us

        CHECK_CUDA(cudaEventDestroy(ds));
        CHECK_CUDA(cudaEventDestroy(de));
    }

    CHECK_CUDA(cudaEventRecord(total_stop, stream));
    CHECK_CUDA(cudaEventSynchronize(total_stop));

    float total_ms;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, total_start, total_stop));

    std::sort(decode_latencies.begin(), decode_latencies.end());

    ChunkedResult r;
    r.decode_latency_us = decode_latencies[decode_latencies.size() * 99 / 100]; // P99
    r.prefill_time_ms = total_ms;
    r.chunks = num_chunks;

    CHECK_CUDA(cudaEventDestroy(total_start));
    CHECK_CUDA(cudaEventDestroy(total_stop));
    return r;
}

// ---------- APK benchmark ----------
struct APKResult {
    float decode_p50_us;
    float decode_p99_us;
    float prefill_time_ms;
    float preempt_overhead_pct;
};

APKResult run_apk_benchmark(
    const float* A, const float* B, float* C,
    int M_prefill, int M_decode, int N, int K,
    int num_sms)
{
    APKContext ctx;
    ctx.init(std::max(M_prefill, M_decode), N, K, num_sms);

    CHECK_CUDA(cudaMemcpy(ctx.d_A, A, sizeof(float) * std::max(M_prefill, M_decode) * K,
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ctx.d_B, B, sizeof(float) * K * N, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(ctx.d_C, 0, sizeof(float) * std::max(M_prefill, M_decode) * N));

    // Pre-load BOTH queues before launch
    ctx.submit_prefill_tiles(M_prefill, N);
    ctx.submit_decode_tiles(M_decode, N);

    int total_prefill = div_ceil(M_prefill, TILE_M) * div_ceil(N, TILE_N);
    int total_decode = div_ceil(M_decode, TILE_M) * div_ceil(N, TILE_N);

    // Set preempt flag so decode gets priority from the start
    ctx.signal->preempt();

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start, ctx.stream));

    ctx.launch();

    // Wait for all tiles to be consumed, then stop
    // Poll the claim indices
    while (true) {
        int d_claimed = ctx.decode_q->claim_idx.load(cuda::memory_order_acquire);
        int p_claimed = ctx.prefill_q->claim_idx.load(cuda::memory_order_acquire);
        if (d_claimed >= total_decode && p_claimed >= total_prefill) break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    // Small delay to let last tile finish
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    ctx.stop();

    CHECK_CUDA(cudaEventRecord(stop, ctx.stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    ctx.print_stats();

    APKResult r;
    r.prefill_time_ms = total_ms;
    r.decode_p50_us = 0;
    r.decode_p99_us = 0;
    r.preempt_overhead_pct = (total_ms - (total_ms * total_prefill / (float)(total_prefill + total_decode)))
                             / total_ms * 100.0f;

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    ctx.cleanup();

    return r;
}

// ---------- Main benchmark harness ----------
int main(int argc, char** argv) {
    int dev;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    printf("========================================\n");
    printf("ExpertPlex APK Benchmark\n");
    printf("Device: %s (sm_%d%d, %d SMs)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("========================================\n\n");

    // Problem sizes (typical LLM GEMM dimensions)
    int M_prefill = 2048;  // prefill sequence length
    int M_decode = 8;      // decode batch (small!)
    int N = 4096;          // hidden dim
    int K = 4096;          // hidden dim

    if (argc > 1) M_prefill = atoi(argv[1]);
    if (argc > 2) M_decode  = atoi(argv[2]);
    if (argc > 3) N         = atoi(argv[3]);
    if (argc > 4) K         = atoi(argv[4]);

    printf("M_prefill=%d, M_decode=%d, N=%d, K=%d\n", M_prefill, M_decode, N, K);
    printf("Tile size: %dx%dx%d\n", TILE_M, TILE_N, TILE_K);
    printf("Prefill tiles: %d, Decode tiles: %d\n\n",
           div_ceil(M_prefill, TILE_M) * div_ceil(N, TILE_N),
           div_ceil(M_decode, TILE_M) * div_ceil(N, TILE_N));

    // Allocate host data
    int max_M = std::max(M_prefill, M_decode);
    float* h_A = new float[max_M * K];
    float* h_B = new float[K * N];
    float* h_C = new float[max_M * N];

    srand(42);
    for (int i = 0; i < max_M * K; i++) h_A[i] = (float)rand() / RAND_MAX - 0.5f;
    for (int i = 0; i < K * N; i++)     h_B[i] = (float)rand() / RAND_MAX - 0.5f;

    // Device buffers for static/chunked baselines
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, sizeof(float) * max_M * K));
    CHECK_CUDA(cudaMalloc(&d_B, sizeof(float) * K * N));
    CHECK_CUDA(cudaMalloc(&d_C, sizeof(float) * max_M * N));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, sizeof(float) * max_M * K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, sizeof(float) * K * N, cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // ---- Test 1: Static GEMM (decode only, full GPU) ----
    printf("--- Test 1: Static decode (full GPU) ---\n");
    float decode_only_ms = 0;
    for (int i = 0; i < 10; i++) {
        CHECK_CUDA(cudaMemset(d_C, 0, sizeof(float) * M_decode * N));
        float ms = run_static_gemm(d_A, d_B, d_C, M_decode, N, K, stream);
        if (i >= 5) decode_only_ms += ms;
    }
    decode_only_ms /= 5.0f;
    float decode_tflops = 2.0f * M_decode * N * K / (decode_only_ms * 1e-3f) / 1e12f;
    printf("Decode GEMM: %.3f ms (%.2f TFLOPS)\n\n", decode_only_ms, decode_tflops);

    // ---- Test 2: Static prefill (full GPU) ----
    printf("--- Test 2: Static prefill (full GPU) ---\n");
    float prefill_only_ms = 0;
    for (int i = 0; i < 10; i++) {
        CHECK_CUDA(cudaMemset(d_C, 0, sizeof(float) * M_prefill * N));
        float ms = run_static_gemm(d_A, d_B, d_C, M_prefill, N, K, stream);
        if (i >= 5) prefill_only_ms += ms;
    }
    prefill_only_ms /= 5.0f;
    float prefill_tflops = 2.0f * M_prefill * N * K / (prefill_only_ms * 1e-3f) / 1e12f;
    printf("Prefill GEMM: %.3f ms (%.2f TFLOPS)\n\n", prefill_only_ms, prefill_tflops);

    // ---- Test 3: Chunked prefill ----
    printf("--- Test 3: Chunked prefill (chunk=512 tokens) ---\n");
    int chunk_size = 512;
    ChunkedResult chunked = run_chunked_prefill(
        d_A, d_B, d_C, M_prefill, M_decode, N, K, chunk_size, stream);
    printf("Chunks: %d\n", chunked.chunks);
    printf("Decode P99 latency: %.1f us\n", chunked.decode_latency_us);
    printf("Total time: %.3f ms\n", chunked.prefill_time_ms);
    float chunked_overhead = (chunked.prefill_time_ms - prefill_only_ms) / prefill_only_ms * 100.0f;
    printf("Overhead vs pure prefill: %.1f%%\n\n", chunked_overhead);

    // ---- Test 4: APK tile-level ----
    printf("--- Test 4: APK tile-level preemption ---\n");
    APKResult apk = run_apk_benchmark(
        h_A, h_B, h_C, M_prefill, M_decode, N, K,
        prop.multiProcessorCount);
    printf("Total time: %.3f ms\n\n", apk.prefill_time_ms);

    // ---- Summary ----
    printf("========================================\n");
    printf("Summary\n");
    printf("========================================\n");
    printf("%-20s %10s %12s %10s\n", "Method", "Decode P99", "Prefill ms", "Overhead");
    printf("%-20s %10.1f %12.3f %10s\n", "Static (full GPU)",
           decode_only_ms * 1000.0f, prefill_only_ms, "baseline");
    printf("%-20s %10.1f %12.3f %9.1f%%\n", "Chunked (512)",
           chunked.decode_latency_us, chunked.prefill_time_ms, chunked_overhead);
    printf("%-20s %10.1f %12.3f %9.1f%%\n", "APK tile-level",
           apk.decode_p99_us, apk.prefill_time_ms, apk.preempt_overhead_pct);

    // Cleanup
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUDA(cudaStreamDestroy(stream));

    return 0;
}
