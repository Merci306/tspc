// APK precision verification: compare APK output vs reference (static GEMM)
// Tile-level scheduling must not change numerical results.

#include "common.cuh"
#include "persistent_kernel.cu"
#include <cmath>
#include <algorithm>
#include <numeric>
#include <thread>
#include <chrono>

__global__ void ref_gemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float sA[TILE_M][TILE_K];
    __shared__ float sB[TILE_K][TILE_N];
    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x % TILE_N, ty = threadIdx.x / TILE_N;
    int m0 = by * TILE_M, n0 = bx * TILE_N;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        for (int i = threadIdx.x; i < TILE_M * TILE_K; i += blockDim.x) {
            int r = i / TILE_K, c = i % TILE_K;
            sA[r][c] = (m0+r < M && k0+c < K) ? A[(m0+r)*K + k0+c] : 0.f;
        }
        for (int i = threadIdx.x; i < TILE_K * TILE_N; i += blockDim.x) {
            int r = i / TILE_N, c = i % TILE_N;
            sB[r][c] = (k0+r < K && n0+c < N) ? B[(k0+r)*N + n0+c] : 0.f;
        }
        __syncthreads();
        if (ty < TILE_M && tx < TILE_N)
            for (int kk = 0; kk < TILE_K; kk++)
                acc += sA[ty][kk] * sB[kk][tx];
        __syncthreads();
    }
    if (ty < TILE_M && tx < TILE_N && m0+ty < M && n0+tx < N)
        C[(m0+ty)*N + n0+tx] = acc;
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("=== APK Precision Test ===\n");
    printf("Device: %s (%d SMs)\n\n", prop.name, prop.multiProcessorCount);

    const int M = 512, N = 1024, K = 512;
    const int elems_A = M * K, elems_B = K * N, elems_C = M * N;

    float *h_A = new float[elems_A];
    float *h_B = new float[elems_B];
    float *h_C_ref = new float[elems_C];
    float *h_C_apk = new float[elems_C];

    srand(42);
    for (int i = 0; i < elems_A; i++) h_A[i] = (float)rand() / RAND_MAX * 2.f - 1.f;
    for (int i = 0; i < elems_B; i++) h_B[i] = (float)rand() / RAND_MAX * 2.f - 1.f;

    // ---- Reference: static GEMM ----
    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, elems_A * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, elems_B * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C, elems_C * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_A, h_A, elems_A * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, elems_B * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_C, 0, elems_C * sizeof(float)));

    dim3 grid(div_ceil(N, TILE_N), div_ceil(M, TILE_M));
    ref_gemm<<<grid, 128>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_ref, d_C, elems_C * sizeof(float), cudaMemcpyDeviceToHost));
    printf("Reference GEMM done (%dx%dx%d = %d tiles)\n", M, N, K,
           div_ceil(M, TILE_M) * div_ceil(N, TILE_N));

    // ---- APK: persistent kernel ----
    APKContext ctx;
    ctx.init(M, N, K, prop.multiProcessorCount);
    CHECK_CUDA(cudaMemcpy(ctx.d_A, h_A, elems_A * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ctx.d_B, h_B, elems_B * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(ctx.d_C, 0, elems_C * sizeof(float)));

    ctx.submit_prefill_tiles(M, N);
    int total_tiles = div_ceil(M, TILE_M) * div_ceil(N, TILE_N);

    ctx.launch();
    while (ctx.prefill_q->claim_idx.load(cuda::memory_order_acquire) < total_tiles)
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ctx.stop();
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_apk, ctx.d_C, elems_C * sizeof(float), cudaMemcpyDeviceToHost));
    printf("APK GEMM done\n\n");

    // ---- Compare ----
    int exact_match = 0, ulp1 = 0, ulp2_4 = 0, big_diff = 0;
    float max_abs_err = 0, max_rel_err = 0;
    double sum_abs_err = 0;

    for (int i = 0; i < elems_C; i++) {
        float ref = h_C_ref[i], apk = h_C_apk[i];
        float abs_err = fabsf(ref - apk);
        float rel_err = (fabsf(ref) > 1e-8f) ? abs_err / fabsf(ref) : 0.f;

        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        sum_abs_err += abs_err;

        if (ref == apk) { exact_match++; }
        else {
            // ULP distance
            int32_t ri, ai;
            memcpy(&ri, &ref, 4);
            memcpy(&ai, &apk, 4);
            int32_t ulp = abs(ri - ai);
            if (ulp <= 1) ulp1++;
            else if (ulp <= 4) ulp2_4++;
            else big_diff++;
        }
    }

    printf("--- Element-wise comparison (%d elements) ---\n", elems_C);
    printf("Exact match:  %d (%.2f%%)\n", exact_match, 100.f * exact_match / elems_C);
    printf("Within 1 ULP: %d (%.2f%%)\n", ulp1, 100.f * ulp1 / elems_C);
    printf("Within 4 ULP: %d (%.2f%%)\n", ulp2_4, 100.f * ulp2_4 / elems_C);
    printf("Larger diff:  %d (%.2f%%)\n", big_diff, 100.f * big_diff / elems_C);
    printf("\n");
    printf("Max abs error: %.6e\n", max_abs_err);
    printf("Max rel error: %.6e\n", max_rel_err);
    printf("Avg abs error: %.6e\n", sum_abs_err / elems_C);

    if (exact_match == elems_C) {
        printf("\n>>> RESULT: BIT-EXACT <<<\n");
    } else if (big_diff == 0) {
        printf("\n>>> RESULT: NUMERICALLY EQUIVALENT (within FP32 rounding) <<<\n");
    } else {
        printf("\n>>> RESULT: DIFFERENCES FOUND <<<\n");
    }

    ctx.cleanup();
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    delete[] h_A; delete[] h_B; delete[] h_C_ref; delete[] h_C_apk;
    return 0;
}
