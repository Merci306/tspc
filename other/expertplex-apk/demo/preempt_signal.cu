// Three-level preemption signal propagation + latency measurement
// Level 1: Host → Device (system-scope atomic PP)
// Level 2: CTA-0 → clusters (device-scope atomic p_i)
// Level 3: Within cluster (shared memory broadcast)

#include "common.cuh"
#include <chrono>
#include <thread>

// Level 2 measurement: CTA-0 writes p_cluster[0], CTA-1 reads it.
// timestamps[0] = CTA-0 just BEFORE writing p_cluster[0]
// timestamps[1] = CTA-1 just AFTER reading p_cluster[0]
// timestamps[2] = CTA-0 after writing ALL p_cluster[] (fanout time)
__global__ void level2_kernel(
    PreemptSignal* __restrict__ signal,
    int num_clusters,
    uint64_t* __restrict__ timestamps,
    cuda::atomic<int, cuda::thread_scope_device>* __restrict__ done)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (bid == 0 && tid == 0) {
        // Wait for host to signal PP
        while (signal->pp.load(cuda::memory_order_acquire) == 0) {}

        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        timestamps[0] = t0;

        // Write p_cluster[0] first
        signal->p_cluster[0].store(1, cuda::memory_order_release);

        // Write remaining clusters
        for (int c = 1; c < num_clusters; c++)
            signal->p_cluster[c].store(1, cuda::memory_order_release);

        uint64_t t2;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t2));
        timestamps[2] = t2;

        // Wait for consumer
        while (done->load(cuda::memory_order_acquire) == 0) {}
    }

    if (bid == 1 && tid == 0) {
        // Poll p_cluster[0]
        while (signal->p_cluster[0].load(cuda::memory_order_acquire) == 0) {}

        uint64_t t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        timestamps[1] = t1;

        done->store(1, cuda::memory_order_release);
    }
}

// Level 3: intra-CTA shared memory signal (same block, writer→reader)
// timestamps[0] = writer just before signal write
// timestamps[1] = reader just after seeing signal
__global__ void level3_smem_kernel(
    uint64_t* __restrict__ timestamps)
{
    __shared__ volatile int sig;

    if (threadIdx.x == 0) sig = 0;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint64_t t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        sig = 1;
        timestamps[0] = t0;
    }

    if (threadIdx.x == 1) {
        while (sig == 0) {}
        uint64_t t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        timestamps[1] = t1;
    }
}

// Level 1: GPU-side poll of system-scope atomic from host
// CTA spins on PP; host fires preempt; CTA records detection time.
// We compare GPU-side detection globaltimer to host-side fire time.
__global__ void level1_kernel(
    PreemptSignal* __restrict__ signal,
    uint64_t* __restrict__ gpu_detect_time)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (signal->pp.load(cuda::memory_order_acquire) == 0) {}
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        *gpu_detect_time = t;
    }
}

struct PreemptLatencyResult {
    float host_to_device_us;
    float cta0_to_cluster_us;
    float fanout_all_us;
    float intra_smem_us;
    float total_us;
};

PreemptLatencyResult measure_preempt_latency(int num_clusters) {
    PreemptSignal* d_signal;
    uint64_t* d_timestamps;
    cuda::atomic<int, cuda::thread_scope_device>* d_done;
    uint64_t* d_detect;

    CHECK_CUDA(cudaMallocManaged(&d_signal, sizeof(PreemptSignal)));
    CHECK_CUDA(cudaMalloc(&d_timestamps, sizeof(uint64_t) * 4));
    CHECK_CUDA(cudaMalloc(&d_done, sizeof(cuda::atomic<int, cuda::thread_scope_device>)));
    CHECK_CUDA(cudaMalloc(&d_detect, sizeof(uint64_t)));

    uint64_t h_timestamps[4];
    PreemptLatencyResult result = {};

    // --- Level 1: Host→Device (wall-clock from host perspective) ---
    d_signal->reset();
    CHECK_CUDA(cudaDeviceSynchronize());

    level1_kernel<<<1, 32>>>(d_signal, d_detect);

    // Small delay to ensure kernel is spinning
    std::this_thread::sleep_for(std::chrono::microseconds(500));

    auto t_host_fire = std::chrono::steady_clock::now();
    d_signal->preempt();

    CHECK_CUDA(cudaDeviceSynchronize());
    auto t_host_done = std::chrono::steady_clock::now();

    result.host_to_device_us = std::chrono::duration<float, std::micro>(
        t_host_done - t_host_fire).count();

    // --- Level 2: CTA-0→Cluster (GPU-side timestamps) ---
    d_signal->reset();
    CHECK_CUDA(cudaMemset(d_done, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_timestamps, 0, sizeof(uint64_t) * 4));
    CHECK_CUDA(cudaDeviceSynchronize());

    level2_kernel<<<2, 32>>>(d_signal, num_clusters, d_timestamps, d_done);

    std::this_thread::sleep_for(std::chrono::microseconds(500));
    d_signal->preempt();

    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_timestamps, d_timestamps, sizeof(uint64_t) * 3, cudaMemcpyDeviceToHost));

    float signal_propagation_ns = (float)((int64_t)(h_timestamps[1] - h_timestamps[0]));
    float fanout_all_ns = (float)((int64_t)(h_timestamps[2] - h_timestamps[0]));

    result.cta0_to_cluster_us = signal_propagation_ns / 1000.0f;
    result.fanout_all_us = fanout_all_ns / 1000.0f;

    // --- Level 3: Intra-CTA shared memory ---
    CHECK_CUDA(cudaMemset(d_timestamps, 0, sizeof(uint64_t) * 2));
    CHECK_CUDA(cudaDeviceSynchronize());

    level3_smem_kernel<<<1, 32>>>(d_timestamps);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_timestamps, d_timestamps, sizeof(uint64_t) * 2, cudaMemcpyDeviceToHost));
    float smem_ns = (float)((int64_t)(h_timestamps[1] - h_timestamps[0]));
    result.intra_smem_us = smem_ns / 1000.0f;

    result.total_us = result.host_to_device_us;

    printf("=== Preemption Latency Breakdown ===\n");
    printf("Level 1 (Host → Device wall):     %8.2f us\n", result.host_to_device_us);
    printf("Level 2 (p_cluster[0] propagation):%8.2f us\n", result.cta0_to_cluster_us);
    printf("Level 2 (fanout all %d clusters):  %8.2f us\n", num_clusters, result.fanout_all_us);
    printf("Level 3 (SMEM writer→reader):      %8.2f us\n", result.intra_smem_us);
    printf("Paper target:  < 25 us per tile (REEF best: 35 us)\n");

    CHECK_CUDA(cudaFree(d_signal));
    CHECK_CUDA(cudaFree(d_timestamps));
    CHECK_CUDA(cudaFree(d_done));
    CHECK_CUDA(cudaFree(d_detect));

    return result;
}

int main() {
    int dev;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    printf("Device: %s (sm_%d%d, %d SMs)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    int num_clusters = (prop.multiProcessorCount > 16) ? 8 : 2;

    for (int i = 0; i < 3; i++)
        measure_preempt_latency(num_clusters);

    printf("\n=== Final measurement (5 iterations) ===\n\n");
    float sum_l1 = 0, sum_l2 = 0, sum_l3 = 0;
    for (int i = 0; i < 5; i++) {
        auto r = measure_preempt_latency(num_clusters);
        sum_l1 += r.host_to_device_us;
        sum_l2 += r.cta0_to_cluster_us;
        sum_l3 += r.intra_smem_us;
    }
    printf("\n--- Averages ---\n");
    printf("Host→Device:         %.2f us\n", sum_l1 / 5.0f);
    printf("CTA-0→Cluster:       %.2f us\n", sum_l2 / 5.0f);
    printf("SMEM broadcast:      %.2f us\n", sum_l3 / 5.0f);

    return 0;
}
