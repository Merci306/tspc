// Dynamic SM allocation based on ExpertPlex Eq.4:
//   q' = min(Q_max, ceil_c(q * x_moe / x_moe*))
// where:
//   q  = current SM budget for this operation
//   x_moe  = actual execution time of MoE layer
//   x_moe* = target execution time (from attention layer timing)
//   Q_max  = total available SMs
//   ceil_c = round up to cluster size c
//
// The idea: if MoE takes longer than attention, give it more SMs next round.
// If MoE finishes too fast, reduce SMs to free resources for other operations.

#include "common.cuh"

struct SMBudget {
    int prefill_sms;
    int decode_sms;
    int total_sms;
    int cluster_size;
};

struct LayerTiming {
    float attn_us;   // attention layer execution time
    float moe_us;    // MoE layer execution time
};

// Eq.4 from ExpertPlex: adaptive SM rebalancing
SMBudget compute_sm_budget(
    SMBudget current,
    LayerTiming prefill_timing,
    LayerTiming decode_timing,
    int cluster_size)
{
    SMBudget next = current;

    // For decode: if MoE is slower than attention, give decode more SMs
    if (decode_timing.attn_us > 0 && decode_timing.moe_us > 0) {
        float ratio = decode_timing.moe_us / decode_timing.attn_us;
        int ideal = (int)ceilf((float)current.decode_sms * ratio);
        // Round up to cluster boundary
        ideal = ((ideal + cluster_size - 1) / cluster_size) * cluster_size;
        next.decode_sms = (ideal < current.total_sms) ? ideal : current.total_sms;
    }

    // Prefill gets the rest
    next.prefill_sms = current.total_sms - next.decode_sms;
    // Also round to cluster boundary
    next.prefill_sms = (next.prefill_sms / cluster_size) * cluster_size;
    // Decode gets any remainder
    next.decode_sms = current.total_sms - next.prefill_sms;

    // Minimum: at least one cluster each if both active
    if (next.prefill_sms < cluster_size && next.decode_sms > cluster_size) {
        next.prefill_sms = cluster_size;
        next.decode_sms = current.total_sms - cluster_size;
    }

    return next;
}

// Simulate SM allocation over multiple iterations
void simulate_sm_allocation(int total_sms, int cluster_size, int iterations) {
    printf("=== Dynamic SM Allocation Simulation ===\n");
    printf("Total SMs: %d, Cluster size: %d\n\n", total_sms, cluster_size);

    SMBudget budget;
    budget.total_sms = total_sms;
    budget.cluster_size = cluster_size;
    budget.prefill_sms = total_sms / 2;
    budget.decode_sms = total_sms - budget.prefill_sms;
    // Align to cluster
    budget.prefill_sms = (budget.prefill_sms / cluster_size) * cluster_size;
    budget.decode_sms = total_sms - budget.prefill_sms;

    // Simulated timing scenarios
    struct Scenario {
        const char* name;
        LayerTiming prefill;
        LayerTiming decode;
    };

    Scenario scenarios[] = {
        {"Balanced",          {100.0f, 100.0f}, {50.0f, 50.0f}},
        {"Decode MoE heavy",  {100.0f, 100.0f}, {30.0f, 90.0f}},
        {"Prefill MoE heavy", {80.0f,  200.0f}, {50.0f, 50.0f}},
        {"Decode burst",      {100.0f, 100.0f}, {20.0f, 120.0f}},
    };

    for (auto& s : scenarios) {
        printf("--- Scenario: %s ---\n", s.name);
        printf("  Prefill attn=%.0f us, moe=%.0f us\n", s.prefill.attn_us, s.prefill.moe_us);
        printf("  Decode  attn=%.0f us, moe=%.0f us\n", s.decode.attn_us, s.decode.moe_us);

        SMBudget b = budget;
        for (int i = 0; i < iterations; i++) {
            b = compute_sm_budget(b, s.prefill, s.decode, cluster_size);
            printf("  Iter %d: prefill=%d SMs, decode=%d SMs\n", i, b.prefill_sms, b.decode_sms);
        }
        printf("\n");
    }
}

// Exhaustive search for Thor (20 SMs)
void thor_sm_search() {
    printf("=== Thor SM Allocation Search (20 SMs) ===\n");
    printf("Enumerating all valid (prefill, decode) partitions:\n\n");

    int total = 20;
    // Try cluster sizes 1, 2, 4, 8, 10
    int cluster_sizes[] = {1, 2, 4, 8, 10};

    for (int cs : cluster_sizes) {
        if (total % cs != 0 && cs > total) continue;
        printf("Cluster size = %d:\n", cs);

        for (int decode = cs; decode <= total - cs; decode += cs) {
            int prefill = total - decode;
            if (prefill < cs) continue;
            printf("  decode=%2d SMs (%2d clusters), prefill=%2d SMs (%2d clusters)\n",
                   decode, decode / cs, prefill, prefill / cs);
        }
        printf("\n");
    }
}

int main() {
    int dev;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    printf("Device: %s (sm_%d%d, %d SMs)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    int cluster_size = (prop.multiProcessorCount >= 64) ? 8 : 4;
    if (prop.multiProcessorCount <= 20) cluster_size = 2; // Thor

    simulate_sm_allocation(prop.multiProcessorCount, cluster_size, 5);

    if (prop.multiProcessorCount == 20)
        thor_sm_search();

    return 0;
}
