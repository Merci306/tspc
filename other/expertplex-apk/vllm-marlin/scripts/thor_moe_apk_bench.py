import sys, os, ctypes, time, statistics
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
print(f'torch {torch.__version__}  cuda {torch.version.cuda}')
print(f'device: {torch.cuda.get_device_name(0)}')

# 1. Load vLLM ops (registers original kernel)
import vllm._custom_ops as vops
print('vLLM ops loaded')

# 2. Load APK .so (overrides moe_wna16_marlin_gemm)
APK_SO = os.path.expanduser('~/apk_thor_build/build/_moe_C_apk_sm110.so')
torch.ops.load_library(APK_SO)
apk_lib = ctypes.CDLL(APK_SO)
apk_lib.apk_set_marlin_preempt.argtypes = [ctypes.c_longlong, ctypes.c_int]
apk_lib.apk_set_marlin_preempt.restype = None
print('APK .so loaded (kernel overridden)')

# 3. Pinned mapped flag (ARM SBSA)
cudart = ctypes.CDLL('libcudart.so')
cudaHostAllocMapped = 2

cudart.cudaHostAlloc.restype  = ctypes.c_int
cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
cudart.cudaHostGetDevicePointer.restype  = ctypes.c_int
cudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]

host_ptr = ctypes.c_void_p()
ret = cudart.cudaHostAlloc(ctypes.byref(host_ptr), ctypes.c_size_t(16), ctypes.c_uint(cudaHostAllocMapped))
assert ret == 0, f'cudaHostAlloc failed: {ret}'

dev_ptr = ctypes.c_void_p()
ret = cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, ctypes.c_uint(0))
assert ret == 0, f'cudaHostGetDevicePointer failed: {ret}'

host_flag = ctypes.cast(host_ptr, ctypes.POINTER(ctypes.c_int32))
dev_flag_addr = dev_ptr.value
host_flag[0] = 0
print(f'Pinned mapped flag: host=0x{host_ptr.value:x}  dev=0x{dev_flag_addr:x}')

apk_lib.apk_set_marlin_preempt(ctypes.c_longlong(dev_flag_addr), ctypes.c_int(1))
print('APK configured: flag_ptr=device_addr, is_prefill=1')

# 4. Model shape: Qwen1.5-MoE-A2.7B-Chat
HIDDEN      = 2048
INTER       = 1408
NUM_EXPERTS = 60
TOP_K       = 4
GROUP_SZ    = 128
BLOCK_SZ    = 16
dev = torch.device('cuda')

from vllm.scalar_type import scalar_types
B_TYPE_ID = scalar_types.uint4b8.id
print(f'b_type_id = {B_TYPE_ID}')

# 5. Build Marlin INT4 weights: shape [E, K//16, N*2] (MoE stacked format)
def make_marlin_w(K, N, E=NUM_EXPERTS, gs=GROUP_SZ):
    num_gs = max(1, K // gs)
    q  = torch.randint(-(2**31), 2**31-1, (E, K//16, N*2), dtype=torch.int32, device=dev)
    sc = torch.ones((E, num_gs, N), dtype=torch.float16, device=dev) * 0.01
    ws = torch.zeros(max(N//64*16, 1), dtype=torch.int32, device=dev)
    return q, sc, ws

# 6. Build routing tensors
def build_routing(M, num_experts, top_k, block_size):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    topk_ids = torch.stack([
        torch.randperm(num_experts, device=dev)[:top_k] for _ in range(M)
    ]).int()
    topk_wts = torch.ones(M, top_k, dtype=torch.float32, device=dev) / top_k
    sorted_tok, expert_ids, num_tok_pad = moe_align_block_size(
        topk_ids, block_size, num_experts,
        expert_map=None, ignore_invalid_experts=True
    )
    return sorted_tok, expert_ids, num_tok_pad, topk_ids, topk_wts

# 7. Kernel call wrapper
def run_gemm(a, b_q, b_scales, ws, stok, eids, ntok_pad, tw,
             M, size_n, size_k, flag_val):
    host_flag[0] = flag_val
    return torch.ops._moe_C.moe_wna16_marlin_gemm(
        a, None, b_q, None, b_scales,
        None, None, None, None, None,
        ws, stok, eids, ntok_pad, tw,
        BLOCK_SZ, TOP_K, False, False,
        B_TYPE_ID, M, size_n, size_k,
        True, False, False, False, -1, -1, -1
    )

# 8. Test single call
M = 100
print(f'\nBuilding routing for M={M} tokens, {NUM_EXPERTS} experts, top-{TOP_K}...')
stok, eids, ntok_pad, topk_ids, tw = build_routing(M, NUM_EXPERTS, TOP_K, BLOCK_SZ)
print(f'  sorted_tok: {stok.shape}  eids: {eids.shape}  ntok_pad: {ntok_pad.shape}')

w1q, w1s, ws1 = make_marlin_w(HIDDEN, INTER*2)
w2q, w2s, ws2 = make_marlin_w(INTER, HIDDEN)
a1 = torch.randn(M, HIDDEN, dtype=torch.float16, device=dev)
a2 = torch.randn(M, INTER,  dtype=torch.float16, device=dev)

print('\nTesting single call (w1)...')
host_flag[0] = 0
try:
    out = run_gemm(a1, w1q, w1s, ws1, stok, eids, ntok_pad, tw, M, INTER*2, HIDDEN, 0)
    torch.cuda.synchronize()
    print(f'  w1 OK, output: {out.shape}')
except Exception as e:
    print(f'  FAILED: {e}')
    import traceback; traceback.print_exc()
    sys.exit(1)

print('Testing single call (w2)...')
try:
    out2 = run_gemm(a2, w2q, w2s, ws2, stok, eids, ntok_pad, tw, M, HIDDEN, INTER, 0)
    torch.cuda.synchronize()
    print(f'  w2 OK, output: {out2.shape}')
except Exception as e:
    print(f'  FAILED: {e}')
    import traceback; traceback.print_exc()
    sys.exit(1)

# 9. Full layer timing
def run_layer(a1, a2, flag_val):
    out1 = run_gemm(a1, w1q, w1s, ws1, stok, eids, ntok_pad, tw, M, INTER*2, HIDDEN, flag_val)
    out2 = run_gemm(a2, w2q, w2s, ws2, stok, eids, ntok_pad, tw, M, HIDDEN, INTER, flag_val)
    return out1, out2

WARMUP = 50
ITERS  = 300

def measure(flag_val, label):
    host_flag[0] = flag_val
    for _ in range(WARMUP):
        run_layer(a1, a2, flag_val)
    torch.cuda.synchronize()
    times = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        run_layer(a1, a2, flag_val)
        torch.cuda.synchronize()
        times.append((time.perf_counter()-t0)*1000)
    p5  = sorted(times)[int(len(times)*0.05)]
    p50 = statistics.median(times)
    p95 = sorted(times)[int(len(times)*0.95)]
    print(f'  {label}: p5={p5:.3f}ms  p50={p50:.3f}ms  p95={p95:.3f}ms')
    return p50

print(f'\n=== APK tile-level preemption: Qwen1.5-MoE shape ===')
print(f'  M={M} tokens, w1: {HIDDEN}x{INTER*2}, w2: {INTER}x{HIDDEN}')
ms_base = measure(0, 'baseline (flag=0, full run)')
ms_apk  = measure(1, 'APK      (flag=1, preempt )')
speedup = ms_base / ms_apk
print(f'\n  Speedup:    {speedup:.2f}x')
print(f'  Time saved: {ms_base-ms_apk:.3f}ms/layer')
print(f'  RTX 5090:   2.36x ref (6.09ms->2.58ms)')

# 10. Token count sweep
print(f'\n=== Token count sweep ===')
print(f'  {"M":>5} | {"base(ms)":>9} | {"apk(ms)":>9} | {"speedup":>8}')
print(f'  {"-----":>5}-+-{"--------":>9}-+-{"--------":>9}-+-{"--------":>8}')
for M_sw in [1, 10, 50, 100, 200, 500]:
    stok_sw, eids_sw, ntok_sw, _, tw_sw = build_routing(M_sw, NUM_EXPERTS, TOP_K, BLOCK_SZ)
    a1_sw = torch.randn(M_sw, HIDDEN, dtype=torch.float16, device=dev)
    a2_sw = torch.randn(M_sw, INTER,  dtype=torch.float16, device=dev)
    ws1_sw = torch.zeros(max((INTER*2)//64*16, 1), dtype=torch.int32, device=dev)
    ws2_sw = torch.zeros(max(HIDDEN//64*16, 1),     dtype=torch.int32, device=dev)

    def run_sw(flag, _a1=a1_sw, _a2=a2_sw, _st=stok_sw, _ei=eids_sw, _nt=ntok_sw, _tw=tw_sw):
        run_gemm(_a1, w1q, w1s, ws1_sw, _st, _ei, _nt, _tw, M_sw, INTER*2, HIDDEN, flag)
        run_gemm(_a2, w2q, w2s, ws2_sw, _st, _ei, _nt, _tw, M_sw, HIDDEN, INTER, flag)

    for _ in range(20): run_sw(0)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(200): run_sw(0)
    torch.cuda.synchronize()
    tb = (time.perf_counter()-t0)/200*1000

    t0 = time.perf_counter()
    for _ in range(200): run_sw(1)
    torch.cuda.synchronize()
    ta = (time.perf_counter()-t0)/200*1000

    print(f'  {M_sw:>5} | {tb:>9.3f} | {ta:>9.3f} | {tb/ta:>8.2f}x')

print('\nDONE')
