"""
Thor APK tile-level preemption benchmark via fused_marlin_moe.
Measures baseline (flag=0) vs preempted (flag=1) MoE layer latency.
Model shape: Qwen1.5-MoE-A2.7B-Chat (H=2048, I=1408, E=60, top-4)
"""
import sys, os, ctypes, time, statistics
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
print(f'torch {torch.__version__}  cuda {torch.version.cuda}')
print(f'device: {torch.cuda.get_device_name(0)}')

# 1. Load vLLM ops, then APK override
import vllm._custom_ops as vops
APK_SO = os.path.expanduser('~/apk_thor_build/build/_moe_C_apk_sm110.so')
torch.ops.load_library(APK_SO)
apk_lib = ctypes.CDLL(APK_SO)
apk_lib.apk_set_marlin_preempt.argtypes = [ctypes.c_longlong, ctypes.c_int]
apk_lib.apk_set_marlin_preempt.restype = None
print('APK .so loaded (kernel overridden)')

# 2. Pinned mapped flag: cudaHostAlloc + cudaHostGetDevicePointer
cudart = ctypes.CDLL('libcudart.so')
cudart.cudaHostAlloc.restype = ctypes.c_int
cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
cudart.cudaHostGetDevicePointer.restype = ctypes.c_int
cudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]

host_p = ctypes.c_void_p()
assert cudart.cudaHostAlloc(ctypes.byref(host_p), 16, ctypes.c_uint(2)) == 0  # 2 = cudaHostAllocMapped
dev_p  = ctypes.c_void_p()
assert cudart.cudaHostGetDevicePointer(ctypes.byref(dev_p), host_p, 0) == 0

host_flag = ctypes.cast(host_p, ctypes.POINTER(ctypes.c_int32))
host_flag[0] = 0
dev_flag_addr = dev_p.value
print(f'Pinned mapped flag: host=0x{host_p.value:x} dev=0x{dev_flag_addr:x}')

apk_lib.apk_set_marlin_preempt(ctypes.c_longlong(dev_flag_addr), ctypes.c_int(1))
print('APK configured: device flag address set, is_prefill=1')

# 3. Model shape: Qwen1.5-MoE-A2.7B-Chat
H, I, E, K = 2048, 1408, 60, 4   # hidden, intermediate, num_experts, top_k
dev = torch.device('cuda')

from vllm.scalar_type import scalar_types
QTYPE = scalar_types.uint4b8.id

# 4. Build Marlin INT4 stacked weights: [E, K//16, N*2] int32
w1  = torch.randint(-(2**31), 2**31-1, (E, H//16, I*2*2), dtype=torch.int32, device=dev)
w2  = torch.randint(-(2**31), 2**31-1, (E, I//16, H*2 ),  dtype=torch.int32, device=dev)
ws1 = torch.ones((E, H//128, I*2), dtype=torch.float16, device=dev) * 0.001
ws2 = torch.ones((E, I//128, H ),  dtype=torch.float16, device=dev) * 0.001
wsp = torch.zeros(max(H//64*16, 1), dtype=torch.int32, device=dev)
print(f'Weights: w1{list(w1.shape)} w2{list(w2.shape)}')

from vllm.model_executor.layers.fused_moe.fused_marlin_moe import fused_marlin_moe

def run_layer(M, flag_val):
    host_flag[0] = flag_val
    hidden = torch.randn(M, H, dtype=torch.float16, device=dev)
    tw = torch.ones(M, K, dtype=torch.float32, device=dev) / K
    tid = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(M)]).int()
    return fused_marlin_moe(
        hidden, w1, w2, None, None,
        ws1, ws2, None, tw, tid,
        QTYPE, global_num_experts=E, workspace=wsp,
    )

# Pre-build tensors for each M to avoid timing allocation
def make_inputs(M):
    hidden = torch.randn(M, H, dtype=torch.float16, device=dev)
    tw = torch.ones(M, K, dtype=torch.float32, device=dev) / K
    tid = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(M)]).int()
    return hidden, tw, tid

def run_prebuilt(hidden, tw, tid, flag_val):
    host_flag[0] = flag_val
    return fused_marlin_moe(
        hidden, w1, w2, None, None,
        ws1, ws2, None, tw, tid,
        QTYPE, global_num_experts=E, workspace=wsp,
    )

# 5. Sanity check
print('\nSanity check (M=10)...')
try:
    h, tw, tid = make_inputs(10)
    out = run_prebuilt(h, tw, tid, 0)
    torch.cuda.synchronize()
    print(f'  OK: output shape {out.shape}')
except Exception as e:
    import traceback; traceback.print_exc(); sys.exit(1)

# 6. Main timing: M=100 tokens (prefill scenario)
M_MAIN = 100
WARMUP = 50
ITERS  = 300
h100, tw100, tid100 = make_inputs(M_MAIN)
print(f'\nPre-warming M={M_MAIN}...')
for _ in range(WARMUP):
    run_prebuilt(h100, tw100, tid100, 0)
torch.cuda.synchronize()

def measure(flag_val, label):
    host_flag[0] = flag_val
    for _ in range(10):
        run_prebuilt(h100, tw100, tid100, flag_val)
    torch.cuda.synchronize()
    times = []
    for _ in range(ITERS):
        t0 = time.perf_counter()
        run_prebuilt(h100, tw100, tid100, flag_val)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    p5  = sorted(times)[int(len(times)*0.05)]
    p50 = statistics.median(times)
    p95 = sorted(times)[int(len(times)*0.95)]
    print(f'  {label}: p5={p5:.3f}ms  p50={p50:.3f}ms  p95={p95:.3f}ms')
    return p50

print(f'\n=== APK tile-level preemption: Qwen1.5-MoE shape ===')
print(f'  Shape: H={H} I={I} E={E} top-{K}  M={M_MAIN} tokens')
ms_base = measure(0, 'baseline (flag=0, full run) ')
ms_apk  = measure(1, 'APK      (flag=1, preempted)')
speedup = ms_base / ms_apk
print(f'\n  Speedup:    {speedup:.2f}x')
print(f'  base={ms_base:.3f}ms  apk={ms_apk:.3f}ms  saved={ms_base-ms_apk:.3f}ms')
print(f'  RTX 5090 ref: 2.36x (6.09ms→2.58ms, M=100)')

# 7. Token count sweep
print(f'\n=== Token count sweep ===')
print(f'  {"M":>5} | {"base(ms)":>9} | {"apk(ms)":>9} | {"speedup":>8}')
print(f'  {"-"*5}-+-{"-"*9}-+-{"-"*9}-+-{"-"*8}')
for M_sw in [1, 10, 50, 100, 200, 500]:
    h_sw, tw_sw, tid_sw = make_inputs(M_sw)
    # warmup
    for _ in range(20):
        run_prebuilt(h_sw, tw_sw, tid_sw, 0)
    torch.cuda.synchronize()
    # measure baseline
    t0 = time.perf_counter()
    for _ in range(200):
        run_prebuilt(h_sw, tw_sw, tid_sw, 0)
    torch.cuda.synchronize()
    tb = (time.perf_counter() - t0) / 200 * 1000
    # measure APK
    t0 = time.perf_counter()
    for _ in range(200):
        run_prebuilt(h_sw, tw_sw, tid_sw, 1)
    torch.cuda.synchronize()
    ta = (time.perf_counter() - t0) / 200 * 1000
    print(f'  {M_sw:>5} | {tb:>9.3f} | {ta:>9.3f} | {tb/ta:>8.2f}x')

print('\nDONE')
