"""Thor APK token sweep with GEMM fraction analysis."""
import sys, os, ctypes, time
sys.path.insert(0, os.path.expanduser('~/.local/lib/python3.12/site-packages'))
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
import torch, vllm._custom_ops as vops

APK_SO = os.path.expanduser('~/apk_thor_build/build/_moe_C_apk_sm110.so')
torch.ops.load_library(APK_SO)
apk_lib = ctypes.CDLL(APK_SO)
apk_lib.apk_set_marlin_preempt.argtypes = [ctypes.c_longlong, ctypes.c_int]
apk_lib.apk_set_marlin_preempt.restype = None

cudart = ctypes.CDLL('libcudart.so')
host_p = ctypes.c_void_p()
cudart.cudaHostAlloc(ctypes.byref(host_p), 16, ctypes.c_uint(2))
dev_p = ctypes.c_void_p()
cudart.cudaHostGetDevicePointer(ctypes.byref(dev_p), host_p, 0)
host_flag = ctypes.cast(host_p, ctypes.POINTER(ctypes.c_int32))
host_flag[0] = 0
apk_lib.apk_set_marlin_preempt(ctypes.c_longlong(dev_p.value), ctypes.c_int(1))

from vllm.model_executor.layers.fused_moe.fused_marlin_moe import fused_marlin_moe
from vllm.scalar_type import scalar_types
QTYPE = scalar_types.uint4b8.id
dev = torch.device('cuda')

H, I, E, K = 2048, 1408, 60, 4
w1  = torch.randint(-(2**31), 2**31-1, (E, H//16, I*2*2), dtype=torch.int32, device=dev)
w2  = torch.randint(-(2**31), 2**31-1, (E, I//16, H*2),   dtype=torch.int32, device=dev)
ws1 = torch.ones((E, max(H//128,1), I*2), dtype=torch.float16, device=dev) * 0.001
ws2 = torch.ones((E, max(I//128,1), H),   dtype=torch.float16, device=dev) * 0.001
wsp = torch.zeros(max(H//64*16, 1), dtype=torch.int32, device=dev)

def run(M, flag):
    host_flag[0] = flag
    h  = torch.randn(M, H, dtype=torch.float16, device=dev)
    tw = torch.ones(M, K, dtype=torch.float32, device=dev) / K
    tid = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(M)]).int()
    return fused_marlin_moe(h, w1, w2, None, None, ws1, ws2, None, tw, tid,
                            QTYPE, global_num_experts=E, workspace=wsp)

Kslices_w1 = H // 128  # = 16
Kslices_w2 = I // 128  # = 11
print("=== Token sweep: Qwen1.5-MoE-A2.7B, Thor sm_110 ===")
print("     M | base(ms) |  apk(ms) | speedup | GEMM-frac")
print("  -----|----------|----------|---------|----------")

for M in [1, 10, 50, 100, 200, 500]:
    for _ in range(20): run(M, 0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200): run(M, 0)
    torch.cuda.synchronize()
    tb = (time.perf_counter()-t0)/200*1000

    t0 = time.perf_counter()
    for _ in range(200): run(M, 1)
    torch.cuda.synchronize()
    ta = (time.perf_counter()-t0)/200*1000

    sp = tb/ta
    gemm_frac = (tb - ta) / tb * 100
    print("  %5d | %8.3f | %8.3f | %7.2fx | %7.1f%%" % (M, tb, ta, sp, gemm_frac))

print()
print("K-slices: w1=%d, w2=%d (total %d)" % (Kslices_w1, Kslices_w2, Kslices_w1+Kslices_w2))
print("APK exits after 4 slices; saves up to %d/%d = %.0f%% of GEMM" % (
      Kslices_w1+Kslices_w2-4, Kslices_w1+Kslices_w2,
      (Kslices_w1+Kslices_w2-4)/(Kslices_w1+Kslices_w2)*100))
print("RTX 5090 ref (Qwen3 MoE, M=100): base=6.09ms, apk=2.58ms, speedup=2.36x")
print("DONE")
