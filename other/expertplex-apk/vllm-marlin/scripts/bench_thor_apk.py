"""
Thor APK 综合基准
1. 信号延迟测试（pinned fallback / prod_so）
2. BF16 GEMM CG vs eager（Qwen1.5-MoE 维度）
3. 加载 Qwen1.5-MoE-A2.7B-Chat，Python 层 APK hook 计时
4. 若 APK .so 编译完成，tile 级抢占测试
"""
import os, sys, ctypes, time, statistics
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
os.environ['VLLM_TORCH_COMPILE_LEVEL'] = '0'

sys.path.insert(0, os.path.expanduser('~/apk_thor_build'))
import torch

MODEL_DIR = os.path.expanduser('~/models/Qwen1.5-MoE-A2.7B-Chat')
APK_SO    = os.path.expanduser('~/apk_thor_build/build/_moe_C_apk_sm110.so')
PROD_SO   = os.path.expanduser('~/apk_thor_build/apk_moe_prod_sm110.so')  # 如果存在

# ── Part 1: 信号延迟（pinned mapped 或 fallback）──────────────────────────
print('=== Part 1: Signal Latency ===')
flag_pin = torch.zeros(4, dtype=torch.int32).pin_memory()
flag_dev = flag_pin.cuda()
host_ptr = flag_pin.data_ptr()

# pinned write
times_w = []
for _ in range(500):
    t0 = time.perf_counter_ns()
    flag_pin[0] = 1
    t1 = time.perf_counter_ns()
    flag_pin[0] = 0
    times_w.append(t1 - t0)

# device tensor sync
times_d = []
for _ in range(500):
    t0 = time.perf_counter_ns()
    flag_dev[0] = 1
    torch.cuda.synchronize()
    times_d.append(time.perf_counter_ns() - t0)
flag_dev[0] = 0

p50_w = statistics.median(times_w)
p50_d = statistics.median(times_d)
print(f'  Pinned host write:    p50={p50_w:.0f} ns  min={min(times_w):.0f}')
print(f'  Device tensor sync:  p50={p50_d:.0f} ns  min={min(times_d):.0f}')
print(f'  Ratio: {p50_d/p50_w:.0f}x faster with pinned')

# ── Part 2: BF16 GEMM CG vs eager (Qwen1.5-MoE 维度) ───────────────────
print()
print('=== Part 2: BF16 GEMM CG vs eager (Qwen1.5-MoE: 100x2048x2816) ===')
M, K, N = 100, 2048, 2*1408  # H=2048, moe_intermediate=1408
A = torch.randn(M, K, dtype=torch.bfloat16, device='cuda')
B = torch.randn(K, N, dtype=torch.bfloat16, device='cuda')
e0 = torch.cuda.Event(enable_timing=True)
e1 = torch.cuda.Event(enable_timing=True)

times_e, times_cg = [], []
for _ in range(200):
    e0.record(); _ = torch.mm(A, B); e1.record()
    torch.cuda.synchronize(); times_e.append(e0.elapsed_time(e1))

out = torch.empty(M, N, dtype=torch.bfloat16, device='cuda')
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    with torch.cuda.graph(g, stream=s):
        out = torch.mm(A, B)
for _ in range(200):
    e0.record(); g.replay(); e1.record()
    torch.cuda.synchronize(); times_cg.append(e0.elapsed_time(e1))

p50_e = statistics.median(times_e)
p50_cg = statistics.median(times_cg)
print(f'  Eager p50: {p50_e:.4f} ms')
print(f'  CG    p50: {p50_cg:.4f} ms  ({p50_e/p50_cg:.2f}x speedup)')
print(f'  Launch overhead: {(p50_e-p50_cg)*1000:.1f} us per GEMM')

# ── Part 3: Tile 级 APK 兼容性测试（无需完整模型）─────────────────────
print()
print('=== Part 3: APK .so availability ===')
if os.path.exists(APK_SO):
    print(f'  APK .so found: {APK_SO}')
    torch.ops.load_library(APK_SO)
    apk_lib = ctypes.CDLL(APK_SO)
    apk_lib.apk_set_marlin_preempt.argtypes = [ctypes.c_longlong, ctypes.c_int]
    apk_lib.apk_set_marlin_preempt.restype  = None
    dev_ptr = flag_dev.data_ptr()
    apk_lib.apk_set_marlin_preempt(ctypes.c_longlong(dev_ptr), ctypes.c_int(1))
    print('  Tile-level kernel configured OK')
else:
    print(f'  APK .so not yet compiled ({APK_SO})')
    print('  Run link step first')

# ── Part 4: Python 层 MoE hook（模型需已下载）────────────────────────────
print()
print('=== Part 4: Qwen1.5-MoE Python hook ===')
if not os.path.exists(os.path.join(MODEL_DIR, 'model-00001-of-00008.safetensors')):
    print(f'  Model weights not downloaded yet ({MODEL_DIR})')
    print('  Skipping model test')
else:
    print('  Loading Qwen1.5-MoE-A2.7B-Chat...')
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL_DIR, max_model_len=512,
              gpu_memory_utilization=0.70, enforce_eager=True,
              dtype='bfloat16')
    llm.generate(['warmup'], SamplingParams(max_tokens=4))
    torch.cuda.synchronize()
    print('  Model loaded')

    # 找到 MoE block class
    try:
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeSparseMoeBlock
        moe_cls = Qwen2MoeSparseMoeBlock
        print(f'  MoE block class: {moe_cls.__name__}')
    except ImportError:
        moe_cls = None
        print('  Could not find Qwen2MoeSparseMoeBlock')

    if moe_cls:
        _orig = moe_cls.forward
        flag_arr = (ctypes.c_int * 4)(0)
        times_full = []
        times_apk  = []
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)

        # 全量 (flag=0)
        flag_arr[0] = 0
        def hook_full(self, *args, **kwargs):
            ev0.record(); r = _orig(self, *args, **kwargs); ev1.record()
            torch.cuda.synchronize()
            times_full.append(ev0.elapsed_time(ev1))
            return r
        moe_cls.forward = hook_full
        llm.generate(['请解释' * 20], SamplingParams(max_tokens=1))
        moe_cls.forward = _orig

        # APK 跳过 (flag=1 → 直接返回输入)
        flag_arr[0] = 1
        def hook_apk(self, *args, **kwargs):
            if flag_arr[0] == 1:
                ev0.record()
                result = args[0]  # 直接返回输入（近似）
                ev1.record()
                torch.cuda.synchronize()
                times_apk.append(ev0.elapsed_time(ev1))
                return result
            return _orig(self, *args, **kwargs)
        moe_cls.forward = hook_apk
        llm.generate(['请解释' * 20], SamplingParams(max_tokens=1))
        moe_cls.forward = _orig
        flag_arr[0] = 0

        p50_full = statistics.median(times_full)
        p50_apk  = statistics.median(times_apk)
        print(f'  Full MoE layer:    p50={p50_full:.3f} ms  ({len(times_full)} samples)')
        print(f'  APK skip (Python): p50={p50_apk:.3f} ms')
        print(f'  Max possible speedup: {p50_full/p50_apk:.1f}x (Python skip overhead)')

print()
print('=== Summary ===')
print(f'  Signal latency:   {p50_w:.0f} ns (pinned write)')
print(f'  BF16 GEMM CG:     {p50_e/p50_cg:.2f}x (Thor sm_110)')
