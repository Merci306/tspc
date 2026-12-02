#!/usr/bin/env python3
"""How long is ONE tile of the real NVFP4 GEMM on sm_120?

This is the number that decides whether an ExpertPlex-style adaptive persistent kernel
is viable on this machine at all.

Measured on this 5090 already (synthetic-tile APK prototype, p2/p3_apk):
  * preemption protocol costs ~8-12 us end to end, and the floor does not move when the
    fan-out is optimised away (epoch cut 4.3x, preemption latency unchanged)
  * the overhead/tile-duration curve crosses 1.0 at tile ~= 10 us; below ~5 us the
    protocol dominates and the tail explodes (up to 169 us)
The paper's H800 tiles are 2.2-25.3 us. So:
  tile >= 10 us -> APK viable on sm_120
  tile ~=  2 us -> the protocol costs more than the work it schedules; APK is NOT viable
                   at this tile size and the tile would have to be enlarged first.

Tile time is derived, not guessed: run the whole GEMM, count how many tiles the
CUTLASS tile scheduler would emit for that problem shape and tile shape, and divide
wall time by ceil(tiles / concurrently-resident CTAs).
"""
import os, sys, time, math

sys.path.insert(0, os.path.expanduser("~/claude_cute_llm"))
import torch

# CuTeDSL init can leave cuBLAS unable to allocate its handle later; claim it first.
# (documented trap #4 in the framework skill)
_w = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
_ = _w @ _w
torch.cuda.synchronize()

from cute_llm import nvfp4

if not nvfp4.is_available():
    print("NVFP4 UNAVAILABLE:", nvfp4.unavailable_reason())
    sys.exit(1)

props = torch.cuda.get_device_properties(0)
print(f"# {props.name}  sm_{props.major}{props.minor}  SMs={props.multi_processor_count}")
print(f"# TILE={nvfp4.TILE}  SF_VEC={nvfp4.SF_VEC}")

TILE_M, TILE_N, TILE_K = nvfp4.TILE[0], nvfp4.TILE[1], nvfp4.TILE[2]
NSM = props.multi_processor_count

# Qwen3-8B linear shapes plus the square case used for the headline 1169 TFLOPS figure.
SHAPES = [
    ("4096^3 (headline)", 4096, 4096, 4096),
    ("qkv    M=2048",     2048, 4096, 4096),
    ("gate/up M=2048",    2048, 12288, 4096),
    ("down   M=2048",     2048, 4096, 12288),
    ("gate/up M=512",      512, 12288, 4096),
    ("gate/up M=128",      128, 12288, 4096),
    ("decode M=128",       128, 4096, 4096),
]

print(f"\n{'shape':<20} {'M':>6} {'N':>6} {'K':>6} {'tiles':>7} {'waves':>6} "
      f"{'total_us':>10} {'per_tile_us':>12} {'TFLOPS':>8}  verdict")

for name, M, N, K in SHAPES:
    Mp = ((M + TILE_M - 1) // TILE_M) * TILE_M          # kernel pads M to tile_m
    try:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
        lin = nvfp4.NVFP4Linear(w)
        x = torch.randn(Mp, K, device="cuda", dtype=torch.bfloat16)
        for _ in range(5):                                # warm + JIT compile
            y = lin(x)
        torch.cuda.synchronize()

        REP = 50
        t0 = time.perf_counter()
        for _ in range(REP):
            y = lin(x)
        torch.cuda.synchronize()
        total_us = (time.perf_counter() - t0) / REP * 1e6

        # How many output tiles does the scheduler emit, and how many waves of them
        # fit on the machine at once? per-tile time = wall / waves, since tiles within
        # a wave run concurrently.
        n_tiles = ((Mp + TILE_M - 1) // TILE_M) * ((N + TILE_N - 1) // TILE_N)
        waves = math.ceil(n_tiles / NSM)
        per_tile = total_us / waves if waves else float("nan")
        tflops = 2.0 * Mp * N * K / (total_us * 1e-6) / 1e12

        if per_tile >= 10:   verdict = "APK OK (>=10us)"
        elif per_tile >= 5:  verdict = "marginal"
        else:                verdict = "TOO SMALL for APK"

        print(f"{name:<20} {Mp:>6} {N:>6} {K:>6} {n_tiles:>7} {waves:>6} "
              f"{total_us:>10.1f} {per_tile:>12.2f} {tflops:>8.1f}  {verdict}")
        del lin, w, x, y
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"{name:<20} {Mp:>6} {N:>6} {K:>6} {'-':>7} {'-':>6} "
              f"{'FAILED':>10} {str(e)[:40]}")
        torch.cuda.empty_cache()

print(f"""
# per_tile_us = wall_time / ceil(n_tiles / {NSM} SMs).
# It is the time one persistent CTA spends on one tile before it could next check a
# preemption flag -- exactly the quantity the APK protocol has to be cheap relative to.
# Reference from the synthetic APK prototype on this same GPU:
#   preemption latency floor ~= 8-12 us, overhead/tile crosses 1.0 at tile ~= 10 us.""")
