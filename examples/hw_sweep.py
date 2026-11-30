"""硬件参数扫描:影子缓冲深度 × 装权重速率,单 token decode 的周期级结果。
用法:python examples/hw_sweep.py [small|mid|8b ...]
  small:单芯片 4 层(d=768,ffn=3072,整体编译)
  mid:  64 片,TP=8,8 层(d=2048,ffn=5632,8 段序列并行,层模板复用、不展开指令表)
  8b:   Llama-3-8B,256 片(较慢,只扫几个点)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target, compile_mlir  # noqa: E402
from tspc.models import LMConfig, lm_text  # noqa: E402
from tspc.stack import compile_stacked  # noqa: E402

DEPTHS = [1, 2, 4, 8]
RATES = [(4, 32), (8, 32), (16, 32), (32, 32), (32, 64), (64, 128)]      # (每拍装几行, 每个方向的 stream 条数)


def small(t):
    cfg = LMConfig(n_layers=4, d=768, heads=12, kv_heads=12, head_dim=64, ffn=3072, vocab=2048, lmax=256)
    return compile_mlir(lm_text(cfg, 1), t, cache=False).sched.makespan


def mid(t):
    cfg = LMConfig(n_layers=8, d=2048, heads=16, kv_heads=4, head_dim=128, ffn=5632, vocab=8000, lmax=2048,
                   attn_shards=8)
    return compile_stacked(lm_text(cfg, 1), t, n_chips=64, tp=8, materialize=False).sched.makespan


def llama8b(t):
    sys.path.insert(0, os.path.dirname(__file__))
    from big_model_compile import MODELS
    cfg, chips, tp, _, _, ha = MODELS["8b"]
    return compile_stacked(lm_text(cfg, 1), t, n_chips=chips, tp=tp, materialize=False, head_alone=ha).sched.makespan


MODELS = {"small": (small, DEPTHS, RATES), "mid": (mid, DEPTHS, RATES),
          "8b": (llama8b, [1, 4], [(8, 32), (32, 64)])}

if __name__ == "__main__":
    for key in sys.argv[1:] or ["small"]:
        fn, depths, rates = MODELS[key]
        base = fn(Target())
        print(f"[{key}] 单 token 周期(括号里是相对默认 8 行/拍、双缓冲的加速)", flush=True)
        print("  " + "每拍装几行 / stream".ljust(18) + "".join(f"影子 {d}".rjust(16) for d in depths), flush=True)
        for r, s in rates:
            row = []
            for d in depths:
                cyc = fn(Target().with_(install_rows_per_cycle=r, streams_per_dir=s, shadow_depth=d))
                row.append(cyc)
            cells = [f"{c}({base / c:.2f}×)" for c in row]
            print("  " + f"{r} / {s}".ljust(18) + "".join(x.rjust(16) for x in cells), flush=True)
