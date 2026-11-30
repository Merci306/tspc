"""单 token 时间拆解:llama-160m(int8 / NVFP4 权重)的一次 decode,每一拍在忙什么。
用法:TSPC_CACHE=1 python examples/time_breakdown.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llama_sim import CAL  # noqa: E402
from tspc import compile_mlir  # noqa: E402
from tspc.breakdown import breakdown, format_breakdown  # noqa: E402
from tspc.frontend_hf import load_hf, quantize  # noqa: E402


def main():
    S, W, tok, m = load_hf("JackFram/llama-160m")
    for wf in ("i8", "nvfp4"):
        qm = quantize(S, W, tok(CAL).input_ids, lmax=64, weight_fmt=wf)
        c = compile_mlir(qm.mlir(1), cache=True)
        bd = breakdown(c.binary, c.sched.makespan, c.target.c2c_ser)
        print(format_breakdown(bd, title=f"[llama-160m,{wf} 权重] 单 token {c.sched.makespan} 拍"))
        # 各层之间的间隔(层模板复用时):相邻两层起点之差 = 每层真正占用的时间
        if c.info:
            offs = c.info["offsets"]
            gap = (offs[-1] - offs[0]) / max(1, len(offs) - 1)
            print(f"  每层 {gap:.0f} 拍(模板单独排时 {c.info['layer_cycles']} 拍,相邻层重叠 "
                  f"{c.info['layer_cycles'] - gap:.0f} 拍);head(末层 norm + lm_head){c.sched.makespan - c.info['head_offset']} 拍")
            print(format_breakdown(c.info["template_breakdown"], title="  其中一层:"))
            print(format_breakdown(c.info["head_breakdown"], title="  head:"))


if __name__ == "__main__":
    main()
