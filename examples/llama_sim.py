"""真实模型跑在模拟芯片上:JackFram/llama-160m(目标)+ llama-68m(drafter),FP8 激活 + int8 逐通道权重。

  1. 量化精度:FP8 量化模型的贪心生成 vs float(transformers)
  2. 在模拟芯片上做普通贪心 decode 和投机解码(链式 / 树式),检查输出一致、统计周期
用法:python examples/llama_sim.py [--quality-only] [--n-new 16] [--weights i8|nvfp4]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc.frontend_hf import load_hf, quantize  # noqa: E402
from tspc.specrun import LM, greedy, spec_chain, spec_tree  # noqa: E402

CAL = ("The history of the city goes back to the Roman period. In the nineteenth century it became an important "
       "industrial centre, and today it is known for its university, its museums and its parks. Many people visit "
       "the old town every year to see the cathedral and the river. Scientists have discovered a new species of bird "
       "in the mountains, and the government announced new plans for schools and hospitals.")
PROMPT = "The capital of France is"


def load(name, lmax, weights="i8"):
    import torch
    S, W, tok, m = load_hf(name)
    qm = quantize(S, W, tok(CAL).input_ids, lmax=lmax, weight_fmt=weights)
    return S, W, tok, m, qm


def float_greedy(m, ids, n):
    import torch
    with torch.no_grad():
        return m.generate(torch.tensor([ids]), max_new_tokens=n, do_sample=False)[0, len(ids):].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality-only", action="store_true")
    ap.add_argument("--n-new", type=int, default=16)
    ap.add_argument("--weights", default="i8", choices=["i8", "nvfp4"], help="线性层权重格式")
    a = ap.parse_args()
    lmax = 64
    models = {}
    for name in ("JackFram/llama-160m", "JackFram/llama-68m"):
        S, W, tok, m, qm = load(name, lmax, a.weights)
        ids = tok(PROMPT).input_ids
        fl = float_greedy(m, ids, a.n_new)
        q = greedy(LM(qm, backend="ref"), ids, a.n_new).tokens
        first = next((i for i, (x, y) in enumerate(zip(q, fl)) if x != y), a.n_new)
        print(f"[{name}] {S.n_layers} 层,d={S.d}")
        print(f"   float : {tok.decode(fl)!r}")
        print(f"   FP8 激活 + {a.weights} 权重: {tok.decode(q)!r}   (前 {first} 个 token 与 float 完全一致)")
        models[name] = (qm, tok, ids)
    if a.quality_only:
        return
    tq, tok, ids = models["JackFram/llama-160m"]
    dq, _, _ = models["JackFram/llama-68m"]
    cache = {}
    target, drafter = LM(tq, cache=cache), LM(dq, cache=cache)
    t0 = time.time()
    _, c1 = target.program(1)
    print(f"\n[编译] llama-160m 单 token 程序:{c1.sched.n_instr} 条指令,{c1.sched.makespan} 拍 = "
          f"{c1.target.cycles_to_us(c1.sched.makespan):.1f} us,SRAM {c1.sram_bytes / 1e6:.0f} MB"
          f"({'缓存命中' if c1.from_cache else '编译'} {time.time() - t0:.0f}s)")
    t0 = time.time()
    g = greedy(target, ids, a.n_new)
    print(f"[贪心 decode] {tok.decode(g.tokens)!r}  {g.cycles} 拍({time.time() - t0:.0f}s)")
    for label, fn in [("链式 k=3", lambda: spec_chain(target, drafter, ids, a.n_new, k=3)),
                      ("树式 深 3 × 宽 2", lambda: spec_tree(target, drafter, ids, a.n_new, depth=3, width=2))]:
        t0 = time.time()
        r = fn()
        same = "一致" if r.tokens == g.tokens else "不一致!"
        print(f"[{label}] 与贪心{same} | 轮数 {r.rounds} | τ {r.tau:.2f} | 目标 {r.target_cycles} 拍 + drafter "
              f"{r.draft_cycles} 拍 = {r.cycles} 拍 | 加速 {g.cycles / r.cycles:.2f}x  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
