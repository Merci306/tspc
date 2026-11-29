"""投机解码的接受率要用多个 prompt 统计,单个 16 token 的样例波动很大(一次近似平局翻转就会改变后面的整段文本)。

τ 只取决于数值(numpy 参考实现与模拟芯片逐字节一致),而每段静态程序的周期数是固定的,
所以这里用参考实现跑解码,周期数 = 每种 N 的调用次数 × 该程序在模拟芯片上的周期数(编译一次得到)。
用法:python examples/specdec_tau.py [--weights i8|nvfp4] [--resid act|bf16] [--logits act|bf16] [--n-new 32]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llama_sim import CAL  # noqa: E402
from tspc import compile_mlir  # noqa: E402
from tspc.frontend_hf import load_hf, quantize  # noqa: E402
from tspc.specrun import LM, greedy, spec_chain, spec_tree  # noqa: E402

PROMPTS = ["The capital of France is", "Once upon a time, there was a", "The best way to learn a language is",
           "In 1969, the first man to walk on the moon", "My favourite food is", "The weather today is",
           "Scientists believe that the universe", "The football match ended with"]


class CountLM(LM):
    """用参考实现执行;周期数按“该 N 的程序在模拟芯片上的周期数”累加。"""

    def __init__(self, model, **kw):
        super().__init__(model, backend="ref", **kw)
        self._mk = {}

    def makespan(self, N):
        if N not in self._mk:
            self._mk[N] = compile_mlir(self.m.mlir(N, self.L), self.t, cache=True).sched.makespan
        return self._mk[N]

    def forward(self, tokens, anc, visible=None, positions=None, count=True):
        out = super().forward(tokens, anc, visible, positions, count=False)
        if count:
            self.cycles += self.makespan(len(tokens))
            self.calls += 1
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="i8", choices=["i8", "nvfp4"])
    ap.add_argument("--n-new", type=int, default=32)
    ap.add_argument("--resid", default="act", choices=["act", "bf16"], help="残差流格式(bf16 = 16 位双 E4M3)")
    ap.add_argument("--logits", default="act", choices=["act", "bf16"], help="logits 格式")
    a = ap.parse_args()
    qs = {}
    for name in ("JackFram/llama-160m", "JackFram/llama-68m"):
        S, W, tok, m = load_hf(name)
        qs[name] = quantize(S, W, tok(CAL).input_ids, lmax=64, weight_fmt=a.weights, resid_fmt=a.resid,
                              out_fmt=a.logits)
    target, drafter = CountLM(qs["JackFram/llama-160m"]), CountLM(qs["JackFram/llama-68m"])
    rows = {"贪心": [], "链式 k=3": [], "树式 深 3 × 宽 2": []}
    for p in PROMPTS:
        ids = tok(p).input_ids
        g = greedy(target, ids, a.n_new)
        rows["贪心"].append((1.0, g.cycles, True))
        for label, fn in [("链式 k=3", lambda: spec_chain(target, drafter, ids, a.n_new, k=3)),
                          ("树式 深 3 × 宽 2", lambda: spec_tree(target, drafter, ids, a.n_new, depth=3, width=2))]:
            r = fn()
            rows[label].append((r.tau, r.cycles, r.tokens == g.tokens))
    base = np.mean([c for _, c, _ in rows["贪心"]])
    print(f"权重 {a.weights}、残差流 {a.resid}、logits {a.logits}:{len(PROMPTS)} 个 prompt,各生成 {a.n_new} 个 token;"
          f"单 token 程序 {target.makespan(1)} 拍(目标)/ {drafter.makespan(1)} 拍(drafter)")
    for label, rs in rows.items():
        taus = [t for t, _, _ in rs]
        cyc = np.mean([c for _, c, _ in rs])
        print(f"  {label:12s} τ 平均 {np.mean(taus):.2f}(最小 {min(taus):.2f},最大 {max(taus):.2f})| "
              f"平均 {cyc:.0f} 拍 | 加速 {base / cyc:.2f}x | 与贪心一致 {sum(ok for *_, ok in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
