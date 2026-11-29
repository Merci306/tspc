"""投机解码在模拟芯片上真跑:3 层小语言模型(目标)+ 它的第 1 层(早退式 drafter)。

每种方法都检查“输出 == 目标模型逐 token 贪心解码”,然后比较 decode 阶段的总周期数(含 drafter)。
注意:模型权重是随机的,接受率不代表真实模型;这里展示的是完整流程和芯片侧代价的真实测量。
用法:python examples/specdec_sim.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc.models import LMConfig, lm_weights  # noqa: E402
from tspc.specrun import LM, ToyModel, greedy, spec_chain, spec_tree  # noqa: E402


def main(n_new=24):
    cfg = LMConfig(n_layers=3)
    model = ToyModel(cfg, lm_weights(cfg, seed=0))
    cache = {}
    target, drafter = LM(model, cache=cache), LM(model, n_layers=1, cache=cache)
    prompt = [5, 77, 301, 12]
    t0 = time.time()
    g = greedy(target, prompt, n_new)
    print(f"目标模型:{cfg.n_layers} 层,d={cfg.d},{cfg.heads} 头 / {cfg.kv_heads} kv 头,FFN {cfg.ffn},词表 {cfg.vocab};"
          f"drafter = 目标模型的第 1 层 + 共享 lm_head")
    print(f"生成 {n_new} 个 token\n")
    print(f"  {'方法':<22}{'与贪心一致':>8}{'轮数':>6}{'τ':>6}{'目标模型拍数':>12}{'drafter 拍数':>12}{'总拍数':>9}{'加速比':>8}")
    print(f"  {'普通贪心 decode':<22}{'—':>8}{g.rounds:>6}{1.0:>6.2f}{g.target_cycles:>12}{0:>12}{g.cycles:>9}{1.0:>7.2f}x")
    for label, fn in [("链式 k=2", lambda: spec_chain(target, drafter, prompt, n_new, k=2)),
                      ("链式 k=4", lambda: spec_chain(target, drafter, prompt, n_new, k=4)),
                      ("树式 深 3 × 宽 2", lambda: spec_tree(target, drafter, prompt, n_new, depth=3, width=2)),
                      ("树式 深 4 × 宽 2", lambda: spec_tree(target, drafter, prompt, n_new, depth=4, width=2))]:
        r = fn()
        same = "是" if r.tokens == g.tokens else "否!"
        print(f"  {label:<22}{same:>8}{r.rounds:>6}{r.tau:>6.2f}{r.target_cycles:>12}{r.draft_cycles:>12}"
              f"{r.cycles:>9}{g.cycles / r.cycles:>7.2f}x")
    n1 = target.program(1)[1].sched.makespan
    print(f"\n  单次前向周期(目标模型):N=1 {n1} 拍;"
          + ";".join(f"N={n} {target.program(n)[1].sched.makespan} 拍" for n in (3, 5, 7, 9)
                     if (id(model), 3, n) in cache))
    print(f"  (编译 + 模拟总耗时 {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
