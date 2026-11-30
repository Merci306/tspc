"""DFlash 在模拟芯片上的加速比:各段静态程序在周期级编译器上的周期数 × examples/dflash_chip.py 实测的每轮接受数。

每轮 = drafter 块程序(N=16)+ 目标模型验证(N=16,带特征输出)+ drafter ctx 程序(N = 本轮接受数,按档补齐);
基线 = 目标模型逐 token 贪心(N=1)。三段程序串行依赖(起草要等上一轮的特征,验证要等草稿),周期直接相加。
权重取值不影响周期,这里用占位的 scale 生成程序文本。
用法:python examples/dflash_cycles.py dflash_chip.json [--lmax 512] [--resid bf16|act]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target, compile_mlir  # noqa: E402
from tspc.frontend_dflash import DFlashCfg, QuantDFlash  # noqa: E402
from tspc.frontend_hf import LlamaShape, QuantLlama  # noqa: E402
from tspc.stack import NotStackable, compile_stacked  # noqa: E402

ST = LlamaShape(36, 4096, 32, 8, 128, 12288, 151936, 1e-6, 1e6, qk_norm=True)        # Qwen3-8B
SD = LlamaShape(5, 4096, 32, 8, 128, 12288, 151936, 1e-6, 1e6, qk_norm=True)         # DFlash drafter
CTX_BUCKETS = (1, 2, 4, 8, 16)


def fake(S, lmax, resid="bf16"):
    return QuantLlama(S, lmax, weights=defaultdict(lambda: 0.01), act=defaultdict(lambda: 0.01), out_fmt="bf16",
                      resid_fmt=resid)


def costs(t, lmax, resid="bf16", target_chips=288, drafter_chips=48, ctx_chips=8, tp=8):
    """各段程序的周期数:{名字: 周期}。"""
    out = {}
    tgt = fake(ST, lmax, resid)
    stk = lambda text, n, **kw: compile_stacked(text, t, n_chips=n, tp=tp, materialize=False, **kw).sched.makespan  # noqa: E731
    out["target1"] = stk(tgt.mlir(1), target_chips)
    tgt.hidden_out = DFlashCfg().layers
    try:
        out["target16"] = stk(tgt.mlir(16), target_chips)
    except NotStackable:
        # 只有 5 层带特征输出,与别的层结构不同,层模板编译不接受:用两个界夹住 ——
        # 不带特征(下界)、每层都带特征输出(上界,多了 31 次加法和输出);加速比按上界算(保守)
        tgt.hidden_out = ()
        out["target16_lo"] = stk(tgt.mlir(16), target_chips)
        tgt.hidden_out = tuple(range(ST.n_layers))
        out["target16"] = stk(tgt.mlir(16), target_chips)
    dr = fake(SD, lmax, resid)
    out["blk16"] = stk(dr.mlir(16), drafter_chips, head_alone=True)    # 5 个层 stage + lm_head 单独一个 stage
    qd = QuantDFlash(SD, DFlashCfg(), dr, cw=defaultdict(lambda: 0.01), cact={"": defaultdict(lambda: 0.01)})
    for n in CTX_BUCKETS:
        out[f"ctx{n}"] = compile_mlir(qd.ctx_mlir(n), t, n_chips=ctx_chips, tp=tp, cache=True).sched.makespan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="dflash_chip.json")
    ap.add_argument("--lmax", type=int, default=512)
    ap.add_argument("--resid", default="bf16", choices=["act", "bf16"])
    a = ap.parse_args()
    t = Target()
    t0 = time.time()
    cf = f"dflash_costs_{a.lmax}_{a.resid}.json"
    if os.path.exists(cf):
        c = json.load(open(cf))
    else:
        c = costs(t, a.lmax, a.resid)
        json.dump(c, open(cf, "w"))
    us = {k: t.cycles_to_us(v) for k, v in c.items()}
    print(f"各段程序(上下文容量 {a.lmax},编译 {time.time() - t0:.0f}s):" + ",".join(f"{k} {v:.0f} us" for k, v in us.items()))
    if not os.path.exists(a.results):
        return
    res = json.load(open(a.results))["results"]
    tot_base = tot_spec = 0.0
    for r in res:
        n_tok = len(r["tokens"])
        base = n_tok * us["target1"]
        spec = sum(us["blk16"] + us["target16"] + us[f"ctx{next(b for b in CTX_BUCKETS if b >= n)}"]
                   for n in r["accepted"])
        tot_base += base
        tot_spec += spec
        print(f"prompt {r['prompt']}:τ {r['tau']:5.2f},{n_tok} token:贪心 {base / 1e3:6.1f} ms,DFlash {spec / 1e3:6.1f} ms,"
              f"加速 {base / spec:.2f}x")
    acc = [n for r in res for n in r["accepted"]]
    per = us["blk16"] + us["target16"] + np.mean([us[f"ctx{next(b for b in CTX_BUCKETS if b >= n)}"] for n in acc])
    print(f"合计加速 {tot_base / tot_spec:.2f}x;每轮 {per:.0f} us = {per / us['target1']:.2f} 个单 token decode,"
          f"平均每轮出 {np.mean(acc):.2f} 个 token")


if __name__ == "__main__":
    main()
