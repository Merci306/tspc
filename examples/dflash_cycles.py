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
from tspc.stack import compile_stacked  # noqa: E402

ST = LlamaShape(36, 4096, 32, 8, 128, 12288, 151936, 1e-6, 1e6, qk_norm=True)        # Qwen3-8B
SD = LlamaShape(5, 4096, 32, 8, 128, 12288, 151936, 1e-6, 1e6, qk_norm=True)         # DFlash drafter
CTX_BUCKETS = (1, 2, 4, 8, 16)
VERIFY_BUCKETS = (4, 8, 16)


def fake(S, lmax, resid="bf16", head_shards=1, attn_shards=1, o_fmt="", down_shards=0, down_fmt=""):
    return QuantLlama(S, lmax, weights=defaultdict(lambda: 0.01), act=defaultdict(lambda: 0.01), out_fmt="bf16",
                      resid_fmt=resid, head_shards=head_shards, attn_shards=attn_shards, o_fmt=o_fmt,
                      down_shards=down_shards, down_fmt=down_fmt)


def _compile_one_cost(args):
    key, text, t, chips, tp, head_alone, is_stacked = args
    if is_stacked:
        return key, compile_stacked(text, t, n_chips=chips, tp=tp, materialize=False, head_alone=head_alone).sched.makespan
    return key, compile_mlir(text, t, n_chips=chips, tp=tp, cache=True).sched.makespan


def costs(t, lmax, resid="bf16", target_chips=288, drafter_chips=48, ctx_chips=8, tp=8,
          verify_buckets=VERIFY_BUCKETS, workers: int = 1, head_shards: int = 1, attn_shards: int = 1,
          o_fmt: str = "", down_shards: int = 0, down_fmt: str = ""):
    """各段程序的周期数:{名字: 周期}。默认编译目标模型 N=1 以及验证档位 N=4/8/16。"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    jobs = []
    tgt = fake(ST, lmax, resid, head_shards=head_shards, attn_shards=attn_shards, o_fmt=o_fmt,
               down_shards=down_shards, down_fmt=down_fmt)
    jobs.append(("target1", tgt.mlir(1), t, target_chips, tp, False, True))
    for n in verify_buckets:
        n = int(n)
        # 只有 5 层带特征输出,与别的层结构不同,层模板编译不接受:用不带特征(下界)和每层都带特征(上界)夹住
        tgt.hidden_out = ()
        jobs.append((f"target{n}_lo", tgt.mlir(n), t, target_chips, tp, False, True))
        tgt.hidden_out = tuple(range(ST.n_layers))
        jobs.append((f"target{n}", tgt.mlir(n), t, target_chips, tp, False, True))
    dr = fake(SD, lmax, resid, head_shards=head_shards, attn_shards=attn_shards, o_fmt=o_fmt,
              down_shards=down_shards, down_fmt=down_fmt)
    jobs.append(("blk16", dr.mlir(16), t, drafter_chips, tp, True, True))
    qd = QuantDFlash(SD, DFlashCfg(), dr, cw=defaultdict(lambda: 0.01), cact={"": defaultdict(lambda: 0.01)})
    for n in CTX_BUCKETS:
        jobs.append((f"ctx{n}", qd.ctx_mlir(n), t, ctx_chips, tp, False, False))

    if workers and workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as ex:
            return dict(ex.map(_compile_one_cost, jobs))
    return dict(_compile_one_cost(j) for j in jobs)


def bucket_step_costs(cost_map: dict, verify_buckets=VERIFY_BUCKETS) -> dict[int, float]:
    """每档验证长度 n 的一步代价(周期数或 us):blk16 + target{n} + ctx(对应档位),供 specdec.best_bucket 使用。"""
    out = {}
    for n in verify_buckets:
        n = int(n)
        cn = next((b for b in CTX_BUCKETS if b >= min(n, max(CTX_BUCKETS))), max(CTX_BUCKETS))
        out[n] = float(cost_map["blk16"] + cost_map[f"target{n}"] + cost_map.get(f"ctx{cn}", cost_map.get("ctx4", 0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="dflash_chip.json")
    ap.add_argument("--lmax", type=int, default=512)
    ap.add_argument("--resid", default="bf16", choices=["act", "bf16"])
    ap.add_argument("--verify-buckets", default="4,8,16", help="要编译的验证档位,逗号分隔")
    ap.add_argument("--workers", type=int, default=1, help="多进程并行编译各档程序(spawn)")
    ap.add_argument("--head-shards", type=int, default=1, help="注意力按 head 切组数(如 8)")
    ap.add_argument("--attn-shards", type=int, default=1, help="注意力序列并行段数")
    ap.add_argument("--o-fmt", default="", help="head_shards>1 时 o_proj 部分和格式: '' / e4m3x2 / e4m3")
    ap.add_argument("--down-shards", type=int, default=0, help="FFN down 行切分段数(0 = 关闭)")
    ap.add_argument("--down-fmt", default="", help="down 行切分部分和格式: '' / e4m3x2 / e4m3")
    a = ap.parse_args()
    vbuckets = tuple(int(x) for x in a.verify_buckets.split(",") if x.strip())
    t = Target()
    t0 = time.time()
    tag = (f"_h{a.head_shards}" if a.head_shards > 1 else "") + (f"_s{a.attn_shards}" if a.attn_shards > 1 else "") + \
          (f"_o{a.o_fmt}" if a.o_fmt else "") + (f"_d{a.down_shards}{a.down_fmt}" if a.down_shards else "")
    cf = f"dflash_costs_{a.lmax}_{a.resid}{tag}.json"
    c = json.load(open(cf)) if os.path.exists(cf) else {}
    need_keys = {"target1", "blk16"} | {f"target{n}" for n in vbuckets} | {f"ctx{n}" for n in CTX_BUCKETS}
    if not need_keys <= set(c):
        c.update(costs(t, a.lmax, a.resid, verify_buckets=vbuckets, workers=a.workers,
                       head_shards=a.head_shards, attn_shards=a.attn_shards, o_fmt=a.o_fmt,
                       down_shards=a.down_shards, down_fmt=a.down_fmt))
        json.dump(c, open(cf, "w"))
    us = {k: t.cycles_to_us(v) for k, v in c.items()}
    print(f"各段程序(上下文容量 {a.lmax},残差 {a.resid},编译 {time.time() - t0:.1f}s):"
          + ", ".join(f"{k} {v:.0f} us" for k, v in us.items()))
    step_us = bucket_step_costs(us, vbuckets)
    for n in vbuckets:
        ratio = us[f"target{n}"] / us["target1"]
        be = step_us[n] / us["target1"]
        print(f"  验证档 N={n:2d}:target {us[f'target{n}']:.0f} us({ratio:.2f}x 单 token),"
              f"整轮 {step_us[n]:.0f} us,盈亏平衡 τ* = {be:.2f}")
    if not os.path.exists(a.results):
        return
    res = json.load(open(a.results))["results"]
    tot_base = tot_spec = 0.0
    all_b = []
    for r in res:
        n_tok = len(r["tokens"])
        base = n_tok * us["target1"]
        bks = r.get("buckets_used") or [16] * len(r["accepted"])
        all_b.extend(bks)
        spec = sum(us["blk16"] + us[f"target{b}"] + us[f"ctx{next(cb for cb in CTX_BUCKETS if cb >= n)}"]
                   for n, b in zip(r["accepted"], bks))
        tot_base += base
        tot_spec += spec
        print(f"prompt {r['prompt']}:τ {r['tau']:5.2f},{n_tok} token:贪心 {base / 1e3:6.1f} ms,DFlash {spec / 1e3:6.1f} ms,"
              f"加速 {base / spec:.2f}x")
    acc = [n for r in res for n in r["accepted"]]
    per = tot_spec / max(1, len(acc))
    b_stat = ", ".join(f"N={b}:{all_b.count(b)}({all_b.count(b) / len(all_b) * 100:.0f}%)"
                       for b in sorted(set(all_b)))
    print(f"合计加速 {tot_base / tot_spec:.2f}x;每轮 {per:.0f} us = {per / us['target1']:.2f} 个单 token decode,"
          f"平均每轮出 {np.mean(acc):.2f} 个 token;分桶占比: {b_stat}")


if __name__ == "__main__":
    main()
