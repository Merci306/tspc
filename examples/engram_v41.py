"""DeepSeek V4.1-Flash 的 Engram(n-gram 条件记忆)在 TSP 上的代价。

用法:
  python examples/engram_v41.py <V4.1-Flash 的 config.json>            # 性能模型:片上代价、host 取数能否藏住
  python examples/engram_v41.py <config.json> --sim                    # 另在模拟芯片上编译真实尺寸的 Engram 块对照
  python examples/engram_v41.py --fit                                  # 重新拟合 zoo.ENGRAM_FIT(周期级模拟扫一遍)

结论在 README 的 “Engram” 一节。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target  # noqa: E402
from tspc.driver import compile_mlir  # noqa: E402
from tspc.frontend_engram import V41, EngramShape, cost_quant, table_primes  # noqa: E402
from tspc.perfmodel import Layer, chain_cycles  # noqa: E402
from tspc.zoo import engram_core_cycles, estimate, load  # noqa: E402


def proj_text(S: EngramShape, N: int) -> str:
    """只有 Engram 投影(W_V 与 M 个 W_K)的程序:拟合时用整块减去它,得到“核心”的周期。"""
    E, d = S.E, S.d
    T = lambda n, e="f8E4M3FN": f"tensor<{N}x{n}x{e}>"      # noqa: E731
    args, body, rets = [f"%e: {T(E)}"], ["  %c0 = arith.constant 0 : i32"], []
    for w in ["v"] + [f"k{m}" for m in range(S.M)]:
        args += [f"%w{w}: tensor<{E}x{d}xi8>", f"%s{w}: tensor<{d}xf32>"]
        body += [f"  %e{w} = tensor.empty() : {T(d, 'i32')}",
                 f"  %z{w} = linalg.fill ins(%c0 : i32) outs(%e{w} : {T(d, 'i32')}) -> {T(d, 'i32')}",
                 f"  %a{w} = linalg.matmul ins(%e, %w{w} : {T(E)}, tensor<{E}x{d}xi8>) outs(%z{w} : {T(d, 'i32')}) "
                 f"-> {T(d, 'i32')}",
                 f'  %y{w} = "tsp.requant_pc"(%a{w}, %s{w}) : ({T(d, "i32")}, tensor<{d}xf32>) -> {T(d)}']
        rets.append(f"%y{w}")
    tys = ", ".join([T(d)] * len(rets))
    body.append(f"  func.return {', '.join(rets)} : {tys}")
    return f"func.func @p({', '.join(args)}) -> ({tys}) {{\n" + "\n".join(body) + "\n}\n"


def fit(t: Target):
    import numpy as np
    rows = []
    for d in (1280, 2560, 5120):
        for M in (1, 2, 4):
            for N in (1, 5):
                S = EngramShape(d=d, M=M, max_n=4, heads=8, hd=256)
                full = compile_mlir(cost_quant(S).mlir(N), t, 8, 8).sched.makespan
                proj = compile_mlir(proj_text(S, N), t, 8, 8).sched.makespan
                rows.append((d, M, N, full - proj))
                print(f"  d={d} M={M} N={N}: 核心 {full - proj} 拍", flush=True)
    A = np.array([[1, M, M * (d // t.vl) * N, d // t.vl] for d, M, N, _ in rows], float)
    y = np.array([r[3] for r in rows], float)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    err = (A @ coef - y) / y
    print(f"ENGRAM_FIT = ({', '.join(f'{c:.1f}' for c in coef)})   拟合误差 平均 {np.abs(err).mean() * 100:.1f}%,"
          f"最大 {np.abs(err).max() * 100:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--tokenizer", help="V4.1-Flash 的 tokenizer.json(可选,核对压缩后的词表大小;需要 tokenizers 库)")
    a = ap.parse_args()
    t = Target()
    if a.fit:
        fit(t)
        return
    with open(a.config, encoding="utf-8") as f:
        c = json.load(f)
    c = {**c, **c.get("text_config", {})}
    m = load(a.config, "DeepSeek-V4.1-Flash")
    eg = m.engram
    print("== Engram 结构(config)==")
    print(f"  层 {list(eg.layers)};每 token 每层 {eg.rows} 行 × {eg.hd} 维 = {eg.E} 维(FP8 {eg.bytes_per_token} B);"
          f"hyper-connection {eg.M} 路")
    p = table_primes(eg.layers, c["engram_max_ngram_size"], c["engram_n_heads"], c["engram_vocab_size"])
    sums = [sum(sum(r) for r in p[l]) for l in eg.layers]
    print(f"  表行数按参考实现的素数取法:{sums};config:{c['engram_num_embeddings']} -> "
          f"{'逐位相同' if sums == list(c['engram_num_embeddings']) else '不同!'}")
    if a.tokenizer:
        from tspc.frontend_engram import compress_lookup
        lut = compress_lookup(a.tokenizer)
        nv = int(lut.max()) + 1
        print(f"  词表压缩按参考实现:{len(lut)} -> {nv};config:{c['engram_compressed_vocab_size']} -> "
              f"{'逐位相同' if nv == c['engram_compressed_vocab_size'] else '不同!'}")
    print(f"  大表 {sum(eg.table_params) / 1e9:.0f}B 参数(FP8 {sum(eg.table_params) / 1e9:.0f} GB)放 host;"
          f"片上投影每层 {eg.onchip_params / 1e6:.0f}M 参数")

    print(f"\n== decode(batch 1,上下文 {a.ctx})==")
    r = estimate(m, t, ctx=a.ctx)
    e = r["engram"]
    print(f"  {r['chips']} 颗芯片(stage 宽 {r['tp']}),{r['us_per_token']:.0f} us/token = {r['tok_s']:.0f} tok/s")
    print(f"  Engram 片上计算:+{e['onchip_us']:.1f} us/token({e['onchip_us'] / r['us_per_token'] * 100:.1f}%)")
    for L in e["layers"]:
        verdict = "藏得住" if L["stall_us"] == 0 else f"多等 {L['stall_us']:.1f} us"
        print(f"  第 {L['layer']:2d} 层:预取窗口 {L['window_us']:6.1f} us,host 取数 {L['fetch_us']:.1f} us [假设] -> {verdict}")
    print(f"  每 token 从 host 送 {e['bytes_per_token'] / 1024:.0f} KB,带宽只要 {e['host_GBps_needed'] * 1e3:.0f} MB/s")
    print(f"  若把大表也放进 SRAM:还要 {e['table_chips_if_onchip']} 颗芯片(现在全模型 {r['chips']} 颗)")
    w1 = e["layers"][0]["window_us"]
    print(f"  第 {e['layers'][0]['layer']} 层的窗口最紧:host 取数(比送 embedding 多出的延迟)只要 < {w1:.1f} us 就零开销")

    print("\n== 批量 / 验证多个 token 时(核心周期按 N ≤ 5 拟合,B = 16 是外推)==")
    for B in (1, 5, 16):
        rb = estimate(m, t, ctx=a.ctx, batch=B)
        eb = rb["engram"]
        L0 = eb["layers"][0]
        print(f"  B={B:3d}:{rb['us_per_token']:6.0f} us/步,Engram 片上 +{eb['onchip_us']:.1f} us;第 {L0['layer']} 层窗口 "
              f"{L0['window_us']:.1f} us、取数 {L0['fetch_us']:.1f} us,多等 {eb['stall_us']:.1f} us")

    if a.sim:
        print("\n== 模拟芯片(TP = 8,真实尺寸的一个 Engram 块)vs 性能模型 ==")
        for N in (1, 5):
            t0 = time.time()
            full = compile_mlir(cost_quant(V41).mlir(N), t, 8, 8).sched.makespan
            model = chain_cycles([Layer(V41.E, (1 + V41.M) * V41.d, N, "engram k/v"),
                                  Layer(0, V41.M * V41.d, N, "engram core",
                                        fixed=engram_core_cycles(t, V41.d, V41.M, N))], t, 8, 8)
            print(f"  N={N}:模拟 {full} 拍 = {t.cycles_to_us(full):.2f} us;模型 {model} 拍 = {t.cycles_to_us(model):.2f} us"
                  f"(编译 {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
