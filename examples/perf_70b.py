"""第一步:在周期级模拟能跑的规模上校验解析性能模型;第二步:用它估算 70B 级模型的单 token decode。

用法:python examples/perf_70b.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target  # noqa: E402
from tspc.perfmodel import LLAMA2_70B, LLAMA3_8B, decoder_decode, validate_against_sim  # noqa: E402


def main():
    print("== 解析模型 vs 周期级模拟 ==")
    rows = validate_against_sim()
    errs = [abs(e) for *_, e in rows]
    print(f"  平均绝对误差 {sum(errs) / len(errs) * 100:.1f}%,最大 {max(errs) * 100:.1f}%\n")

    print("== batch=1 单 token decode 估算(上下文 2048,int8 权重)==")
    print("  注意:装权重速率、各单元延迟、链路延迟都是假设参数;注意力核心按 tsp.attention 的实现计时"
          "(对周期级模拟拟合),norm 未计入")
    t = Target()
    for cfg, plans in [(LLAMA3_8B, [(1, 1), (2, 1), (4, 1), (8, 1)]),
                       (LLAMA2_70B, [(4, 1), (8, 2), (8, 1)])]:
        for tp, lps in plans:
            r = decoder_decode(cfg, t, tp, lps)
            if not r["fits"]:
                print(f"  {r['model']:<12} tp={tp} 每 stage {lps} 层 -> {r['chips']:4d} 片: "
                      f"每片 {r['weights_per_chip_MB']:.0f} MB 权重,放不下(SRAM {t.sram_bytes / 1e6:.0f} MB)")
                continue
            bd = ", ".join(f"{k} {v:.0f}" for k, v in r["breakdown_us"].items())
            print(f"  {r['model']:<12} tp={tp} 每 stage {lps} 层 -> {r['chips']:4d} 片, 每片 {r['weights_per_chip_MB']:5.0f} MB | "
                  f"{r['us_per_token']:8.0f} us/token = {r['tok_per_s']:6.0f} tok/s | 分解(us): {bd}")
    print("\n  r=装权重速率的影响(Llama-2-70B, tp=8, 每 stage 1 层):")
    for rows_ in (4, 8, 16, 32):
        r = decoder_decode(LLAMA2_70B, t.with_(install_rows_per_cycle=rows_), 8, 1)
        print(f"    每拍装 {rows_:>2} 行 -> {r['tok_per_s']:6.0f} tok/s")


if __name__ == "__main__":
    main()
