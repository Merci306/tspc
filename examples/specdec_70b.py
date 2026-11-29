"""投机解码各方法在 TSP 上的代价:Llama-2-70B 目标模型(320 片,TP=8,每 stage 2 层),batch=1。

τ(每步平均接受 token 数)取决于 drafter 和数据,本脚本不臆造:给出每种方法的盈亏平衡点 τ*,
加速比 = 你实测的 τ / τ*。可以在 GPU 上跑真实 drafter 测出 τ,再代进来。
用法:python examples/specdec_70b.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target  # noqa: E402
from tspc.perfmodel import LLAMA2_70B  # noqa: E402
from tspc.specdec import evaluate, verify_curve  # noqa: E402


def main():
    t = Target()
    cfg = LLAMA2_70B
    print(f"== 目标模型一次验证 N 个 token 的耗时({cfg.name},320 片,TP=8)==")
    for n, us, ratio, bd in verify_curve(cfg, t):
        parts = "  ".join(f"{k} {v:6.0f}" for k, v in bd.items())
        print(f"  N={n:<4} {us:8.0f} us   x{ratio:5.2f}   分解(us): {parts}")

    print("\n== 各方法一步的代价(host 每步 2 us、链路每跳 0.5 us 为假设值)==")
    print(f"  {'方法':<14}{'草稿 us':>9}{'验证 us':>9}{'一步 us':>9}{'τ*':>7}  "
          f"{'τ=3':>7}{'τ=4':>7}{'τ=5':>7}{'τ=6':>7}   drafter 芯片  说明")
    for r in evaluate(cfg, t=t):
        sp = "".join(f"{r.speedup(x):6.2f}x" for x in (3, 4, 5, 6))
        print(f"  {r.method.name:<14}{r.draft_us:9.0f}{r.verify_us:9.0f}{r.step_us:9.0f}{r.tau_breakeven:7.2f}  "
              f"{sp}   {r.drafter_chips:>6}      {r.method.note}")
    ar = evaluate(cfg, t=t)[0].ar_us
    print(f"\n  普通自回归:{ar:.0f} us/token = {1e6 / ar:.0f} tok/s。表中 τ=x 列是该 τ 下相对自回归的加速比。")

    print("\n== 换一个装权重更快的设计(每拍 16 行):验证曲线的拐点前移 ==")
    for n, us, ratio, _ in verify_curve(cfg, t.with_(install_rows_per_cycle=16), ns=(1, 8, 16, 32, 64)):
        print(f"  N={n:<4} {us:8.0f} us   x{ratio:5.2f}")
    print("\n== 链路带宽翻 4 倍(每链路 60 GB/s):验证曲线的拐点后移 ==")
    for n, us, ratio, _ in verify_curve(cfg, t.with_(c2c_gbps=60.0), ns=(1, 8, 16, 32, 64)):
        print(f"  N={n:<4} {us:8.0f} us   x{ratio:5.2f}")


if __name__ == "__main__":
    main()
