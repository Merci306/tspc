"""投机解码性能模型的几条定性结论(防止以后改模型时悄悄变掉)。"""
from tspc import Target
from tspc.perfmodel import LLAMA2_70B
from tspc.specdec import best_bucket, evaluate, verify_curve


def test_verify_nearly_free_for_small_n():
    curve = {n: r for n, _, r, _ in verify_curve(LLAMA2_70B, ns=(1, 4, 8, 32))}
    assert curve[4] < 1.15 and curve[8] < 1.25      # 小 N:N 个 token 共享一次装权重(注意力的合并流量随 N 增长,不再近乎免费)
    assert curve[32] > 1.4                           # 大 N:TP all-gather 的链路带宽成为瓶颈


def test_faster_links_move_the_knee():
    slow = {n: r for n, _, r, _ in verify_curve(LLAMA2_70B, ns=(1, 32))}
    fast = {n: r for n, _, r, _ in verify_curve(LLAMA2_70B, Target().with_(c2c_gbps=60.0), ns=(1, 32))}
    assert fast[32] - 1 < 0.5 * (slow[32] - 1)       # 增量的大头(约六成)来自链路


def test_breakeven_and_bucket_choice():
    res = {r.method.name: r for r in evaluate(LLAMA2_70B)}
    assert all(r.tau_breakeven > 1.0 for r in res.values())
    assert res["DDTree"].tau_breakeven > res["DFlash"].tau_breakeven     # 树更大,验证更贵
    costs = {8: res["DSpark(验 8)"].step_us, 16: res["DSpark(验 16)"].step_us}
    assert best_bucket(costs, {8: 4.0, 16: 4.2}) == 8      # 多验 8 个只多接受 0.2 个:不值
    assert best_bucket(costs, {8: 4.0, 16: 7.0}) == 16
