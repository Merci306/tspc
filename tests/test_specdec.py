"""投机解码性能模型的几条定性结论(防止以后改模型时悄悄变掉)。"""
from tspc import Target
from tspc.perfmodel import LLAMA2_70B
from tspc.specdec import (
    best_bucket, draft_confidence, evaluate, expected_tau, expected_tau_by_bucket, select_verify_bucket, verify_curve,
)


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


def test_draft_confidence_and_dynamic_bucket_selection():
    """DFlash N=4/8/16 分桶置信度截断:按 drafter 置信度估 E[τ(n)] 并用 best_bucket 选出最优验证档位。"""
    import numpy as np

    # 3 个位置:第 0 个高置信,第 1 个中等,第 2 个接近均匀
    logits = np.array([[10.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ps = draft_confidence(logits)
    assert ps[0] > 0.99 and 0.5 < ps[1] < 0.7 and abs(ps[2] - 1 / 3) < 1e-6

    # 全 1 置信度 -> 验 n 个期望出 n 个;首位置 0 置信度 -> 任意 n 都只出 1 个
    assert abs(expected_tau([1.0] * 15, 16) - 16.0) < 1e-9
    assert abs(expected_tau([0.0] * 15, 16) - 1.0) < 1e-9

    # 模拟 Qwen3-8B N=4/8/16 一步代价(us)
    qwen_costs = {4: 750.0, 8: 920.0, 16: 1217.0}
    # 低置信度(第 1 个草稿就低)-> 选 N=4
    assert select_verify_bucket([0.1] * 15, qwen_costs) == 4
    # 中等置信度(前 6 个高、后面低)-> 选 N=8
    assert select_verify_bucket([0.95] * 6 + [0.05] * 9, qwen_costs) == 8
    # 高置信度(前 14 个都高)-> 选 N=16
    assert select_verify_bucket([0.96] * 15, qwen_costs) == 16
    # 阈值截断模式(min_conf=0.5):前 5 个 >= 0.5 -> 需要验 6 个 -> 向上落到 N=8
    assert select_verify_bucket([0.9, 0.8, 0.7, 0.6, 0.55, 0.2] + [0.1] * 9, qwen_costs, min_conf=0.5) == 8
    taus = expected_tau_by_bucket([0.9] * 15, (4, 8, 16))
    assert taus[4] < taus[8] < taus[16]
