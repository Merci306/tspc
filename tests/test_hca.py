"""DeepSeek V4 式 HCA(重压缩注意力)层的整层 decode 循环:host 维护压缩条目 + 滑动窗口,按步选普通 / 压缩程序。"""
import numpy as np
import pytest

from tspc import numerics as nm
from tspc.frontend_v4 import HCARunner, HCAShape, calibrate, random_weights, scratch_logits


@pytest.mark.parametrize("r,win,cmax,steps", [(4, 6, 8, 30), (20, 8, 2, 45)])
def test_hca_decode_loop(r, win, cmax, steps):
    """r = 20 时压缩器的 20 个抽头超过一条 VXM 指令的容量(8 个),分 8 + 8 + 4 三组经累加器 slot 接力。"""
    S = HCAShape(r=r, win=win, cmax=cmax)
    W = random_weights(S, seed=3)
    sc = calibrate(S, W)
    sim = HCARunner(S, W, sc, backend="sim", check=True)      # 每步与参考实现逐字节对拍
    toks = sim.generate(5, steps)
    assert len(sim.comp) == steps // S.r                       # 每满 r 个位置压缩一次
    assert len(set(toks)) > 3                                  # 真的在生成不同的 token
    # 独立的从头算:按定义拼出每一步的键值(压缩条目由全部历史重算),与芯片的 logits 逐字节一致
    prev = [5] + toks[:-1]
    for tr in sim.trace:
        t = tr["t"]
        assert tr["n_comp"] == t // S.r and tr["n_win"] == min(t, S.win)
        assert np.array_equal(tr["logits"], scratch_logits(S, W, sc, sim.hist, t, prev[t])), t
    # 静态时序:每种程序每步周期数相同,与已生成多少 token 无关;压缩步只多一点
    plain, comp = sim.cycles[False], sim.cycles[True]
    assert len(set(plain)) == 1 and len(set(comp)) == 1
    assert comp[0] < 1.2 * plain[0]
    # 压缩条目确实混入了旧信息:最后一步的键里压缩条目非零
    assert any(np.any(nm.decode(c, "e4m3") != 0) for c in sim.comp)
