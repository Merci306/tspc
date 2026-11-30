"""硬件参数:影子缓冲深度(每个 plane 能提前装几个 tile)。"""
import pytest

from tspc import Target, compile_mlir, run
from tspc.models import LMConfig, lm_text
from tspc.sim import Hazard
from test_stack import check, lm_inputs


@pytest.mark.parametrize("depth", [2, 4])
def test_shadow_depth_byte_exact_and_faster(depth):
    """影子缓冲多于 1 个时,权重可以提前好几个 tile 装:结果逐字节不变,周期不多于双缓冲。"""
    cfg = LMConfig(n_layers=2)
    text = lm_text(cfg, 1)
    base = compile_mlir(text, cache=False)
    c = compile_mlir(text, Target(shadow_depth=depth), cache=False)
    check(text, lm_inputs(cfg, 1), c)
    assert c.sched.makespan <= base.sched.makespan


def test_shadow_depth_mismatch_is_caught():
    """为 4 个影子缓冲编译、在只有 2 个的芯片上跑:模拟器报“影子缓冲已满”。"""
    cfg = LMConfig(n_layers=1)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, Target(shadow_depth=4), cache=False)
    with pytest.raises(Hazard, match="影子缓冲已满"):
        run(c, lm_inputs(cfg, 1), hw=Target(shadow_depth=2))
