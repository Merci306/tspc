"""静态校验(只核对时序与资源,不做数值运算):正确的程序通过,挪动一条指令 / 换硬件参数会被抓出来。"""
import copy
import time

import pytest

from tspc import Target, compile_mlir, run
from tspc.driver import verify
from tspc.models import LMConfig, lm_text
from tspc.sim import Hazard
from test_stack import lm_inputs


def _c(L=2, chips=2, tp=1):
    cfg = LMConfig(n_layers=L)
    return cfg, compile_mlir(lm_text(cfg, 1), n_chips=chips, tp=tp, cache=False)


def test_verify_passes_and_is_faster():
    cfg, c = _c(L=3, chips=4, tp=2)
    t0 = time.time()
    st = verify(c)
    tv = time.time() - t0
    assert st.cycles == c.sched.makespan
    t0 = time.time()
    run(c, lm_inputs(cfg, 1))
    assert tv < 0.6 * (time.time() - t0)                      # 不算数值,快得多


@pytest.mark.parametrize("op", ["tsp.recv", "tsp.matvec_out", "tsp.vxm", "tsp.write"])
def test_verify_catches_shifted_instruction(op):
    _, c = _c()
    b = copy.deepcopy(c.binary)
    victim = next(i for i in b.instrs if i.op == op and (op != "tsp.write" or i.cycle > 50))
    victim.cycle -= 1                                         # 早一拍:数据还没到 / 读到了别的值 / 写早了
    b.instrs.sort(key=lambda i: i.cycle)
    c2 = copy.copy(c)
    c2.binary = b
    with pytest.raises(Hazard):
        verify(c2)


def test_verify_catches_wrong_hardware():
    """为一种硬件编译、按另一种硬件(链路延迟不同)校验。"""
    _, c = _c(chips=2)
    with pytest.raises(Hazard):
        verify(c, hw=Target(c2c_latency_ns=600.0))
