"""持久化编译缓存:命中后结果与周期数不变;硬件参数不同不能误命中。"""
import numpy as np

from tspc import Target, compile_mlir, random_inputs, run
from test_e2e import mlp


def test_cache_hit_and_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TSPC_CACHE_DIR", str(tmp_path))
    text = mlp(1, [640, 640, 320])
    c1 = compile_mlir(text, cache=True)
    c2 = compile_mlir(text, cache=True)
    assert not c1.from_cache and c2.from_cache
    x = random_inputs(text)
    o1, s1 = run(c1, x)
    o2, s2 = run(c2, x)
    assert np.array_equal(o1["out"], o2["out"]) and s1.cycles == s2.cycles
    c3 = compile_mlir(text, Target().with_(lat_mxm=30), cache=True)        # 不同硬件 -> 不同的键
    assert not c3.from_cache and c3.sched.makespan != c1.sched.makespan
