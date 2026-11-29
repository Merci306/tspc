"""RMSNorm,以及完整小语言模型(多层 decoder + norm + lm_head,多返回值)的前向。"""
import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, run
from tspc.driver import reference_all
from tspc.models import LMConfig, causal_mask, lm_text, lm_weights, rmsnorm_text


@pytest.mark.parametrize("B,D,fmt", [(2, 640, "i8"), (3, 500, "i8"), (6, 768, "i8"), (6, 768, "f8E4M3FN")])
def test_rmsnorm(B, D, fmt):
    """(6, 768) 覆盖过一个真实 bug:同一累加器 slot 的多次 matvec 被乱序调度(需要 3 个 tile、多个 token 才会触发)。"""
    text = rmsnorm_text(B, D).replace(f"tensor<{B}x{D}xi8>", f"tensor<{B}x{D}x{fmt}>")
    c = compile_mlir(text)
    x = random_inputs(text, seed=D)
    out, st = run(c, x)
    ref = reference_all(text, x)["out"]
    assert np.array_equal(out["out"], ref)
    assert st.cycles == c.sched.makespan
    assert np.abs(ref.astype(int)).max() > 10


@pytest.mark.parametrize("N", [1, 3])
def test_lm_forward_all_outputs(N):
    cfg = LMConfig(n_layers=2)
    text = lm_text(cfg, N)
    c = compile_mlir(text)
    w = lm_weights(cfg)
    rng = np.random.default_rng(N)
    inputs = {k: v for k, v in w.items() if k != "emb"}
    inputs["x"] = w["emb"][rng.integers(0, cfg.vocab, N)]
    m = np.zeros((N, cfg.lmax + N), np.int8)
    m[:, :10] = 1                                   # 前 10 行 cache 有效
    m[:, cfg.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(cfg.n_layers):
        inputs[f"kcL{l}"] = rng.integers(-128, 128, (cfg.lmax, cfg.kvd), dtype=np.int8)
        inputs[f"vcL{l}"] = rng.integers(-128, 128, (cfg.lmax, cfg.kvd), dtype=np.int8)
    out, st = run(c, inputs)
    ref = reference_all(text, inputs)
    assert set(out) == set(ref) == {"out", "out1", "out2", "out3", "out4"}     # logits + 每层 k、v
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
