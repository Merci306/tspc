"""norm 与残差加融进矩阵乘。"""
import numpy as np
import pytest

from tspc import compile_mlir
from tspc.driver import reference_all
from tspc.models import LMConfig, lm_text
from tspc.numerics import decode
from test_stack import check, lm_inputs


@pytest.mark.parametrize("chips,tp,extra", [(1, 1, {}), (2, 2, {}), (4, 4, dict(head_shards=4, row_shards=4, row_o=False,
                                                                                    row_fmt="e4m3x2"))])
def test_fold_norm_byte_exact(chips, tp, extra):
    """RMSNorm 融进矩阵乘:r 在各芯片上算一份存进 slot,QKV / gate、up 直接吃残差流、输出时乘 r;逐字节对拍。"""
    cfg = LMConfig(n_layers=2, d=640, heads=8, kv_heads=4, head_dim=80, ffn=1280, fold_norm=True, **extra)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=chips, tp=tp, reuse_layers=False, cache=False)
    x = lm_inputs(cfg, 1)
    check(text, x, c)
    y = decode(reference_all(text, x)["out"], "i8")
    assert np.abs(y).max() < 127 and np.unique(y).size > 20          # 输出没有饱和、确实有内容


def test_fold_norm_stacked():
    cfg = LMConfig(n_layers=4, d=640, heads=8, kv_heads=4, head_dim=80, ffn=1280, fold_norm=True)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=4, tp=2, reuse_layers=True, cache=False)
    assert c.info is not None
    check(text, lm_inputs(cfg, 1), c)


def test_fold_norm_hf_llama():
    """HF LLaMA 前端:norm 权重沿输入维折进 QKV / gate、up,逐通道量化;rms_r + requant_r(逐通道 scale)逐字节对拍。"""
    from tspc.frontend_hf import quantize
    from tspc.models import causal_mask
    from tspc.numerics import encode
    from test_stack import _tiny_llama
    S, W, rng = _tiny_llama()
    qm = quantize(S, W, rng.integers(0, S.vocab, 24), lmax=32, fold_norm=True)
    N = 2
    text = qm.mlir(N)
    assert "tsp.rms_r" in text and "tsp.rmsnorm" in text          # 末层 norm(lm_head 前)照旧
    inputs = dict(qm.weights_for(S.n_layers))
    inputs.update(qm.step_inputs([5, 9], [7, 8]))
    m = np.zeros((N, qm.lmax + N), np.int8)
    m[:, :7] = 1
    m[:, qm.lmax:] = causal_mask(N, 0)
    inputs["mask"] = m
    for l in range(S.n_layers):
        inputs[f"kcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
        inputs[f"vcL{l}"] = encode(rng.normal(0, 30, (qm.lmax, S.kvd)), "e4m3")
    c = compile_mlir(text, reuse_layers=True, cache=False)
    assert c.info is not None
    check(text, inputs, c)
