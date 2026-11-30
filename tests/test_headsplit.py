"""注意力按 head 切:各组 head 在自己的芯片上对全部位置做注意力;QKV 谁要谁算;o_proj 按 head 组行切分。"""
import dataclasses

import pytest

from tspc import compile_mlir
from tspc.models import LMConfig, lm_text
from test_stack import check, lm_inputs


def cfg_of(L, G, rs=0, fmt=""):
    return LMConfig(n_layers=L, d=640, heads=8, kv_heads=4, head_dim=80, ffn=1280, head_shards=G, row_shards=rs,
                    row_o=False, row_fmt=fmt)


@pytest.mark.parametrize("G,tp,rs,fmt", [(2, 2, 0, ""), (4, 4, 0, ""), (4, 4, 4, "e4m3x2"), (4, 4, 0, "e4m3")])
def test_headsplit_byte_exact(G, tp, rs, fmt):
    """G = 4 时每组 2 个 head = 160 列:组的边界落在 320 列的 tile 中间,相邻两组共用一个 q tile 和一个输出 tile。"""
    cfg = cfg_of(2, G, rs, fmt)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=tp, tp=tp, reuse_layers=False, cache=False)
    check(text, lm_inputs(cfg, 1), c)


def test_headsplit_multi_token_and_pipeline():
    """验证多个 token + 层模板复用 + 两个流水线 stage。"""
    cfg = cfg_of(4, 2, 2, "e4m3x2")
    text = lm_text(cfg, 3)
    c = compile_mlir(text, n_chips=4, tp=2, reuse_layers=True, cache=False)
    assert c.info is not None and c.info["stages"] == 2
    check(text, lm_inputs(cfg, 3), c)


def test_headsplit_same_attention_numerics():
    """按 head 切不改变注意力本身的数值(各 head 独立):只切 head、o_proj 用 float32 部分和时,
    与不切分只差 o_proj 部分和的舍入(个别码字)。"""
    import numpy as np
    from tspc.driver import reference_all
    a, b = cfg_of(2, 1), cfg_of(2, 4)
    x = lm_inputs(a, 1)
    d = np.abs(reference_all(lm_text(a, 1), x)["out"].astype(int) - reference_all(lm_text(b, 1), x)["out"].astype(int))
    assert d.max() <= 1
