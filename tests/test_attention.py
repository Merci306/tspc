"""注意力:decode、GQA、跨 tile 的 head、长上下文、树注意力 mask,以及完整的 transformer 块。"""
import numpy as np
import pytest

from tspc import Target, compile_mlir, random_inputs, reference, run
from tspc.models import attn_text, block_text, causal_mask, tree_mask


def check(text, mask, n_chips=1, tp=1, seed=0):
    c = compile_mlir(text, Target(), n_chips, tp)
    x = random_inputs(text, seed)
    x["mask"] = mask
    out, st = run(c, x)
    ref = reference(text, x)
    assert np.array_equal(out["out"], ref), f"不一致的元素:{np.sum(out['out'] != ref)} / {ref.size}"
    assert st.cycles == c.sched.makespan
    assert np.abs(ref.astype(int)).max() > 10            # 输出不是退化的全 0
    return c, st


@pytest.mark.parametrize("B,H,KVH,hd,Lc", [
    (1, 4, 4, 64, 100),       # decode,MHA
    (2, 8, 4, 128, 60),       # GQA;head 跨 320 的 tile 边界;kv 分 2 块
    (1, 4, 2, 128, 400),      # 上下文 401 > 320:概率分两块转置
    (1, 6, 6, 128, 30),       # kv 分 3 块:用到东侧的 SXM 和 MXM plane
])
def test_attention_matches_reference(B, H, KVH, hd, Lc):
    check(attn_text(B, H, KVH, hd, Lc), causal_mask(B, Lc))


def test_tree_attention_mask():
    """投机解码验证一棵树:token 1、2 是 token 0 的两个候选孩子,token 3 是 1 的孩子。"""
    check(attn_text(4, 4, 2, 64, 80), tree_mask([-1, 0, 0, 1], 80))


def test_mask_actually_matters():
    """换一个 mask,结果必须变化(防止 mask 被悄悄忽略)。"""
    text = attn_text(4, 4, 2, 64, 80)
    c = compile_mlir(text)
    x = random_inputs(text, 1)
    x["mask"] = tree_mask([-1, 0, 0, 1], 80)
    a, _ = run(c, x)
    x["mask"] = causal_mask(4, 80)
    b, _ = run(c, x)
    assert not np.array_equal(a["out"], b["out"])


def test_transformer_block():
    """完整 decoder 块:QKV 投影 -> 注意力(GQA,2 个新 token,因果 mask)-> O 投影 -> 残差 -> SwiGLU FFN -> 残差。"""
    check(block_text(2, 640, 10, 5, 64, 960, 50), causal_mask(2, 50))


def test_transformer_block_two_chips():
    check(block_text(1, 640, 10, 5, 64, 960, 40), causal_mask(1, 40), n_chips=2)
