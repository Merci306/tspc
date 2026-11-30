"""层模板复用跨流水线 stage、混合层型、多跳路由、不展开指令表的大模型编译。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.models import LMConfig, lm_text
from tspc.stack import compile_stacked
from test_stack import check, lm_inputs


@pytest.mark.parametrize("L,n_chips,tp", [(4, 2, 1), (4, 4, 2), (5, 2, 1), (3, 3, 1)])
def test_stacked_pipeline(L, n_chips, tp):
    """层分到多个 stage:stage 内用内部模板,stage 末层用边界模板把残差流送到下一组芯片。"""
    cfg = LMConfig(n_layers=L)
    text = lm_text(cfg, 2)
    c = compile_mlir(text, n_chips=n_chips, tp=tp, reuse_layers=True)
    assert c.info is not None and c.info["stages"] == n_chips // tp
    check(text, lm_inputs(cfg, 2), c)
    full = compile_mlir(text, n_chips=n_chips, tp=tp, reuse_layers=False)
    assert c.sched.makespan <= 1.15 * full.sched.makespan, (c.sched.makespan, full.sched.makespan)


def test_cross_node_multihop():
    """tp=8:每个 stage 一个 node,node 之间只有 7 号芯片 -> 下一个 node 0 号芯片的链路,残差流要多跳转发。"""
    cfg = LMConfig(n_layers=2)
    text = lm_text(cfg, 1)
    x = lm_inputs(cfg, 1)
    full = compile_mlir(text, n_chips=16, tp=8, reuse_layers=False)
    check(text, x, full)
    hops = [i for i in full.binary.instrs if i.op == "tsp.send" and i.chip < 8 and i.args["link"] == 7]
    assert hops                                                # 确实经过了 node 间链路
    c = compile_mlir(text, n_chips=16, tp=8, reuse_layers=True)
    assert c.info is not None and c.info["stages"] == 2
    check(text, x, c)


def test_hybrid_period_stacked():
    """3 层 GDN + 1 层注意力 重复 2 次:找到周期 P = 4,4 层合成一个模板。"""
    from tspc.frontend_qwen import HybridShape, quantize, random_weights
    from tspc.specrun import LM
    S = HybridShape(types=("gdn", "gdn", "gdn", "attn") * 2)
    W = random_weights(S, seed=5)
    qm = quantize(S, W, np.random.default_rng(6).integers(0, S.vocab, 16), lmax=16)
    text = qm.mlir(1)
    c = compile_mlir(text, reuse_layers=True)
    assert c.info is not None and c.info["layers"] == 2 and c.info["period"] == 4
    lm = LM(qm, backend="ref")
    x = dict(qm.weights_for(S.n_layers))
    x.update(qm.step_inputs([3], [0]))
    x["mask"] = np.zeros((1, qm.lmax + 1), np.int8)
    x["mask"][0, qm.lmax] = 1
    rng = np.random.default_rng(0)
    for nm, kind, shape, dt in lm.spec:
        x[nm] = rng.normal(0, 0.2, shape).astype(np.float32) if kind == "state" else rng.integers(-60, 60, shape).astype(np.int8)
    check(text, x, c)


def test_unmaterialized_matches():
    """不展开指令表:总周期与展开后完全相同(段级调度是同一套)。"""
    cfg = LMConfig(n_layers=4)
    text = lm_text(cfg, 1)
    a = compile_stacked(text, n_chips=2, tp=1)
    b = compile_stacked(text, n_chips=2, tp=1, materialize=False)
    assert b.binary is None and b.sched.makespan == a.sched.makespan and b.sched.n_instr == a.sched.n_instr


def test_tp8_seqpar_cross_node_stacked():
    """大模型的形状特征缩小版:tp = 8、注意力 8 段序列并行、2 个 stage 跨 node;层模板复用后逐字节对拍。"""
    cfg = LMConfig(n_layers=4, d=640, heads=8, kv_heads=4, head_dim=80, ffn=1280, vocab=640, lmax=64, attn_shards=8)
    text = lm_text(cfg, 1)
    c = compile_mlir(text, n_chips=16, tp=8, reuse_layers=True)
    assert c.info is not None and c.info["stages"] == 2
    check(text, lm_inputs(cfg, 1), c)


@pytest.mark.parametrize("L,n_chips", [(3, 3), (4, 3)])
def test_head_alone_stage(L, n_chips):
    """head 单独占最后一个 stage(大模型最后一个 stage 放不下 层 + lm_head 时):前面各 stage 放层。"""
    cfg = LMConfig(n_layers=L)
    text = lm_text(cfg, 1)
    c = compile_stacked(text, n_chips=n_chips, tp=1, head_alone=True)
    assert c.info["stages"] == n_chips
    check(text, lm_inputs(cfg, 1), c)
