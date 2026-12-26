"""DFlash 块扩散 drafter 上模拟芯片:目标程序返回特征层输出、ctx 程序、块程序逐字节对拍;
host 循环(参考实现与模拟芯片两种后端)的输出必须与目标模型逐 token 贪心完全相同。"""
import math

import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.frontend_dflash import DFlashCfg, ctx_float, draft_float, quantize_dflash
from tspc.frontend_hf import LlamaShape, float_forward, quantize, variant
from tspc.models import causal_mask
from tspc.numerics import encode
from tspc.specrun import LM, DFlashDrafter, argmax, greedy, spec_dflash

D, H, KVH, HD, FF, V = 320, 5, 1, 128, 640, 640
CFG = DFlashCfg(layers=(0, 2), block=4, mask_id=V - 1)


def _layer(rng, d=D):
    n = lambda o, i: rng.normal(0, 1 / math.sqrt(i), (o, i))      # noqa: E731
    return {"n1": 1 + 0.2 * rng.normal(size=d), "n2": 1 + 0.2 * rng.normal(size=d),
            "q": n(H * HD, d), "k": n(KVH * HD, d), "v": n(KVH * HD, d), "o": n(d, H * HD),
            "qn": 1 + 0.3 * rng.normal(size=HD), "kn": 1 + 0.3 * rng.normal(size=HD),
            "g": n(FF, d), "u": n(FF, d), "d": n(d, FF)}


def models(resid="act"):
    rng = np.random.default_rng(0)
    St = LlamaShape(4, D, H, KVH, HD, FF, V, 1e-6, 1e6, qk_norm=True)
    Wt = {"emb": rng.normal(0, 1, (V, D)), "lm": rng.normal(0, 1 / math.sqrt(D), (V, D)),
          "nf": 1 + 0.2 * rng.normal(size=D)}
    for l in range(St.n_layers):
        Wt[l] = _layer(rng)
    Sd = LlamaShape(2, D, H, KVH, HD, FF, V, 1e-6, 1e6, qk_norm=True)
    Wd = {"emb": Wt["emb"], "lm": Wt["lm"], "nf": 1 + 0.2 * rng.normal(size=D),
          "fc": rng.normal(0, 1 / math.sqrt(2 * D), (D, 2 * D)), "hn": 1 + 0.2 * rng.normal(size=D)}
    for l in range(Sd.n_layers):
        Wd[l] = _layer(rng)
    calib = rng.integers(0, V - 1, 24)
    rec_t, hid = {}, {}
    float_forward(St, Wt, calib, rec_t, hid=hid)
    feat = np.concatenate([hid[l + 1] for l in CFG.layers], -1)
    rec_t["feat"] = float(np.abs(feat).max())
    qt = quantize(St, Wt, None, lmax=32, out_fmt="bf16", resid_fmt=resid, rec=rec_t)
    qt.hidden_out = CFG.layers
    rec_c, rec_b = {}, {}
    ctx = ctx_float(Sd, Wd, feat[:16], range(16), rec_c)
    for s in (16, 18):
        draft_float(Sd, Wd, [(k[:s], v[:s]) for k, v in ctx], [int(calib[s])] + [CFG.mask_id] * 3, s, rec_b)
    qd = quantize_dflash(Sd, Wd, CFG, rec_b, {"": rec_c, "s": rec_c}, lmax=32, resid_fmt=resid,
                         feat_scale={"": qt.act["feat"], "s": qt.act["feat"]}, lm_codes=qt.weights["wlm"])
    return St, Wt, qt, Sd, Wd, qd


_M = {}


@pytest.fixture(scope="module", params=["act", "bf16"])
def mdl(request):
    """残差流两种格式:FP8,以及 16 位(双 E4M3;特征加的输入是 16 位、输出是 FP8)。"""
    if request.param not in _M:
        _M[request.param] = models(request.param)
    return _M[request.param]


def test_lm_head_shared(mdl):
    St, Wt, qt, Sd, Wd, qd = mdl
    assert qd.blk.weights["wlm"] is qt.weights["wlm"]


def _sim_eq(text, x):
    c = compile_mlir(text, cache=False)
    out, st = run(c, x)
    ref = reference_all(text, x)
    assert set(ref) <= set(out)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
    return ref


def test_target_features_bytes(mdl):
    """目标程序额外返回特征层输出(同一个残差加按特征 scale 再写一份 FP8),与模拟芯片逐字节一致,并接近 float。"""
    St, Wt, qt, *_ = mdl
    N, toks = 3, [5, 9, 40]
    x = dict(qt.weights_for(St.n_layers))
    x.update(qt.step_inputs(toks, range(N)))
    x["mask"] = np.concatenate([np.zeros((N, qt.lmax), np.int8), causal_mask(N, 0)], 1)
    for l in range(St.n_layers):
        x[f"kcL{l}"] = np.zeros((qt.lmax, St.kvd), np.int8)
        x[f"vcL{l}"] = np.zeros((qt.lmax, St.kvd), np.int8)
    text = qt.mlir(N)
    ref = _sim_eq(text, x)
    from tspc.numerics import decode
    hid = {}
    float_forward(St, Wt, toks, hid=hid)
    nk = 1 + 2 * St.n_layers
    for j, l in enumerate(CFG.layers):
        got = decode(ref[f"out{nk + j}"], "e4m3") * qt.act["feat"]
        want = hid[l + 1]
        assert np.abs(got - want).max() < 0.15 * np.abs(want).max()


def test_ctx_and_block_bytes(mdl):
    *_, Sd, Wd, qd = mdl
    rng = np.random.default_rng(3)
    n = 3
    feat = encode(rng.normal(0, 1, (n, 2 * D)) * 2, "e4m3")
    x = dict(qd.ctx_weights())
    x.update(qd.ctx_inputs(feat, [7, 8, 9]))
    ref = _sim_eq(qd.ctx_mlir(n), x)
    assert len(ref) == 2 * Sd.n_layers
    B = CFG.block
    xb = dict(qd.blk.weights_for(Sd.n_layers))
    xb.update(qd.blk.step_inputs([3] + [CFG.mask_id] * (B - 1), range(10, 10 + B)))
    xb["mask"] = np.concatenate([np.repeat((np.arange(qd.blk.lmax) < 10)[None].astype(np.int8), B, 0),
                                 np.ones((B, B), np.int8)], 1)
    for l in range(Sd.n_layers):
        xb[f"kcL{l}"] = encode(rng.normal(0, 30, (qd.blk.lmax, Sd.kvd)), "e4m3")
        xb[f"vcL{l}"] = encode(rng.normal(0, 30, (qd.blk.lmax, Sd.kvd)), "e4m3")
    _sim_eq(qd.blk.mlir(B), xb)


def test_ctx_matches_float(mdl):
    """ctx 程序(芯片数值)算出的 K / V 接近 float 实现。"""
    from tspc.numerics import decode
    *_, Sd, Wd, qd = mdl
    rng = np.random.default_rng(4)
    featf = rng.normal(0, 1, (4, 2 * D)) * 3
    a = qd.cact[""]
    x = dict(qd.ctx_weights())
    x.update(qd.ctx_inputs(encode(featf / a["feat"], "e4m3"), [1, 2, 3, 4]))
    ref = reference_all(qd.ctx_mlir(4), x)
    want = ctx_float(Sd, Wd, featf, [1, 2, 3, 4])
    for l in range(Sd.n_layers):
        k = decode(ref["out" if l == 0 else f"out{2 * l}"], "e4m3") * qd.blk.act[f"k{l}"]
        assert np.abs(k - want[l][0]).max() < 0.2 * np.abs(want[l][0]).max()


@pytest.mark.parametrize("backend", ["ref", "sim"])
def test_spec_dflash_equals_greedy(mdl, backend):
    St, Wt, qt, Sd, Wd, qd = mdl
    prompt, n_new = [1, 7, 33, 2, 90], 12 if backend == "ref" else 6
    cache = {}
    g = greedy(LM(qt, backend=backend, cache=cache), prompt, n_new)
    target = LM(qt, backend=backend, cache=cache, check=backend == "sim")
    dr = DFlashDrafter(qd, backend=backend)
    r = spec_dflash(target, dr, prompt, n_new)
    assert r.tokens == g.tokens
    assert all(1 <= a <= CFG.block for a in r.accepted) and sum(r.accepted) >= n_new - 1
    assert dr.length == len(prompt) + sum(r.accepted) and target.length == dr.length
    if backend == "sim":
        assert r.target_cycles > 0 and r.draft_cycles > 0


def test_spec_dflash_sink(mdl):
    """首 token 单独用一个变体(attention sink 的激活大得多):输出与同样处理首 token 的贪心一致。"""
    St, Wt, qt, Sd, Wd, qd = mdl
    sink = variant(qt, headroom=4.0, rec={k: v for k, v in _rec_of(qt).items()}, share=[f"{n}{l}" for l in range(4)
                                                                                          for n in "kv"] + ["feat"])
    prompt, n_new = [1, 7, 33, 2, 90], 10
    t = LM(qt, backend="ref")
    main = t.use(sink)
    _, kv = t.forward(prompt[:1], [[0]])
    t.append(kv, [0])
    t.use(main)
    lg, kv = t.forward(prompt[1:], [list(range(i + 1)) for i in range(len(prompt) - 1)])
    t.append(kv, range(len(prompt) - 1))
    want = [argmax(lg[-1])]
    while len(want) < n_new:
        lg, kv = t.forward([want[-1]], [[0]])
        t.append(kv, [0])
        want.append(argmax(lg[0]))
    r = spec_dflash(LM(qt, backend="ref"), DFlashDrafter(qd), prompt, n_new, sink=sink)
    assert r.tokens == want


def _rec_of(qm):
    return {k: v * 448.0 for k, v in qm.act.items()}


@pytest.mark.parametrize("chips,tp,feats", [(2, 2, True), (4, 2, False)])
def test_target_multichip(mdl, chips, tp, feats):
    """多芯片(张量并行 / 流水线)下的目标程序:逐 head q/k norm、16 位残差流的跨芯片投递、特征输出,逐字节对拍。"""
    import dataclasses
    St, Wt, qt, *_ = mdl
    q = dataclasses.replace(qt, hidden_out=CFG.layers if feats else ())
    N, toks = 2, [5, 9]
    x = dict(q.weights_for(St.n_layers))
    x.update(q.step_inputs(toks, [3, 4]))
    x["mask"] = np.concatenate([np.repeat((np.arange(q.lmax) < 3)[None].astype(np.int8), N, 0), causal_mask(N, 0)], 1)
    rng = np.random.default_rng(5)
    for l in range(St.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 30, (q.lmax, St.kvd)), "e4m3")
        x[f"vcL{l}"] = encode(rng.normal(0, 30, (q.lmax, St.kvd)), "e4m3")
    text = q.mlir(N)
    c = compile_mlir(text, n_chips=chips, tp=tp, cache=False)
    out, st = run(c, x)
    ref = reference_all(text, x)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan


@pytest.mark.parametrize("backend", ["ref", "sim"])
def test_spec_dflash_dynamic_buckets(mdl, backend):
    """DFlash 动态验证分桶:结合 LM(buckets=...) 与 specdec.best_bucket 按 drafter 置信度选档,
    只编译预设档位,且输出与逐 token 贪心完全一致。"""
    St, Wt, qt, Sd, Wd, qd = mdl
    prompt, n_new = [1, 7, 33, 2], 10 if backend == "ref" else 6
    cache = {}
    g = greedy(LM(qt, backend=backend, cache=cache), prompt, n_new)
    target = LM(qt, backend=backend, cache=cache, buckets=(2, 4), check=backend == "sim")
    dr = DFlashDrafter(qd, backend=backend)
    # 1. 自动/成本驱动的 best_bucket 选档
    costs = {2: 100.0, 4: 180.0} if backend == "ref" else None
    r = spec_dflash(target, dr, prompt, n_new, bucket_costs=costs)
    assert r.tokens == g.tokens
    assert r.buckets_used and set(r.buckets_used) <= {2, 4}
    assert len(r.buckets_used) == r.rounds
    assert all(1 <= a <= b for a, b in zip(r.accepted, r.buckets_used))
    assert dr.length == len(prompt) + sum(r.accepted) and target.length == dr.length
    if backend == "sim":
        assert r.target_cycles > 0 and r.draft_cycles > 0
        # 除 prefill(长度 4 恰好命中档 4)外,缓存里只有档位 2 / 4 的验证程序(加 greedy 的 1)
        target_ns = {k[2] for k in target.cache if k[0] == id(qt)}
        assert target_ns <= {1, 2, 4}
    # 2. 阈值截断(min_conf=0.99 强制截断到最小档位 2,输出仍逐 token 一致)
    r_low = spec_dflash(LM(qt, backend="ref", buckets=(2, 4)), DFlashDrafter(qd), prompt, n_new,
                        bucket_costs={2: 100.0, 4: 180.0}, min_conf=0.99)
    assert r_low.tokens == g.tokens
    assert all(b == 2 for b in r_low.buckets_used)
    # 3. 验证 examples/dflash_cycles.py 的 N=4/8/16 一步代价构造与选档接口
    import os
    import sys
    ex_dir = os.path.join(os.path.dirname(__file__), "..", "examples")
    if ex_dir not in sys.path:
        sys.path.insert(0, ex_dir)
    from dflash_cycles import bucket_step_costs
    from tspc.specdec import select_verify_bucket
    step = bucket_step_costs({"blk16": 156, "target4": 580, "target8": 760, "target16": 1053, "ctx4": 8, "ctx8": 9, "ctx16": 10})
    assert select_verify_bucket([0.1] * 15, step) == 4
    assert select_verify_bucket([0.95] * 6 + [0.05] * 9, step) == 8
    assert select_verify_bucket([0.97] * 15, step) == 16


@pytest.mark.parametrize("o_fmt", ["", "e4m3"])
def test_qwen3_head_shards_and_selective_bf16_byte_exact(o_fmt):
    """Qwen3(qk_norm + RoPE)按 head 切(QKV/q_norm/k_norm/RoPE 全本地,含跨 320 tile 边界) + 选择性 16 位残差:
    多芯片模拟与参考实现逐字节一致。"""
    rng = np.random.default_rng(23)
    d, h, kvh, hd, ff, vv = 480, 6, 2, 80, 640, 64
    St = LlamaShape(2, d, h, kvh, hd, ff, vv, 1e-6, 1e4, qk_norm=True)
    n_ = lambda o, i: rng.normal(0, 1 / math.sqrt(i), (o, i))    # noqa: E731
    Wt = {"emb": rng.normal(0, 1, (vv, d)), "lm": n_(vv, d), "nf": 1 + 0.2 * rng.normal(size=d)}
    for l in range(St.n_layers):
        Wt[l] = {"n1": 1 + 0.2 * rng.normal(size=d), "n2": 1 + 0.2 * rng.normal(size=d),
                 "q": n_(h * hd, d), "k": n_(kvh * hd, d), "v": n_(kvh * hd, d), "o": n_(d, h * hd),
                 "qn": 1 + 0.3 * rng.normal(size=hd), "kn": 1 + 0.3 * rng.normal(size=hd),
                 "g": n_(ff, d), "u": n_(ff, d), "d": n_(d, ff)}
    rec, hid = {}, {}
    float_forward(St, Wt, [1, 3, 5, 7, 9], rec, hid=hid)
    rec["feat"] = float(max(np.abs(hid[1]).max(), np.abs(hid[2]).max()))
    q = quantize(St, Wt, None, lmax=8, out_fmt="bf16", resid_fmt="act", rec=rec)
    q.head_shards = 2
    q.o_fmt = o_fmt
    q.resid_bf16_layers = (1,)                    # 第 0 层 FP8 残差,第 1 层自动升 16 位 bf16
    q.hidden_out = (0, 1)
    N = 4
    x = dict(q.step_inputs([2, 4, 6, 8], [3, 4, 5, 6]), **q.weights_for(St.n_layers))
    x["mask"] = causal_mask(N, q.lmax)
    for l in range(St.n_layers):
        x[f"kcL{l}"] = encode(rng.normal(0, 30, (q.lmax, St.kvd)), "e4m3")
        x[f"vcL{l}"] = encode(rng.normal(0, 30, (q.lmax, St.kvd)), "e4m3")
    text = q.mlir(N)
    c = compile_mlir(text, n_chips=2, tp=2, cache=False)
    out, st = run(c, x)
    ref = reference_all(text, x)
    for k in ref:
        assert np.array_equal(out[k], ref[k]), k
    assert st.cycles == c.sched.makespan
