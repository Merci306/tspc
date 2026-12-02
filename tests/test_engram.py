"""DeepSeek V4.1 的 Engram(n-gram 条件记忆)上模拟芯片:
host 哈希与 V4.1 config 的表大小逐位吻合;门控算子、膨胀卷积、整个 Engram 块(多步 decode + 多 token 验证 + 回滚)
模拟芯片与参考实现逐字节一致,且与 float 参考接近。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc import numerics as nm
from tspc.driver import random_inputs, reference_all
from tspc.frontend_engram import (EngramRunner, EngramShape, NgramHash, cost_quant, engram_float, quantize,
                                  random_weights, table_codes, table_primes)

S = EngramShape(d=320, M=2, max_n=3, heads=2, hd=64)
V = 500


def test_v41_table_sizes():
    """V4.1-Flash 的 config:engram_num_embeddings = [384006168, 384016682]。参考实现的取法(每个 n 从 16,000,000
    往上依次取素数、所有层共用已用集合)逐位重现,说明 V4.1 用的就是这套哈希。"""
    p = table_primes((1, 14), 4, 8, 16_000_000)
    assert [sum(sum(r) for r in p[l]) for l in (1, 14)] == [384006168, 384016682]


def test_hash_matches_definition():
    """向量化的哈希 == 逐位置按定义算:后缀 n-gram(不够的补 pad)各项乘乘数后异或,对各头的素数取模。"""
    rng = np.random.default_rng(1)
    lookup = rng.integers(0, 300, V)
    hz = NgramHash((3, 7), 4, 3, 50, lookup, pad_id=2)
    toks = rng.integers(0, V, 20)
    for l in (3, 7):
        got = hz.hash(toks, l)
        c = lookup[toks]
        pad = lookup[2]
        for t in range(len(toks)):
            col = 0
            for n in range(2, 5):
                gram = [c[t - j] if t - j >= 0 else pad for j in range(n)]
                mix = 0
                for j, x in enumerate(gram):
                    mix ^= int(x) * int(hz.mult[l][j])
                for p in hz.primes[l][n - 2]:
                    assert got[t, col] == hz.offsets[l][col] + mix % p
                    col += 1
        # 只给最后几个 token 的上下文也得到同样的行号(host 每步只需保留 max_n - 1 个历史 token)
        assert np.array_equal(hz.hash(toks[-7:], l, start=3), got[-4:])


def _gate_text(B, D):
    T = lambda: f"tensor<{B}x{D}xf8E4M3FN>"      # noqa: E731
    return (f"func.func @g(%k: {T()}, %h: {T()}, %v: {T()}) -> {T()} {{\n"
            f'  %u = "tsp.engram_gate"(%k, %h, %v) <{{scale = 2.5e-05 : f64, scale_out = 0.7 : f64}}> : '
            f"({T()}, {T()}, {T()}) -> {T()}\n  func.return %u : {T()}\n}}\n")


@pytest.mark.parametrize("B,D", [(1, 320), (3, 1000)])
def test_engram_gate_op(B, D):
    text = _gate_text(B, D)
    x = random_inputs(text, seed=B)
    out, _ = run(compile_mlir(text), x)
    ref = reference_all(text, x)
    assert np.array_equal(out["out"], ref["out"])
    # 参考实现与直接的 float 定义一致(门值的误差只来自乘积的 E4M3 舍入)
    k, h, v = (nm.decode(x[n], "e4m3") for n in "khv")
    s = (k * h).sum(1) * 2.5e-05
    g = 1 / (1 + np.exp(-np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))))
    want = v * g[:, None] * 0.7
    got = nm.decode(ref["out"], "e4m3")
    assert np.abs(got - want).max() <= 0.07 * np.abs(want).max()


@pytest.mark.parametrize("N,dil", [(1, 3), (4, 3), (5, 2)])
def test_conv_dilation(N, dil):
    K, C = 4, 640
    H = (K - 1) * dil
    T = lambda n, e="f8E4M3FN": f"tensor<{n}x{C}x{e}>"      # noqa: E731
    text = (f"func.func @c(%x: {T(N)}, %hist: {T(H)}, %w: {T(K, 'i8')}) -> {T(N)} {{\n"
            f'  %y = "tsp.conv1d"(%x, %hist, %w) <{{scale_x = 0.02 : f64, scale_w = 0.01 : f64, scale_out = 0.05 : f64, '
            f"silu, dilation = {dil} : i64}}> : ({T(N)}, {T(H)}, {T(K, 'i8')}) -> {T(N)}\n  func.return %y : {T(N)}\n}}\n")
    x = random_inputs(text, seed=N)
    out, _ = run(compile_mlir(text), x)
    ref = reference_all(text, x)
    assert np.array_equal(out["out"], ref["out"])
    xx = np.concatenate([nm.decode(x["hist"], "e4m3"), nm.decode(x["x"], "e4m3")]) * 0.02
    w = x["w"].astype(np.float64) * 0.01
    for n in range(N):                                     # 第 n 个新 token:抽头取 n, n+dil, ..., n+(K-1)·dil
        acc = sum(xx[n + t * dil] * w[t] for t in range(K))
        want = acc / (1 + np.exp(-acc)) / 0.05
        assert np.abs(nm.decode(ref["out"][n], "e4m3") - want).max() <= 0.07 * np.abs(want).max() + 1e-9


_M = {}


def _model(resid):
    if resid not in _M:
        rng = np.random.default_rng(0)
        hz = NgramHash((1,), S.max_n, S.heads, 101, rng.integers(0, 400, V), pad_id=2)
        W = random_weights(S, hz.rows(1))
        T = 64
        toks = rng.integers(0, V, T)
        e = W["table"][hz.hash(toks, 1)].reshape(T, S.E)
        rec = {}
        engram_float(S, W, e, rng.normal(0, 1, (S.M, T, S.d)), rec)
        q = quantize(S, W, rec, headroom=1.25, resid_fmt=resid)
        _M[resid] = (hz, W, q, table_codes(q, W))
    return _M[resid]


@pytest.mark.parametrize("resid,chips", [("act", 1), ("bf16", 1), ("act", 2)])
def test_engram_block(resid, chips):
    """逐 token decode 10 步 + 一步验证 4 个 token:每步模拟芯片与参考实现逐字节一致(EngramRunner 里断言);
    Engram 的增量(输出 − 输入的残差流)与 float 参考的余弦 > 0.99。"""
    hz, W, q, tab = _model(resid)
    rng = np.random.default_rng(5)
    n = 14
    toks = [int(x) for x in rng.integers(0, V, n)]
    h = rng.normal(0, 1, (S.M, n, S.d))
    hc = [nm.encode(h[m] / q.act[f"h{m}"], q.rfmt) for m in range(S.M)]
    R = EngramRunner(q, hz, 1, tab, backend="sim", check=True, n_chips=chips, tp=chips)
    outs = [R.step(toks[i:i + 1], [hc[m][i:i + 1] for m in range(S.M)]) for i in range(10)]
    outs.append(R.step(toks[10:], [hc[m][10:] for m in range(S.M)]))
    hd = np.stack([nm.decode(hc[m], q.rfmt) * q.act[f"h{m}"] for m in range(S.M)])
    ref = engram_float(S, W, W["table"][hz.hash(toks, 1)].reshape(n, S.E), hd)
    for m in range(S.M):
        chip = nm.decode(np.concatenate([o[m] for o in outs]), q.rfmt) * q.act[f"ho{m}"]
        dc, dr = chip - hd[m], ref[m] - hd[m]
        assert (dc * dr).sum() / np.linalg.norm(dc) / np.linalg.norm(dr) > 0.99


def test_engram_rollback():
    """投机解码:验证 4 个、只接受前 2 个(keep = 2)之后再走,与只送那 2 个 token 的结果完全相同
    (host 只把接受的 token 和卷积历史行记下)。"""
    hz, W, q, tab = _model("act")
    rng = np.random.default_rng(7)
    toks = [int(x) for x in rng.integers(0, V, 9)]
    hc = [nm.encode(rng.normal(0, 1, (9, S.d)) / q.act[f"h{m}"], q.rfmt) for m in range(S.M)]
    a = EngramRunner(q, hz, 1, tab, backend="ref")
    b = EngramRunner(q, hz, 1, tab, backend="ref")
    for i in range(3):
        a.step(toks[i:i + 1], [x[i:i + 1] for x in hc])
        b.step(toks[i:i + 1], [x[i:i + 1] for x in hc])
    a.step(toks[3:7], [x[3:7] for x in hc], keep=2)
    b.step(toks[3:5], [x[3:5] for x in hc])
    oa = a.step(toks[7:9], [x[7:9] for x in hc])
    ob = b.step(toks[7:9], [x[7:9] for x in hc])
    assert all(np.array_equal(x, y) for x, y in zip(oa, ob))


V41_TEXT = {   # DeepSeek-V4.1-Flash 的 config.json(text_config)里模型库用到的超参数
    "model_type": "deepseek_v41_text", "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
    "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
    "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "sliding_window": 128,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0], "kv_source_layer_ids": [2, 8, 14, 20],
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512, "n_routed_experts": 384, "n_shared_experts": 1,
    "num_experts_per_tok": 6, "hc_mult": 4, "engram_layer_ids": [1, 14],
    "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4, "engram_vocab_size": 16000000,
    "engram_n_heads": 8, "engram_head_dim": 256, "engram_compressed_vocab_size": 99092}


def test_zoo_engram():
    """模型库:V4.1-Flash 的 Engram 计入片上投影与核心周期;两层的预取窗口都大于默认的 host 取数时间,
    host 取数慢到超过第 1 层的窗口时才拖慢 decode,且只多出超出的那部分。"""
    from tspc.zoo import estimate, parse
    m = parse({"text_config": V41_TEXT}, "V4.1-Flash")
    eg = m.engram
    assert (eg.layers, eg.E, eg.M, eg.bytes_per_token) == ((1, 14), 6144, 4, 6144)
    assert abs(m.host_params - 196.6e9) < 0.1e9 and eg.onchip_params == 5 * 6144 * 5120
    r = estimate(m)
    e = r["engram"]
    w1, w14 = (L["window_us"] for L in e["layers"])
    assert 0 < w1 < w14 and e["stall_us"] == 0 and e["onchip_us"] > 0
    slow = estimate(m, host_us=w1 + 3.0)
    assert abs(slow["engram"]["stall_us"] - (3.0 + 6144 / 25e3)) < 1e-6
    assert abs(slow["us_per_token"] - r["us_per_token"] - slow["engram"]["stall_us"]) < 1e-6


def test_cost_program_compiles_tp():
    """周期用的程序(典型 scale)在多芯片上也能编译执行,且与参考实现逐字节一致。"""
    Sx = EngramShape(d=640, M=2, max_n=4, heads=2, hd=256)
    text = cost_quant(Sx).mlir(2)
    x = random_inputs(text)
    out, _ = run(compile_mlir(text, n_chips=4, tp=4), x)
    ref = reference_all(text, x)
    assert all(np.array_equal(out[k], ref[k]) for k in ref)
