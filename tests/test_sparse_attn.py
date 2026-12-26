"""稀疏注意力(DeepSeek V3.2 DSA / V4 CSA):indexer 选 top-k 个压缩 KV 行 -> 索引寄存器 -> 间接取行做注意力。"""
import numpy as np
import pytest

from tspc import compile_mlir, run
from tspc.driver import reference_all
from tspc.numerics import decode, encode

E = "f8E4M3FN"


def dsa_text(H, hd, nh, di, S, k, Lc, hw, scale_i=1e-4, B=1):
    T = lambda *s, e=E: f"tensor<{'x'.join(map(str, s))}x{e}>"     # noqa: E731
    NL = k + Lc + B
    return f"""
func.func @dsa(%q: {T(B, H * hd)}, %qi: {T(B, nh * di)}, %kit: {T(di, S)}, %valid: {T(1, S, e='i8')}, %ck: {T(S, hd)}, %kc: {T(Lc, hd)}, %kn: {T(B, hd)}, %mask: {T(B, NL, e='i8')}) -> {T(B, H * hd)} {{
  %sel = "tsp.topk_index"(%qi, %kit, %valid) <{{heads = {nh} : i64, dim = {di} : i64, k = {k} : i64, scale = {scale_i:.6e} : f64, head_w = array<f64: {", ".join(f"{w:.6f}" for w in hw)}>}}> : ({T(B, nh * di)}, {T(di, S)}, {T(1, S, e='i8')}) -> {T(B, k, e='i32')}
  %o = "tsp.sparse_attention"(%q, %kc, %kn, %mask, %ck, %sel) <{{heads = {H} : i64, head_dim = {hd} : i64, scale_qk = 2.0e-5 : f64, scale_out = 2.0e-3 : f64}}> : ({T(B, H * hd)}, {T(Lc, hd)}, {T(B, hd)}, {T(B, NL, e='i8')}, {T(S, hd)}, {T(B, k, e='i32')}) -> {T(B, H * hd)}
  func.return %o : {T(B, H * hd)}
}}
"""


def dsa_inputs(H, hd, nh, di, S, k, Lc, n_valid, seed, B=1):
    rng = np.random.default_rng(seed)
    f8 = lambda *s: encode(rng.normal(0, 100, s), "e4m3")         # noqa: E731
    valid = np.zeros((1, S), np.int8)
    valid[0, :n_valid] = 1
    mask = np.ones((B, k + Lc + B), np.int8)
    mask[:, k + Lc - 3:k + Lc] = 0                                  # 窗口里最后几行无效
    mask[:, k + Lc:] = np.tril(np.ones((B, B), np.int8))           # 新 token 之间因果
    return {"q": f8(B, H * hd), "qi": f8(B, nh * di), "kit": f8(di, S), "valid": valid, "ck": f8(S, hd),
            "kc": f8(Lc, hd), "kn": f8(B, hd), "mask": mask}


CFG = dict(H=8, hd=128, nh=4, di=64, S=40, k=8, Lc=16)
HW = [0.7, 0.3, 0.5, 0.9]


def float_topk(x, nh, di, k, n_valid, scale_i=1e-4, b=0):
    q, kt = decode(x["qi"][b], "e4m3"), decode(x["kit"], "e4m3")
    sc = sum(w * np.maximum(scale_i * (q[h * di:(h + 1) * di] @ kt), 0) for h, w in enumerate(HW))
    sc[n_valid:] = -np.inf
    return np.argsort(-sc, kind="stable")[:k]


def test_sparse_attention_byte_exact():
    text = dsa_text(hw=HW, **CFG)
    c = compile_mlir(text)
    seen, cycles = set(), set()
    for seed in range(3):
        x = dsa_inputs(**CFG, n_valid=33, seed=seed)
        out, st = run(c, x)
        env = {}
        ref = reference_all(text, x, env)
        assert np.array_equal(out["out"], ref["out"])
        assert st.cycles == c.sched.makespan
        sel = env["sel"][0]
        assert sorted(sel) == sorted(float_topk(x, CFG["nh"], CFG["di"], CFG["k"], 33))     # 与 float 的 top-k 一致
        assert sel.max() < 33                                         # 无效位置不会被选中
        seen.add(tuple(sorted(sel)))
        cycles.add(st.cycles)
    assert len(seen) == 3 and len(cycles) == 1                        # 选中的行不同,周期数完全相同(静态时序)


def test_v4_csa_block():
    """DeepSeek V4 式 CSA 注意力块整段在芯片上跑:
    新 token 的 kv 行 -> 压缩器(最近 r 行按通道加权汇成一个压缩条目;[近似] 用 K=r 的深度卷积表示可学习的池化)
    indexer 在已有压缩条目里选 top-k -> 稀疏注意力 [选中的压缩行 | 滑动窗口 | 新 token] -> 输出投影。"""
    d, H, hd, nh, di, S, k, W, r = 320, 8, 128, 4, 64, 40, 8, 16, 4
    B = 1
    T = lambda *s, e=E: f"tensor<{'x'.join(map(str, s))}x{e}>"     # noqa: E731

    def lin(x, K, w, N, s):
        return [f"  %e{w} = tensor.empty() : {T(1, N, e='i32')}",
                f"  %z{w} = linalg.fill ins(%c0 : i32) outs(%e{w} : {T(1, N, e='i32')}) -> {T(1, N, e='i32')}",
                f"  %a{w} = linalg.matmul ins({x}, %{w} : {T(1, K)}, {T(K, N, e='i8')}) outs(%z{w} : {T(1, N, e='i32')}) -> {T(1, N, e='i32')}",
                f'  %y{w} = "tsp.requant"(%a{w}) <{{scale = {s:.6e} : f64}}> : ({T(1, N, e="i32")}) -> {T(1, N)}']
    NL = k + W + 1
    body = ["  %c0 = arith.constant 0 : i32"]
    body += lin("%x", d, "wkv", hd, 1e-2) + lin("%x", d, "wqi", nh * di, 1e-2) + lin("%x", d, "wq", H * hd, 1e-2)
    body += [f'  %cmp = "tsp.conv1d"(%ywkv, %tail, %cw) <{{scale_x = 0.01 : f64, scale_w = 0.004 : f64, scale_out = 0.01 : f64}}> : ({T(1, hd)}, {T(r - 1, hd)}, {T(r, hd, e="i8")}) -> {T(1, hd)}',
             f'  %sel = "tsp.topk_index"(%ywqi, %kit, %valid) <{{heads = {nh} : i64, dim = {di} : i64, k = {k} : i64, scale = 1.0e-4 : f64, head_w = array<f64: {", ".join(map(str, HW))}>}}> : ({T(B, nh * di)}, {T(di, S)}, {T(1, S, e="i8")}) -> {T(1, k, e="i32")}',
             f'  %att = "tsp.sparse_attention"(%ywq, %win, %ywkv, %mask, %ck, %sel) <{{heads = {H} : i64, head_dim = {hd} : i64, scale_qk = 2.0e-5 : f64, scale_out = 2.0e-3 : f64}}> : ({T(B, H * hd)}, {T(W, hd)}, {T(1, hd)}, {T(1, NL, e="i8")}, {T(S, hd)}, {T(1, k, e="i32")}) -> {T(B, H * hd)}']
    body += lin("%att", H * hd, "wo", d, 1e-2)
    body += [f"  func.return %ywo, %ywkv, %cmp : {T(1, d)}, {T(1, hd)}, {T(1, hd)}"]
    args = [f"%x: {T(1, d)}", f"%wkv: {T(d, hd, e='i8')}", f"%wqi: {T(d, nh * di, e='i8')}", f"%wq: {T(d, H * hd, e='i8')}",
            f"%wo: {T(H * hd, d, e='i8')}", f"%tail: {T(r - 1, hd)}", f"%cw: {T(r, hd, e='i8')}", f"%kit: {T(di, S)}",
            f"%valid: {T(1, S, e='i8')}", f"%win: {T(W, hd)}", f"%mask: {T(B, NL, e='i8')}", f"%ck: {T(S, hd)}"]
    text = (f"func.func @csa({', '.join(args)}) -> ({T(1, d)}, {T(1, hd)}, {T(1, hd)}) {{\n" + "\n".join(body) + "\n}\n")
    rng = np.random.default_rng(7)
    f8 = lambda *s: encode(rng.normal(0, 100, s), "e4m3")         # noqa: E731
    w8 = lambda *s: rng.integers(-127, 128, s, dtype=np.int8)      # noqa: E731
    valid = np.zeros((1, S), np.int8)
    valid[0, :30] = 1
    x = {"x": f8(1, d), "wkv": w8(d, hd), "wqi": w8(d, nh * di), "wq": w8(d, H * hd), "wo": w8(H * hd, d),
         "tail": f8(r - 1, hd), "cw": w8(r, hd), "kit": f8(di, S), "valid": valid, "win": f8(W, hd),
         "mask": np.ones((1, NL), np.int8), "ck": f8(S, hd)}
    c = compile_mlir(text)
    out, st = run(c, x)
    ref = reference_all(text, x)
    for key in ref:
        assert np.array_equal(out[key], ref[key]), key
    assert st.cycles == c.sched.makespan


def test_sparse_attention_multi_token():
    """B > 1(投机解码验证多个 token):每个 token 用自己的 indexer 选出自己的 top-k 压缩行。"""
    B = 3
    text = dsa_text(hw=HW, B=B, **CFG)
    c = compile_mlir(text)
    x = dsa_inputs(**CFG, n_valid=30, seed=11, B=B)
    out, st = run(c, x)
    env = {}
    ref = reference_all(text, x, env)
    assert np.array_equal(out["out"], ref["out"])
    assert st.cycles == c.sched.makespan
    sels = env["sel"]
    for b in range(B):
        assert sorted(sels[b]) == sorted(float_topk(x, CFG["nh"], CFG["di"], CFG["k"], 30, b=b))
    assert len({tuple(sorted(s)) for s in sels}) > 1                   # 各 token 选的行不同


def test_indexer_tiled_positions():
    """位置数超过一个向量(S=700,3 个位置 tile,最后一个不满):route 逐 tile 流式合并 top-k,
    与一次对全部位置取 top-k 逐位一致;选中的位置跨多个 tile;周期数与数据无关。"""
    cfg = dict(CFG, S=700)
    B, n_valid = 2, 690
    text = dsa_text(hw=HW, B=B, **cfg)
    c = compile_mlir(text)
    cycles, spans = set(), set()
    for seed in range(2):
        x = dsa_inputs(**cfg, n_valid=n_valid, seed=seed, B=B)
        out, st = run(c, x)
        env = {}
        ref = reference_all(text, x, env)
        assert np.array_equal(out["out"], ref["out"])
        for b in range(B):
            sel = env["sel"][b]
            assert sorted(sel) == sorted(float_topk(x, cfg["nh"], cfg["di"], cfg["k"], n_valid, b=b))
            assert sel.max() < n_valid
            spans.update(int(s) // 320 for s in sel)
        cycles.add(st.cycles)
    assert len(spans) >= 2 and len(cycles) == 1                      # 选中的位置来自不同 tile


def test_sparse_attention_head_shards_byte_exact():
    """稀疏注意力(MQA)按 head 切到多颗芯片 + o_proj 按 head 组行切分(k_block):与参考逐字节一致。"""
    d, H, hd, nh, di, S, k, W, G = 320, 8, 80, 4, 64, 40, 8, 16, 2
    B, NL = 2, k + W + 2
    T = lambda *s, e=E: f"tensor<{'x'.join(map(str, s))}x{e}>"     # noqa: E731
    kb = (H // G) * hd
    body = [
        "  %c0 = arith.constant 0 : i32",
        f"  %eq = tensor.empty() : {T(B, H * hd, e='i32')}",
        f"  %zq = linalg.fill ins(%c0 : i32) outs(%eq : {T(B, H * hd, e='i32')}) -> {T(B, H * hd, e='i32')}",
        f"  %aq = linalg.matmul ins(%x, %wq : {T(B, d)}, {T(d, H * hd, e='i8')}) outs(%zq : {T(B, H * hd, e='i32')}) -> {T(B, H * hd, e='i32')}",
        f'  %q = "tsp.requant"(%aq) <{{scale = 1.0e-2 : f64}}> : ({T(B, H * hd, e="i32")}) -> {T(B, H * hd)}',
        f'  %sel = "tsp.topk_index"(%qi, %kit, %valid) <{{heads = {nh} : i64, dim = {di} : i64, k = {k} : i64, scale = 1.0e-4 : f64, head_w = array<f64: {", ".join(map(str, HW))}>}}> : ({T(B, nh * di)}, {T(di, S)}, {T(1, S, e="i8")}) -> {T(B, k, e="i32")}',
        f'  %att = "tsp.sparse_attention"(%q, %win, %kn, %mask, %ck, %sel) <{{heads = {H} : i64, head_dim = {hd} : i64, scale_qk = 2.0e-5 : f64, scale_out = 2.0e-3 : f64, head_shards = {G} : i64}}> : ({T(B, H * hd)}, {T(W, hd)}, {T(B, hd)}, {T(B, NL, e="i8")}, {T(S, hd)}, {T(B, k, e="i32")}) -> {T(B, H * hd)}',
        f"  %eo = tensor.empty() : {T(B, d, e='i32')}",
        f"  %zo = linalg.fill ins(%c0 : i32) outs(%eo : {T(B, d, e='i32')}) -> {T(B, d, e='i32')}",
        f"  %ao = linalg.matmul ins(%att, %wo : {T(B, H * hd)}, {T(H * hd, d, e='i8')}) outs(%zo : {T(B, d, e='i32')}) -> {T(B, d, e='i32')}",
        f'  %o = "tsp.requant"(%ao) <{{scale = 1.0e-2 : f64, k_shards = {G} : i64, k_block = {kb} : i64}}> : ({T(B, d, e="i32")}) -> {T(B, d)}',
        f"  func.return %o : {T(B, d)}",
    ]
    args = [f"%x: {T(B, d)}", f"%wq: {T(d, H * hd, e='i8')}", f"%wo: {T(H * hd, d, e='i8')}",
            f"%qi: {T(B, nh * di)}", f"%kit: {T(di, S)}", f"%valid: {T(1, S, e='i8')}",
            f"%win: {T(W, hd)}", f"%kn: {T(B, hd)}", f"%mask: {T(B, NL, e='i8')}", f"%ck: {T(S, hd)}"]
    text = f"func.func @sattn_hs({', '.join(args)}) -> {T(B, d)} {{\n" + "\n".join(body) + "\n}\n"
    rng = np.random.default_rng(13)
    f8 = lambda *s: encode(rng.normal(0, 80, s), "e4m3")         # noqa: E731
    w8 = lambda *s: rng.integers(-127, 128, s, dtype=np.int8)    # noqa: E731
    valid = np.zeros((1, S), np.int8)
    valid[0, :30] = 1
    x = {"x": f8(B, d), "wq": w8(d, H * hd), "wo": w8(H * hd, d), "qi": f8(B, nh * di), "kit": f8(di, S),
         "valid": valid, "win": f8(W, hd), "kn": f8(B, hd), "mask": np.ones((B, NL), np.int8), "ck": f8(S, hd)}
    c = compile_mlir(text, n_chips=G, tp=G, cache=False)
    out, st = run(c, x)
    assert np.array_equal(out["out"], reference_all(text, x)["out"])
    assert st.cycles == c.sched.makespan
