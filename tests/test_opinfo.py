"""OpInfo 式对拍(借鉴 PyTorch 的 OpInfo):每个算子一张样例表,按 格式 × 形状 × 芯片数 展开。
每个样例要么编译成功、与参考实现逐字节一致、模拟周期 = 编译器算的周期;要么在降级时报“不支持”。
不支持的组合必须正好是 UNSUPPORTED 里列出的那些 —— 以前支持的组合坏掉、或者新支持了一个组合,都会被发现。"""
import itertools

import numpy as np
import pytest

from tspc import compile_mlir, random_inputs, run
from tspc.driver import reference_all
from tspc.lowering import LoweringError

EL = {"i8": "i8", "e4m3": "f8E4M3FN", "bf16": "bf16"}


def T(shape, f="i8"):
    return f"tensor<{'x'.join(map(str, shape))}x{EL.get(f, f)}>"


def fn(args, body, rets):
    return (f"func.func @f({', '.join(f'%{n}: {t}' for n, t in args)}) -> ({', '.join(t for _, t in rets)}) {{\n"
            + "\n".join("  " + l for l in body) + f"\n  func.return {', '.join(n for n, _ in rets)} : "
            + ", ".join(t for _, t in rets) + "\n}\n")


def matmul(B, K, N, fx, fo, relu=False, bias=False, pc=False):
    args = [("x", T((B, K), fx)), ("w", T((K, N)))]
    body = ["%c0 = arith.constant 0 : i32", f"%e = tensor.empty() : {T((B, N), 'i32')}",
            f"%z = linalg.fill ins(%c0 : i32) outs(%e : {T((B, N), 'i32')}) -> {T((B, N), 'i32')}",
            f"%a = linalg.matmul ins(%x, %w : {T((B, K), fx)}, {T((K, N))}) outs(%z : {T((B, N), 'i32')}) -> {T((B, N), 'i32')}"]
    r = ", relu" if relu else ""
    if pc:
        args.append(("s", T((N,), "f32")))
        body.append(f'%y = "tsp.requant_pc"(%a, %s) <{{{r[2:]}}}> : ({T((B, N), "i32")}, {T((N,), "f32")}) -> {T((B, N), fo)}'
                    if relu else f'%y = "tsp.requant_pc"(%a, %s) : ({T((B, N), "i32")}, {T((N,), "f32")}) -> {T((B, N), fo)}')
    elif bias:
        args.append(("b", T((N,), "i32")))
        body.append(f'%y = "tsp.requant"(%a, %b) <{{scale = 1.0e-03 : f64{r}}}> : ({T((B, N), "i32")}, {T((N,), "i32")}) -> {T((B, N), fo)}')
    else:
        body.append(f'%y = "tsp.requant"(%a) <{{scale = 1.0e-03 : f64{r}}}> : ({T((B, N), "i32")}) -> {T((B, N), fo)}')
    return fn(args, body, [("%y", T((B, N), fo))])


def binary(op, B, D, fa, fb, fo):
    attrs = "scale_a = 0.5 : f64, scale_b = 0.5 : f64" if op == "add" else "scale = 1.0e-02 : f64"
    return fn([("a", T((B, D), fa)), ("b", T((B, D), fb))],
              [f'%y = "tsp.{op}"(%a, %b) <{{{attrs}}}> : ({T((B, D), fa)}, {T((B, D), fb)}) -> {T((B, D), fo)}'],
              [("%y", T((B, D), fo))])


def lut(B, D, f):
    tbl = ", ".join(str(int(v)) for v in np.random.default_rng(1).integers(-100, 100, 256))
    return fn([("x", T((B, D), f))], [f'%y = "tsp.lut"(%x) <{{table = array<i8: {tbl}>}}> : ({T((B, D), f)}) -> {T((B, D), f)}'],
              [("%y", T((B, D), f))])


def norm(kind, B, D, fi, fo):
    if kind == "rmsnorm":
        return fn([("x", T((B, D), fi)), ("w", T((D,)))],
                  [f'%y = "tsp.rmsnorm"(%x, %w) <{{scale_in = 5.0e-02 : f64, scale_out = 2.0e-02 : f64, eps = 1.0e-05 : f64}}> '
                   f": ({T((B, D), fi)}, {T((D,))}) -> {T((B, D), fo)}"], [("%y", T((B, D), fo))])
    return fn([("x", T((B, D), fi)), ("w", T((D,))), ("b", T((D,)))],
              [f'%y = "tsp.layernorm"(%x, %w, %b) <{{scale_in = 5.0e-02 : f64, scale_out = 2.0e-02 : f64, scale_b = 0.1 : f64, '
               f"eps = 1.0e-05 : f64}}> : ({T((B, D), fi)}, {T((D,))}, {T((D,))}) -> {T((B, D), fo)}"], [("%y", T((B, D), fo))])


def attention(B, H, KVH, hd, Lc, f, shards=1):
    D, kvd = H * hd, KVH * hd
    sp = f", seq_shards = {shards} : i64" if shards > 1 else ""
    sq = 5e-5 if f == "i8" else 2e-4
    return fn([("q", T((B, D), f)), ("kc", T((Lc, kvd), f)), ("vc", T((Lc, kvd), f)), ("kn", T((B, kvd), f)),
               ("vn", T((B, kvd), f)), ("mask", T((B, Lc + B)))],
              [f'%y = "tsp.attention"(%q, %kc, %vc, %kn, %vn, %mask) <{{heads = {H} : i64, kv_heads = {KVH} : i64, '
               f"head_dim = {hd} : i64, scale_qk = {sq:.3e} : f64, scale_out = 7.874e-03 : f64{sp}}}> : "
               f"({T((B, D), f)}, {T((Lc, kvd), f)}, {T((Lc, kvd), f)}, {T((B, kvd), f)}, {T((B, kvd), f)}, "
               f"{T((B, Lc + B))}) -> {T((B, D), f)}"], [("%y", T((B, D), f))])


def cases():
    out = []
    for (fx, fo), (K, N), chips in itertools.product([("i8", "i8"), ("e4m3", "e4m3"), ("e4m3", "bf16"), ("bf16", "e4m3")],
                                                     [(320, 320), (500, 700)], [1, 2]):
        out.append((f"matmul/{fx}->{fo}/{K}x{N}/{chips}片", matmul(2, K, N, fx, fo), chips))
    for v in ("relu", "bias", "pc", "pc_relu"):
        out.append((f"matmul/e4m3/{v}", matmul(1, 640, 640, "e4m3", "e4m3", relu="relu" in v, bias=v == "bias",
                                               pc=v.startswith("pc")), 2))
    for op, (fa, fb, fo), D in itertools.product(["add", "mul"], [("i8", "i8", "i8"), ("e4m3", "e4m3", "e4m3"),
                                                                 ("bf16", "e4m3", "bf16"), ("e4m3", "bf16", "e4m3")],
                                                 [320, 500]):
        out.append((f"{op}/{fa}+{fb}->{fo}/{D}", binary(op, 2, D, fa, fb, fo), 1))
    for f in ("i8", "e4m3", "bf16"):
        out.append((f"lut/{f}", lut(2, 500, f), 1))
    for kind, (fi, fo), D in itertools.product(["rmsnorm", "layernorm"],
                                               [("i8", "i8"), ("e4m3", "e4m3"), ("bf16", "e4m3"), ("e4m3", "bf16")],
                                               [320, 700]):
        out.append((f"{kind}/{fi}->{fo}/{D}", norm(kind, 2, D, fi, fo), 1))
    for f, (B, H, KVH, hd, Lc), shards in itertools.product(["i8", "e4m3"], [(1, 4, 2, 80, 40), (3, 8, 2, 64, 300)],
                                                           [1, 2]):
        out.append((f"attention/{f}/B{B}H{H}/{Lc}/sp{shards}", attention(B, H, KVH, hd, Lc, f, shards), shards))
    return out


# 降级时明确报“不支持”的组合(改动支持范围时同步更新这张表)
UNSUPPORTED = {
    "matmul/bf16->e4m3/320x320/1片", "matmul/bf16->e4m3/320x320/2片", "matmul/bf16->e4m3/500x700/1片",
    "matmul/bf16->e4m3/500x700/2片", "lut/bf16", "layernorm/bf16->e4m3/320", "layernorm/bf16->e4m3/700",
    "mul/bf16+e4m3->bf16/320", "mul/bf16+e4m3->bf16/500", "mul/e4m3+bf16->e4m3/320", "mul/e4m3+bf16->e4m3/500",
}

CASES = cases()


@pytest.mark.parametrize("name,text,chips", CASES, ids=[c[0] for c in CASES])
def test_opinfo(name, text, chips):
    try:
        c = compile_mlir(text, n_chips=chips, tp=chips, cache=False)
    except LoweringError as e:
        assert name in UNSUPPORTED, f"{name} 降级失败:{e}"
        return
    assert name not in UNSUPPORTED, f"{name} 现在支持了,请从 UNSUPPORTED 里删掉"
    x = random_inputs(text, seed=hash(name) % 1000)
    if "mask" in x:
        x["mask"] = (np.random.default_rng(0).random(x["mask"].shape) < 0.8).astype(np.int8)
        x["mask"][:, -x["mask"].shape[0]:] = np.tril(np.ones((x["mask"].shape[0],) * 2, np.int8))
    out, st = run(c, x)
    ref = reference_all(text, x)
    assert np.array_equal(out["out"], ref["out"]), name
    assert st.cycles == c.sched.makespan
