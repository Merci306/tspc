"""常用模型结构的 MLIR 生成器(测试和示例共用)。"""
from dataclasses import dataclass

import numpy as np

from .numerics import make_lut


def attn_text(B, H, KVH, hd, Lc, scale_qk=5e-5, scale_out=1 / 127, shards=1):
    """单独一个注意力算子:q / 新 token 的 k、v / KV cache / mask 都是函数参数。shards > 1:序列并行。"""
    sp = f", seq_shards = {shards} : i64" if shards > 1 else ""
    D, kvd, NL = H * hd, KVH * hd, Lc + B
    return f"""
func.func @attn(%q: tensor<{B}x{D}xi8>, %kc: tensor<{Lc}x{kvd}xi8>, %vc: tensor<{Lc}x{kvd}xi8>,
                %kn: tensor<{B}x{kvd}xi8>, %vn: tensor<{B}x{kvd}xi8>, %mask: tensor<{B}x{NL}xi8>) -> tensor<{B}x{D}xi8> {{
  %o = "tsp.attention"(%q, %kc, %vc, %kn, %vn, %mask) <{{heads = {H} : i64, kv_heads = {KVH} : i64, head_dim = {hd} : i64,
        scale_qk = {scale_qk:.10e} : f64, scale_out = {scale_out:.10e} : f64{sp}}}>
        : (tensor<{B}x{D}xi8>, tensor<{Lc}x{kvd}xi8>, tensor<{Lc}x{kvd}xi8>, tensor<{B}x{kvd}xi8>, tensor<{B}x{kvd}xi8>, tensor<{B}x{NL}xi8>) -> tensor<{B}x{D}xi8>
  func.return %o : tensor<{B}x{D}xi8>
}}
"""


def causal_mask(B, Lc):
    m = np.zeros((B, Lc + B), np.int8)
    m[:, :Lc] = 1
    for b in range(B):
        m[b, Lc:Lc + b + 1] = 1
    return m


def tree_mask(parents, Lc):
    """parents[b] = 新 token b 在草稿树里的父节点(-1 = 挂在已接受前缀之后)。每个 token 只看前缀 + 自己的祖先链。"""
    B = len(parents)
    m = np.zeros((B, Lc + B), np.int8)
    m[:, :Lc] = 1
    for b in range(B):
        a = b
        while a >= 0:
            m[b, Lc + a] = 1
            a = parents[a]
    return m


def rmsnorm_text(B, D, scale_in=0.05, scale_out=0.02, eps=1e-5):
    T = f"tensor<{B}x{D}xi8>"
    return f"""
func.func @norm(%x: {T}, %w: tensor<{D}xi8>) -> {T} {{
  %y = "tsp.rmsnorm"(%x, %w) <{{scale_in = {scale_in:.6e} : f64, scale_out = {scale_out:.6e} : f64, eps = {eps:.6e} : f64}}> : ({T}, tensor<{D}xi8>) -> {T}
  func.return %y : {T}
}}
"""


@dataclass
class LMConfig:
    """一个小型 decoder-only 语言模型(无位置编码;仅用于在模拟芯片上演示完整的推理流程)。"""
    n_layers: int = 3
    d: int = 320
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 80
    ffn: int = 640
    vocab: int = 640
    lmax: int = 48               # KV cache 的静态容量(多余的行用 mask 屏蔽)
    res_scale: tuple = (1.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25)   # 各层残差分支的权重(层数更多时循环使用)
    attn_shards: int = 1         # 注意力的序列并行段数(> 1 时位置切到 stage 内多颗芯片)
    row_shards: int = 0          # > 0:o_proj 与 down 按行切分(Megatron 式,k_shards),部分和一跳 all-reduce
    row_o: bool = True           # 行切分时 o_proj 也切(False:只切 FFN 的 down)
    row_fmt: str = ""            # 行切分部分和的传输格式:"" = float32;"e4m3x2" / "e4m3"
    head_shards: int = 1         # > 1:注意力按 head 切到 stage 的各芯片(QKV 谁要谁算,o_proj 按 head 组行切分)
    fold_norm: bool = False      # RMSNorm 融进后面的矩阵乘:权重折进 W(W' = diag(w)·W),r = 1/rms 在输出重量化时乘上

    @property
    def kvd(self):
        return self.kv_heads * self.head_dim


def lm_text(cfg: LMConfig, N: int, n_layers: int | None = None) -> str:
    """N 个新 token 的一次前向。参数:x [N,d](embedding 由 host 查表)、各层权重与 KV cache、mask、末层 norm、lm_head。
    返回:logits [N, vocab],以及每层新 token 的 k、v(host 用来更新 KV cache)。
    n_layers 小于 cfg.n_layers 时只用前几层(早退式 drafter:与目标模型共享前几层、末层 norm 和 lm_head)。"""
    L = cfg.n_layers if n_layers is None else n_layers
    d, H, KVH, hd, ffn, V, kvd, Lm = cfg.d, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ffn, cfg.vocab, cfg.kvd, cfg.lmax
    silu = ", ".join(map(str, make_lut(lambda v: v / (1 + np.exp(-v)), 0.05, 0.05)))
    T = lambda n, e="i8": f"tensor<{N}x{n}x{e}>"          # noqa: E731
    body, cnt = ["  %c0 = arith.constant 0 : i32"], [0]
    args = [f"%x: {T(d)}", f"%mask: tensor<{N}x{Lm + N}xi8>"]

    def fresh(p):
        cnt[0] += 1
        return f"%{p}{cnt[0]}"

    def mm(x, K, w, Nn, scale=6e-4, ks=0, kb=0):
        e, z, a, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
        body.extend([
            f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
            f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
            f"  {a} = linalg.matmul ins({x}, {w} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
            f'  {y} = "tsp.requant"({a}) <{{scale = {scale:.6e} : f64{f", k_shards = {ks} : i64" if ks else ""}{f", k_block = {kb} : i64" if kb else ""}{f", k_fmt = \"{cfg.row_fmt}\"" if ks and cfg.row_fmt else ""}}}> : ({T(Nn, "i32")}) -> {T(Nn)}'])
        return y

    def mm_r(x, K, w, Nn, r, scale=8e-4):
        e, z, a, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
        body.extend([
            f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
            f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
            f"  {a} = linalg.matmul ins({x}, {w} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
            f'  {y} = "tsp.requant_r"({a}, {r}) <{{scale = {scale:.6e} : f64}}> : ({T(Nn, "i32")}, tensor<{N}xf32>) -> {T(Nn)}'])
        return y

    def rms_r(x):
        r = fresh("rr")
        body.append(f'  {r} = "tsp.rms_r"({x}) <{{scale_in = 5.0e-02 : f64, eps = 1.0e-05 : f64}}> : ({T(d)}) -> tensor<{N}xf32>')
        return r

    def norm(x, w):
        y = fresh("n")
        body.append(f'  {y} = "tsp.rmsnorm"({x}, {w}) <{{scale_in = 5.0e-02 : f64, scale_out = 2.0e-02 : f64, '
                    f'eps = 1.0e-05 : f64}}> : ({T(d)}, tensor<{d}xi8>) -> {T(d)}')
        return y

    def add(a, b, sb):
        y = fresh("r")
        body.append(f'  {y} = "tsp.add"({a}, {b}) <{{scale_a = 1.0 : f64, scale_b = {sb:.4e} : f64}}> : ({T(d)}, {T(d)}) -> {T(d)}')
        return y

    h, kv_out = "%x", []
    for l in range(L):
        P = f"L{l}"
        args += [f"%n1{P}: tensor<{d}xi8>", f"%wq{P}: tensor<{d}x{H * hd}xi8>", f"%wk{P}: tensor<{d}x{kvd}xi8>",
                 f"%wv{P}: tensor<{d}x{kvd}xi8>", f"%kc{P}: tensor<{Lm}x{kvd}xi8>", f"%vc{P}: tensor<{Lm}x{kvd}xi8>",
                 f"%wo{P}: tensor<{H * hd}x{d}xi8>", f"%n2{P}: tensor<{d}xi8>", f"%wg{P}: tensor<{d}x{ffn}xi8>",
                 f"%wu{P}: tensor<{d}x{ffn}xi8>", f"%wd{P}: tensor<{ffn}x{d}xi8>"]
        if cfg.fold_norm:                             # norm 的权重已折进 QKV / gate、up 的权重
            args = [a_ for a_ in args if not a_.startswith((f"%n1{P}:", f"%n2{P}:"))]
        if cfg.fold_norm:                             # norm 融进矩阵乘:QKV 直接吃残差流 h,输出时乘 r
            r1 = rms_r(h)
            q, k, v = mm_r(h, d, f"%wq{P}", H * hd, r1), mm_r(h, d, f"%wk{P}", kvd, r1), mm_r(h, d, f"%wv{P}", kvd, r1)
        else:
            a = norm(h, f"%n1{P}")
            q, k, v = mm(a, d, f"%wq{P}", H * hd), mm(a, d, f"%wk{P}", kvd), mm(a, d, f"%wv{P}", kvd)
        att = fresh("att")
        body.append(f'  {att} = "tsp.attention"({q}, %kc{P}, %vc{P}, {k}, {v}, %mask) <{{heads = {H} : i64, '
                    f'kv_heads = {KVH} : i64, head_dim = {hd} : i64, scale_qk = 5.0e-05 : f64, scale_out = 7.874e-03 : f64'
                    f'{f", seq_shards = {cfg.attn_shards} : i64" if cfg.attn_shards > 1 else ""}'
                    f'{f", head_shards = {cfg.head_shards} : i64" if cfg.head_shards > 1 else ""}}}> : '
                    f'({T(H * hd)}, tensor<{Lm}x{kvd}xi8>, tensor<{Lm}x{kvd}xi8>, {T(kvd)}, {T(kvd)}, tensor<{N}x{Lm + N}xi8>) -> {T(H * hd)}')
        if cfg.head_shards > 1:                       # 按 head 切:o_proj 按 head 组行切分(每段正好是本组的列;再按位置切时是 1/S)
            sp_ = max(1, cfg.attn_shards)
            o = mm(att, H * hd, f"%wo{P}", d, ks=cfg.head_shards * sp_, kb=H // cfg.head_shards * hd // sp_)
        else:
            o = mm(att, H * hd, f"%wo{P}", d, ks=cfg.row_shards if cfg.row_o else 0)
        h = add(h, o, cfg.res_scale[l % len(cfg.res_scale)])
        if cfg.fold_norm:
            r2 = rms_r(h)
            g, u = mm_r(h, d, f"%wg{P}", ffn, r2), mm_r(h, d, f"%wu{P}", ffn, r2)
        else:
            f2 = norm(h, f"%n2{P}")
            g, u = mm(f2, d, f"%wg{P}", ffn), mm(f2, d, f"%wu{P}", ffn)
        sg, gu = fresh("sg"), fresh("gu")
        body.append(f'  {sg} = "tsp.lut"({g}) <{{table = array<i8: {silu}>}}> : ({T(ffn)}) -> {T(ffn)}')
        body.append(f'  {gu} = "tsp.mul"({sg}, {u}) <{{scale = 1.0e-02 : f64}}> : ({T(ffn)}, {T(ffn)}) -> {T(ffn)}')
        h = add(h, mm(gu, ffn, f"%wd{P}", d, ks=cfg.row_shards), cfg.res_scale[l % len(cfg.res_scale)])
        kv_out += [(k, kvd), (v, kvd)]
    args += [f"%nf: tensor<{d}xi8>", f"%wl: tensor<{d}x{V}xi8>"]
    logits = mm(norm(h, "%nf"), d, "%wl", V, 3e-4)
    rets = [(logits, V)] + kv_out
    body.append(f"  func.return {', '.join(r for r, _ in rets)} : {', '.join(T(n) for _, n in rets)}")
    return (f"func.func @lm({', '.join(args)}) -> ({', '.join(T(n) for _, n in rets)}) {{\n"
            + "\n".join(body) + "\n}\n")


def lm_weights(cfg: LMConfig, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    r8 = lambda *s: rng.integers(-128, 128, size=s, dtype=np.int8)       # noqa: E731
    w = {"emb": r8(cfg.vocab, cfg.d), "nf": rng.integers(32, 96, size=cfg.d, dtype=np.int8), "wl": r8(cfg.d, cfg.vocab)}
    for l in range(cfg.n_layers):
        P = f"L{l}"
        w.update({f"n1{P}": rng.integers(32, 96, size=cfg.d, dtype=np.int8), f"wq{P}": r8(cfg.d, cfg.heads * cfg.head_dim),
                  f"wk{P}": r8(cfg.d, cfg.kvd), f"wv{P}": r8(cfg.d, cfg.kvd), f"wo{P}": r8(cfg.heads * cfg.head_dim, cfg.d),
                  f"n2{P}": rng.integers(32, 96, size=cfg.d, dtype=np.int8), f"wg{P}": r8(cfg.d, cfg.ffn),
                  f"wu{P}": r8(cfg.d, cfg.ffn), f"wd{P}": r8(cfg.ffn, cfg.d)})
    return w


def block_text(B, d, H, KVH, hd, ffn, Lc):
    """一个 decoder 块(B 个新 token):QKV 投影 -> 注意力(GQA)-> O 投影 -> 残差 -> SwiGLU FFN -> 残差。
    (norm 尚未支持,这里省略;激活 scale 为固定值。)"""
    kvd, NL = KVH * hd, Lc + B
    silu = ", ".join(map(str, make_lut(lambda v: v / (1 + np.exp(-v)), 0.05, 0.05)))
    T = lambda n, e="i8": f"tensor<{B}x{n}x{e}>"          # noqa: E731
    lines, cnt = ["  %c0 = arith.constant 0 : i32"], [0]

    def mm(x, K, w, N, scale, relu=False):
        cnt[0] += 1
        i = cnt[0]
        lines.extend([
            f"  %e{i} = tensor.empty() : {T(N, 'i32')}",
            f"  %z{i} = linalg.fill ins(%c0 : i32) outs(%e{i} : {T(N, 'i32')}) -> {T(N, 'i32')}",
            f"  %a{i} = linalg.matmul ins({x}, {w} : {T(K)}, tensor<{K}x{N}xi8>) outs(%z{i} : {T(N, 'i32')}) -> {T(N, 'i32')}",
            f'  %y{i} = "tsp.requant"(%a{i}) <{{scale = {scale:.6e} : f64{", relu" if relu else ""}}}> : ({T(N, "i32")}) -> {T(N)}'])
        return f"%y{i}"

    q = mm("%x", d, "%wq", H * hd, 6e-4)
    k = mm("%x", d, "%wk", kvd, 6e-4)
    v = mm("%x", d, "%wv", kvd, 6e-4)
    lines.append(f'  %att = "tsp.attention"({q}, %kc, %vc, {k}, {v}, %mask) <{{heads = {H} : i64, kv_heads = {KVH} : i64, '
                 f'head_dim = {hd} : i64, scale_qk = 5.0e-05 : f64, scale_out = 7.874e-03 : f64}}> : '
                 f'({T(H * hd)}, tensor<{Lc}x{kvd}xi8>, tensor<{Lc}x{kvd}xi8>, {T(kvd)}, {T(kvd)}, tensor<{B}x{NL}xi8>) -> {T(H * hd)}')
    o = mm("%att", H * hd, "%wo", d, 6e-4)
    lines.append(f'  %r1 = "tsp.add"(%x, {o}) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : ({T(d)}, {T(d)}) -> {T(d)}')
    g = mm("%r1", d, "%wg", ffn, 6e-4)
    u = mm("%r1", d, "%wu", ffn, 6e-4)
    lines.append(f'  %sg = "tsp.lut"({g}) <{{table = array<i8: {silu}>}}> : ({T(ffn)}) -> {T(ffn)}')
    lines.append(f'  %gu = "tsp.mul"(%sg, {u}) <{{scale = 1.0e-02 : f64}}> : ({T(ffn)}, {T(ffn)}) -> {T(ffn)}')
    dn = mm("%gu", ffn, "%wd", d, 6e-4)
    lines.append(f'  %r2 = "tsp.add"(%r1, {dn}) <{{scale_a = 0.5 : f64, scale_b = 0.5 : f64}}> : ({T(d)}, {T(d)}) -> {T(d)}')
    lines.append(f"  func.return %r2 : {T(d)}")
    args = [f"%x: {T(d)}", f"%wq: tensor<{d}x{H * hd}xi8>", f"%wk: tensor<{d}x{kvd}xi8>", f"%wv: tensor<{d}x{kvd}xi8>",
            f"%kc: tensor<{Lc}x{kvd}xi8>", f"%vc: tensor<{Lc}x{kvd}xi8>", f"%mask: tensor<{B}x{NL}xi8>",
            f"%wo: tensor<{H * hd}x{d}xi8>", f"%wg: tensor<{d}x{ffn}xi8>", f"%wu: tensor<{d}x{ffn}xi8>",
            f"%wd: tensor<{ffn}x{d}xi8>"]
    return f"func.func @block({', '.join(args)}) -> {T(d)} {{\n" + "\n".join(lines) + "\n}\n"
