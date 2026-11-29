"""常用模型结构的 MLIR 生成器(测试和示例共用)。"""
import numpy as np

from .numerics import make_lut


def attn_text(B, H, KVH, hd, Lc, scale_qk=5e-5, scale_out=1 / 127):
    """单独一个注意力算子:q / 新 token 的 k、v / KV cache / mask 都是函数参数。"""
    D, kvd, NL = H * hd, KVH * hd, Lc + B
    return f"""
func.func @attn(%q: tensor<{B}x{D}xi8>, %kc: tensor<{Lc}x{kvd}xi8>, %vc: tensor<{Lc}x{kvd}xi8>,
                %kn: tensor<{B}x{kvd}xi8>, %vn: tensor<{B}x{kvd}xi8>, %mask: tensor<{B}x{NL}xi8>) -> tensor<{B}x{D}xi8> {{
  %o = "tsp.attention"(%q, %kc, %vc, %kn, %vn, %mask) <{{heads = {H} : i64, kv_heads = {KVH} : i64, head_dim = {hd} : i64,
        scale_qk = {scale_qk:.10e} : f64, scale_out = {scale_out:.10e} : f64}}>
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
