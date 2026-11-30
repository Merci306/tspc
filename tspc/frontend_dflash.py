"""DFlash 块扩散 drafter(z-lab/Qwen3-*-DFlash-b16)上模拟芯片。

结构(按官方 modeling_dflash.py 的语义自己实现,只读权重文件):
  * 上下文特征 = 目标模型若干层(Qwen3-8B 是第 1/9/17/25/33 层)输出拼接 [n, 5·d] -> fc -> RMSNorm(hidden_norm) = th
  * drafter 每层:th 经本层 k_proj(+ k_norm + RoPE)、v_proj 得到上下文的 K / V,按位置缓存(只算一次)
  * 一块 = 锚点 token + 15 个 mask token;块内双向注意力,注意力看 [上下文 K/V | 块自己的 K/V];
    末层 norm 之后经目标模型的 lm_head,第 1..15 行的 argmax 就是 15 个草稿
在芯片上拆成两段静态程序:
  * ctx 程序(本模块生成):新上下文特征 [n, 5·d] -> 每层的 K / V 行,由 host 追加进 drafter 的 cache
  * 块程序:就是一个 5 层的 Qwen3(frontend_hf.QuantLlama),mask 对块内全开、对 cache 开前 length 行
量化:FP8 激活 + int8 逐通道权重,用 float 实现(draft_float / ctx_float)在校准文本上记下各中间量的 max|x|。
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .frontend_hf import ACT_TYPE, LlamaShape, QuantLlama, _qw, _rms, _rope_f, quantize
from .numerics import rope_tables


@dataclass
class DFlashCfg:
    layers: tuple = (1, 9, 17, 25, 33)       # 取目标模型哪些层的输出做上下文特征
    block: int = 16
    mask_id: int = 151669


def load_dflash(path: str, St: LlamaShape, Wt: dict):
    """读 drafter 的 safetensors(只当数据读)-> (drafter 形状, float32 权重 dict, DFlashCfg)。
    权重 dict 与 frontend_hf.float_forward 的格式相同(W[l] = {n1, n2, q, k, v, o, g, u, d, qn, kn}),
    另有 fc [d, 5·d]、hn(hidden_norm);emb / lm 用目标模型的。"""
    from safetensors.torch import load_file
    sd = {k: v.float().numpy() for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
    cfg = DFlashCfg()
    cj = os.path.join(path, "config.json")
    if os.path.exists(cj):
        c = json.load(open(cj))
        dc = c.get("dflash_config", {})
        cfg = DFlashCfg(tuple(dc.get("target_layer_ids", cfg.layers)), c.get("block_size", cfg.block),
                        dc.get("mask_token_id", cfg.mask_id))
    nl = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
    S = LlamaShape(nl, St.d, St.heads, St.kv_heads, St.head_dim, sd["layers.0.mlp.gate_proj.weight"].shape[0],
                   St.vocab, St.eps, St.theta, qk_norm=True)
    W = {"emb": Wt["emb"], "lm": Wt["lm"], "nf": sd["norm.weight"], "fc": sd["fc.weight"],
         "hn": sd["hidden_norm.weight"]}
    for l in range(nl):
        p = f"layers.{l}."
        W[l] = {"n1": sd[p + "input_layernorm.weight"], "n2": sd[p + "post_attention_layernorm.weight"],
                "q": sd[p + "self_attn.q_proj.weight"], "k": sd[p + "self_attn.k_proj.weight"],
                "v": sd[p + "self_attn.v_proj.weight"], "o": sd[p + "self_attn.o_proj.weight"],
                "qn": sd[p + "self_attn.q_norm.weight"], "kn": sd[p + "self_attn.k_norm.weight"],
                "g": sd[p + "mlp.gate_proj.weight"], "u": sd[p + "mlp.up_proj.weight"],
                "d": sd[p + "mlp.down_proj.weight"]}
    return S, W, cfg


def _recorder(rec):
    def r(name, v):
        if rec is not None:
            rec[name] = max(rec.get(name, 0.0), float(np.abs(v).max()))
        return v
    return r


def ctx_float(S: LlamaShape, W, feat, positions, rec=None):
    """新上下文特征 [n, 5·d] -> 每层 (K [n, kvd](k_norm、RoPE 之后), V [n, kvd])。"""
    r = _recorder(rec)
    n, pos = len(feat), np.asarray(positions, np.float64)
    th = r("th", _rms(r("fc", r("feat", np.asarray(feat, np.float64)) @ W["fc"].T), W["hn"], S.eps))
    out = []
    for l in range(S.n_layers):
        w = W[l]
        k0 = _rms(r(f"kpc{l}", th @ w["k"].T).reshape(n, S.kv_heads, S.head_dim), w["kn"], S.eps).reshape(n, -1)
        k = _rope_f(k0, pos, S.kv_heads, S.head_dim, S.theta)
        r(f"k{l}", k0), r(f"k{l}", k)
        out.append((k, r(f"v{l}", th @ w["v"].T)))
    return out


def draft_float(S: LlamaShape, W, ctx, tokens, start, rec=None):
    """一块的 float 前向:ctx = 每层 (K, V) 的上下文缓存;tokens = 锚点 + mask;返回 logits [B, vocab]。
    中间量的名字与 QuantLlama.mlir 的校准名一致(块程序直接用 QuantLlama 生成)。"""
    r = _recorder(rec)
    B = len(tokens)
    pos = np.arange(start, start + B, dtype=np.float64)
    grp = S.heads // S.kv_heads
    h = r("h0", W["emb"][list(tokens)].astype(np.float64))
    for l in range(S.n_layers):
        w = W[l]
        a = r(f"a{l}", _rms(h, w["n1"], S.eps))
        q0 = _rms(r(f"qp{l}", a @ w["q"].T).reshape(B, S.heads, S.head_dim), w["qn"], S.eps).reshape(B, -1)
        k0 = _rms(r(f"kp{l}", a @ w["k"].T).reshape(B, S.kv_heads, S.head_dim), w["kn"], S.eps).reshape(B, -1)
        v = r(f"v{l}", a @ w["v"].T)
        q, k = _rope_f(q0, pos, S.heads, S.head_dim, S.theta), _rope_f(k0, pos, S.kv_heads, S.head_dim, S.theta)
        r(f"q{l}", q0), r(f"q{l}", q), r(f"k{l}", k0), r(f"k{l}", k)
        K, V = np.concatenate([ctx[l][0], k]), np.concatenate([ctx[l][1], v])
        att = np.zeros((B, S.heads * S.head_dim))
        for hh in range(S.heads):
            sl, g = slice(hh * S.head_dim, (hh + 1) * S.head_dim), hh // grp
            gs = slice(g * S.head_dim, (g + 1) * S.head_dim)
            sc = q[:, sl] @ K[:, gs].T / math.sqrt(S.head_dim)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            att[:, sl] = (p / p.sum(-1, keepdims=True)) @ V[:, gs]
        r(f"att{l}", att)
        h = r(f"hm{l}", h + r(f"o{l}", att @ w["o"].T))
        m = r(f"m{l}", _rms(h, w["n2"], S.eps))
        g_, u = r(f"g{l}", m @ w["g"].T), r(f"u{l}", m @ w["u"].T)
        sg = r(f"sg{l}", g_ / (1 + np.exp(-g_)))
        h = r(f"h{l + 1}", h + r(f"dn{l}", r(f"gu{l}", sg * u) @ w["d"].T))
    f = r("f", _rms(h, W["nf"], S.eps))
    return r("logits", f @ W["lm"].T)


@dataclass
class QuantDFlash:
    """量化后的 drafter:blk 是块程序(5 层 Qwen3 + 目标模型的 lm_head);ctx_mlir(N, var) 生成上下文程序。
    ctx 程序按输入特征的 scale 分档(var:"" = 普通行,"s" = attention sink 所在的首 token,单独一档)。"""
    S: LlamaShape
    cfg: DFlashCfg
    blk: QuantLlama
    cw: dict = field(default_factory=dict)        # ctx 程序独有的静态参数(fc、hidden_norm、各档的重量化 scale)
    cact: dict = field(default_factory=dict)      # 各档 ctx 程序的激活 scale:{var: {名字: scale}}

    def ctx_weights(self):
        keep = {k: v for k, v in self.cw.items() if isinstance(v, np.ndarray)}
        keep.update({k: v for k, v in self.blk.weights.items() if k[:3] in ("wkL", "wvL", "knL") and isinstance(v, np.ndarray)})
        return keep

    def ctx_inputs(self, feat_codes, positions):
        S = self.S
        ck, sk = rope_tables(positions, S.kv_heads, S.head_dim, S.theta)
        return {"feat": feat_codes, "cosk": ck, "sink": sk}

    def ctx_mlir(self, N: int, var: str = "") -> str:
        S, a, ab = self.S, self.cact[var], self.blk.act
        d, kvd, hd, F5 = S.d, S.kvd, S.head_dim, len(self.cfg.layers) * S.d
        AT = ACT_TYPE[self.blk.act_fmt][0]
        T = lambda n, e=AT: f"tensor<{N}x{n}x{e}>"            # noqa: E731
        args = [f"%feat: {T(F5)}", f"%cosk: {T(kvd, 'i8')}", f"%sink: {T(kvd, 'i8')}"]
        body, cnt = ["  %c0 = arith.constant 0 : i32"], [0]

        def fresh(p):
            cnt[0] += 1
            return f"%{p}{cnt[0]}"

        def lin(x, K, wname, sname, Nn):
            e, z, acc, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
            body.extend([
                f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
                f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f"  {acc} = linalg.matmul ins({x}, %{wname} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) "
                f"-> {T(Nn, 'i32')}",
                f'  {y} = "tsp.requant_pc"({acc}, %{sname}) : ({T(Nn, "i32")}, tensor<{Nn}xf32>) -> {T(Nn)}'])
            if f"%{wname}:" not in " ".join(args):
                args.append(f"%{wname}: tensor<{K}x{Nn}xi8>")
            args.append(f"%{sname}: tensor<{Nn}xf32>")
            return y

        fc = lin("%feat", F5, "wfc", f"sfc{var}", d)
        th = fresh("n")
        body.append(f'  {th} = "tsp.rmsnorm"({fc}, %hn) <{{scale_in = {a["fc"]:.10e} : f64, '
                    f'scale_out = {a["fc"] * self.cw["hns"] / a["th"]:.10e} : f64, eps = {S.eps:.6e} : f64}}> : '
                    f'({T(d)}, tensor<{d}xi8>) -> {T(d)}')
        args.append(f"%hn: tensor<{d}xi8>")
        rets = []
        for l in range(S.n_layers):
            P = f"L{l}"
            kp = lin(th, d, f"wk{P}", f"skc{var}{P}", kvd)
            kn, k = fresh("qn"), fresh("p")
            s_in = a[f"kpc{l}"]
            body.append(f'  {kn} = "tsp.rmsnorm_head"({kp}, %kn{P}) <{{head_dim = {hd} : i64, scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_in * self.blk.weights[f"kn{P}s"] / ab[f"k{l}"]:.10e} : f64, '
                        f'eps = {S.eps:.6e} : f64}}> : ({T(kvd)}, tensor<{hd}xi8>) -> {T(kvd)}')
            args.append(f"%kn{P}: tensor<{hd}xi8>")
            body.append(f'  {k} = "tsp.rope"({kn}, %cosk, %sink) <{{head_dim = {hd} : i64}}> : '
                        f"({T(kvd)}, {T(kvd, 'i8')}, {T(kvd, 'i8')}) -> {T(kvd)}")
            rets += [k, lin(th, d, f"wv{P}", f"svc{var}{P}", kvd)]
        body.append(f"  func.return {', '.join(rets)} : {', '.join([T(kvd)] * len(rets))}")
        return (f"func.func @dflash_ctx({', '.join(args)}) -> ({', '.join([T(kvd)] * len(rets))}) {{\n"
                + "\n".join(body) + "\n}\n")


def quantize_dflash(S: LlamaShape, W, cfg: DFlashCfg, rec_blk: dict, rec_ctx: dict, lmax: int,
                    act_fmt="e4m3", out_fmt="bf16", lm_codes=None, feat_scale=None, resid_fmt="act") -> QuantDFlash:
    """rec_blk:块程序的校准(draft_float 记下的);rec_ctx:{var: ctx_float 记下的}。
    K / V 的 scale 取块与上下文两边的较大者(两边写进同一份 cache)。lm_codes:目标模型已量化的 lm_head(共用同一个数组)。
    feat_scale:{var: 输入特征的 scale},必须与产出特征的目标模型程序一致(目标程序的 act["feat"])。"""
    qmax = ACT_TYPE[act_fmt][1]
    rb = dict(rec_blk)
    for l in range(S.n_layers):
        for n in ("k", "v"):
            rb[f"{n}{l}"] = max([rb[f"{n}{l}"]] + [rc[f"{n}{l}"] for rc in rec_ctx.values()])
    blk = quantize(S, W, None, lmax=lmax, act_fmt=act_fmt, out_fmt=out_fmt, resid_fmt=resid_fmt, rec=rb)
    if lm_codes is not None and np.array_equal(blk.weights["wlm"], lm_codes):
        blk.weights["wlm"] = lm_codes                     # 同一个数组:参考实现的权重缓存只存一份
    qd = QuantDFlash(S, cfg, blk)
    qd.cw["wfc"], qs_fc = _qw(W["fc"])
    s = float(np.abs(W["hn"]).max()) / 127.0
    qd.cw["hn"], qd.cw["hns"] = np.clip(np.rint(W["hn"] / s), -127, 127).astype(np.int8), s
    for var, rc in rec_ctx.items():
        a = {k: max(v, 1e-6) / qmax for k, v in rc.items()}
        if feat_scale is not None:
            a["feat"] = feat_scale[var]
        for l in range(S.n_layers):                       # cache 里的 K / V 用块程序的 scale
            a[f"k{l}"], a[f"v{l}"] = blk.act[f"k{l}"], blk.act[f"v{l}"]
        qd.cact[var] = a
        qd.cw[f"sfc{var}"] = (a["feat"] * qs_fc / a["fc"]).astype(np.float32)
        for l in range(S.n_layers):
            P = f"L{l}"
            qd.cw[f"skc{var}{P}"] = (a["th"] * blk._qs[f"k{P}"] / a[f"kpc{l}"]).astype(np.float32)
            qd.cw[f"svc{var}{P}"] = (a["th"] * blk._qs[f"v{P}"] / a[f"v{l}"]).astype(np.float32)
    return qd
