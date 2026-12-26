"""HuggingFace LLaMA 系模型 -> int8 量化 -> tsp MLIR。

量化方案(W8A8):
  * 线性层权重按输出通道对称量化(tsp.requant_pc,每通道一个 float32 scale)
  * 激活按张量对称量化,scale = 校准数据上的 max|x| / 127(在 float 前向里逐个中间张量记录)
  * RMSNorm 权重按张量量化;SiLU 用 int8 查表;RoPE 的 cos/sin 由 host 按位置生成 int8 表
float 前向用 numpy 自己实现(便于记录 RoPE 之后的 q/k 等中间量),并与 transformers 的输出对齐校验。
"""
import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from .numerics import encode, make_lut, nvfp4_encode, rope_tables


@dataclass
class LlamaShape:
    n_layers: int
    d: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    eps: float
    theta: float
    qk_norm: bool = False                        # Qwen3:q、k 投影之后逐 head 做 RMSNorm(再做 RoPE)

    @property
    def kvd(self):
        return self.kv_heads * self.head_dim


def load_hf(name: str):
    """从 HuggingFace 加载 LLaMA 系模型(含 Qwen3),返回 (形状, float32 权重 dict, tokenizer, 模型)。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    shape, W = from_model(m)
    return shape, W, tok, m


def from_model(m):
    """内存里的 HF 模型 -> (形状, float32 权重 dict)。Qwen3 的 q_norm / k_norm 记作 W[l]["qn"] / W[l]["kn"]。"""
    c = m.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    shape = LlamaShape(c.num_hidden_layers, c.hidden_size, c.num_attention_heads,
                       getattr(c, "num_key_value_heads", c.num_attention_heads), hd, c.intermediate_size,
                       c.vocab_size, c.rms_norm_eps, getattr(c, "rope_theta", 10000.0))
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in m.state_dict().items()}
    W = {"emb": sd["model.embed_tokens.weight"], "nf": sd["model.norm.weight"],
         "lm": sd.get("lm_head.weight", sd["model.embed_tokens.weight"])}
    for l in range(shape.n_layers):
        p = f"model.layers.{l}."
        W[l] = {"n1": sd[p + "input_layernorm.weight"], "n2": sd[p + "post_attention_layernorm.weight"],
                "q": sd[p + "self_attn.q_proj.weight"], "k": sd[p + "self_attn.k_proj.weight"],
                "v": sd[p + "self_attn.v_proj.weight"], "o": sd[p + "self_attn.o_proj.weight"],
                "g": sd[p + "mlp.gate_proj.weight"], "u": sd[p + "mlp.up_proj.weight"],
                "d": sd[p + "mlp.down_proj.weight"]}
        if p + "self_attn.q_norm.weight" in sd:
            shape.qk_norm = True
            W[l]["qn"], W[l]["kn"] = sd[p + "self_attn.q_norm.weight"], sd[p + "self_attn.k_norm.weight"]
    return shape, W


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _rope_f(x, pos, nh, hd, theta):
    inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
    ang = pos[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, 1)
    sin = np.concatenate([np.sin(ang)] * 2, 1)
    x = x.reshape(len(pos), nh, hd)
    rot = np.concatenate([-x[..., hd // 2:], x[..., :hd // 2]], -1)
    return (x * cos[:, None] + rot * sin[:, None]).reshape(len(pos), nh * hd)


def float_forward(S: LlamaShape, W, tokens, rec=None, n_layers=None, fq=None, hid=None, rec_from=0, rec_tail=None):
    """整段序列的 float 前向(因果注意力),返回 logits [T, vocab];rec 不为 None 时记录各中间量的 max|x|。
    fq:{中间量名: 量化函数 v -> v'},对这些中间量做模拟量化(诊断用:找出是哪类张量的量化误差最大)。
    hid:dict,记下每层的输出 hid[l + 1] = h(与 HF 的 hidden_states[l + 1] 相同;DFlash 的上下文特征用)。
    rec_from:只统计第 rec_from 个位置之后的行(decode 程序的校准不含 attention sink 所在的首 token)。
    rec_tail:同一遍前向里另记一份只含第 1 个位置之后各行的 max|x|。"""
    T = len(tokens)
    pos = np.arange(T, dtype=np.float64)

    def r(name, v):
        if rec is not None:
            vv = v[rec_from:] if rec_from and np.ndim(v) and len(v) == T else v
            rec[name] = max(rec.get(name, 0.0), float(np.abs(vv).max()))
        if rec_tail is not None and np.ndim(v) and len(v) == T and T > 1:
            rec_tail[name] = max(rec_tail.get(name, 0.0), float(np.abs(v[1:]).max()))
        if fq is not None and name in fq:
            v = fq[name](v)
        return v

    h = r("h0", W["emb"][tokens].astype(np.float64))
    grp = S.heads // S.kv_heads
    causal = np.tril(np.ones((T, T), bool))
    for l in range(n_layers if n_layers is not None else S.n_layers):
        w = W[l]
        a = r(f"a{l}", _rms(h, w["n1"], S.eps))
        q0, k0, v = a @ w["q"].T, a @ w["k"].T, r(f"v{l}", a @ w["v"].T)
        if S.qk_norm:                                  # Qwen3:投影之后逐 head 做 RMSNorm,再做 RoPE
            q0 = _rms(r(f"qp{l}", q0).reshape(T, S.heads, S.head_dim), w["qn"], S.eps).reshape(T, -1)
            k0 = _rms(r(f"kp{l}", k0).reshape(T, S.kv_heads, S.head_dim), w["kn"], S.eps).reshape(T, -1)
        q, k = _rope_f(q0, pos, S.heads, S.head_dim, S.theta), _rope_f(k0, pos, S.kv_heads, S.head_dim, S.theta)
        r(f"q{l}", q0), r(f"q{l}", q)                  # RoPE 前后共用一个 scale
        r(f"k{l}", k0), r(f"k{l}", k)
        att = np.zeros((T, S.heads * S.head_dim))
        for hh in range(S.heads):
            g = hh // grp
            qs = q[:, hh * S.head_dim:(hh + 1) * S.head_dim]
            ks = k[:, g * S.head_dim:(g + 1) * S.head_dim]
            vs = v[:, g * S.head_dim:(g + 1) * S.head_dim]
            sc = np.where(causal, qs @ ks.T / math.sqrt(S.head_dim), -np.inf)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            att[:, hh * S.head_dim:(hh + 1) * S.head_dim] = (p / p.sum(-1, keepdims=True)) @ vs
        r(f"att{l}", att)
        h = r(f"hm{l}", h + r(f"o{l}", att @ w["o"].T))
        m = r(f"m{l}", _rms(h, w["n2"], S.eps))
        g_, u = r(f"g{l}", m @ w["g"].T), r(f"u{l}", m @ w["u"].T)
        sg = r(f"sg{l}", g_ / (1 + np.exp(-g_)))
        gu = r(f"gu{l}", sg * u)
        h = r(f"h{l + 1}", h + r(f"dn{l}", gu @ w["d"].T))
        if hid is not None:
            hid[l + 1] = h
    f = r("f", _rms(h, W["nf"], S.eps))
    return r("logits", f @ W["lm"].T)


def _qw(w):
    """线性层权重 [out, in] -> int8 [in, out] + 每个输出通道的 scale。"""
    wt = np.asarray(w, np.float64).T
    s = np.maximum(np.abs(wt).max(0), 1e-12) / 127.0
    return np.clip(np.rint(wt / s), -127, 127).astype(np.int8), s


ACT_TYPE = {"i8": ("i8", 127.0), "e4m3": ("f8E4M3FN", 448.0)}     # 激活格式 -> (MLIR 元素类型, 最大码值)


@dataclass
class QuantLlama:
    """量化后的模型:mlir(N) 生成程序文本,step_inputs() 生成每步的 x / cos / sin,weights 是静态参数。
    act_fmt:激活格式。"e4m3"(FP8)能同时表示巨大激活和普通值;"i8" 仅用于对比。"""
    S: LlamaShape
    lmax: int
    weights: dict = field(default_factory=dict)
    act: dict = field(default_factory=dict)      # 激活 scale
    _qs: dict = field(default_factory=dict)      # 每个线性层的 float64 逐通道权重 scale
    emb: np.ndarray = None
    act_fmt: str = "e4m3"
    weight_fmt: str = "i8"                       # "i8"(逐通道 int8)或 "nvfp4"(E2M1 + 每 16 个一个 E4M3 块 scale)
    resid_fmt: str = "act"                       # 残差流的格式:"act"(与激活相同)或 "bf16"(16 位,双 E4M3)
    resid_bf16_layers: tuple | None = None       # 选择性 16 位残差:非空时仅这些层用 16 位残差,其余层保持 act_fmt(如 (6..35))
    out_fmt: str = "act"                         # logits 的格式:"act" 或 "bf16"(FP8 logits 的前几名常被舍成同一个值,argmax 失真)
    attn_shards: int = 1                         # 注意力序列并行段数(> 1 切位置到多芯片)
    head_shards: int = 1                         # 注意力按 head 切组数(> 1 时 QKV 谁要谁算,o_proj 按 k_block 行切分)
    o_fmt: str = ""                              # head_shards > 1 时 o_proj 行切分部分和格式:"" = float32;"e4m3x2" / "e4m3"
    down_shards: int = 0                         # > 0:FFN 的 down 按行切分(Megatron 式,k_shards)
    down_fmt: str = ""                           # 行切分部分和的传输格式:"" = float32;"e4m3x2" / "e4m3"
    fold_norm: bool = False                      # RMSNorm 融进后面的矩阵乘(权重已折进 W,r 在输出重量化时乘上)
    hidden_out: tuple = ()                       # 额外返回这些层的输出(FP8,scale = act["feat"];DFlash 的上下文特征)

    def _layer_bf16(self, l: int) -> bool:
        if self.resid_bf16_layers is not None:
            return l in self.resid_bf16_layers
        return self.resid_fmt == "bf16"

    @property
    def logits_fmt(self):
        return "e4m3x2" if self.out_fmt == "bf16" else self.act_fmt

    @property
    def n_layers(self):
        return self.S.n_layers

    @property
    def kvd(self):
        return self.S.kvd

    def weights_for(self, n_layers):
        return program_weights(self, n_layers)

    def step_inputs(self, tokens, positions):
        S = self.S
        x = encode(self.emb[list(tokens)] / self.act["h0"], "e4m3x2" if self._layer_bf16(0) else self.act_fmt)
        cq, sq = rope_tables(positions, S.heads, S.head_dim, S.theta)
        ck, sk = rope_tables(positions, S.kv_heads, S.head_dim, S.theta)
        return {"x": x, "cos": cq, "sin": sq, "cosk": ck, "sink": sk}

    def mlir(self, N: int, n_layers: int | None = None) -> str:
        S, a = self.S, self.act
        L = S.n_layers if n_layers is None else n_layers
        d, H, KVH, hd, F, Vv, kvd, Lm = S.d, S.heads, S.kv_heads, S.head_dim, S.ffn, S.vocab, S.kvd, self.lmax
        AT = ACT_TYPE[self.act_fmt][0]
        T = lambda n, e=AT: f"tensor<{N}x{n}x{e}>"            # noqa: E731   激活默认用 act_fmt
        rt_of = lambda l: "bf16" if self._layer_bf16(l) else AT    # noqa: E731
        RT0 = rt_of(0)
        body, cnt = ["  %c0 = arith.constant 0 : i32"], [0]
        args = [f"%x: {T(d, RT0)}", f"%mask: tensor<{N}x{Lm + N}xi8>", f"%cos: {T(H * hd, 'i8')}", f"%sin: {T(H * hd, 'i8')}",
                f"%cosk: {T(kvd, 'i8')}", f"%sink: {T(kvd, 'i8')}"]

        def fresh(p):
            cnt[0] += 1
            return f"%{p}{cnt[0]}"

        def lin(x, K, wname, Nn, OT=None, ks=0, kb=0, kf=None):
            e, z, acc, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
            kp = ""                                               # 行切分(down 或按 head 切时的 o_proj)
            if ks:
                fmt_ = self.down_fmt if kf is None else kf
                parts_ = [f"k_shards = {ks} : i64"]
                if kb:
                    parts_.append(f"k_block = {kb} : i64")
                if fmt_:
                    parts_.append(f'k_fmt = "{fmt_}"')
                kp = f" <{{{', '.join(parts_)}}}>"
            YT = T(Nn, OT) if OT else T(Nn)                      # 输出类型(默认与激活相同)
            if self.weight_fmt == "nvfp4":
                body.extend([
                    f'  {acc} = "tsp.matmul_nvfp4"({x}, %wq{wname}, %ws{wname}) : ({T(K)}, tensor<{K // 2}x{Nn}xi8>, '
                    f'tensor<{K // 16}x{Nn}xf8E4M3FN>) -> {T(Nn, "i32")}',
                    f'  {y} = "tsp.requant_pc"({acc}, %s{wname}){kp} : ({T(Nn, "i32")}, tensor<{Nn}xf32>) -> {YT}'])
                args.extend([f"%wq{wname}: tensor<{K // 2}x{Nn}xi8>", f"%ws{wname}: tensor<{K // 16}x{Nn}xf8E4M3FN>",
                             f"%s{wname}: tensor<{Nn}xf32>"])
                return y
            body.extend([
                f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
                f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f"  {acc} = linalg.matmul ins({x}, %w{wname} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f'  {y} = "tsp.requant_pc"({acc}, %s{wname}){kp} : ({T(Nn, "i32")}, tensor<{Nn}xf32>) -> {YT}'])
            args.extend([f"%w{wname}: tensor<{K}x{Nn}xi8>", f"%s{wname}: tensor<{Nn}xf32>"])
            return y

        def lin_r(x, K, wname, Nn, r):            # norm 融进矩阵乘:直接吃残差流,输出时乘 r 与逐通道 scale
            e, z, acc, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
            if self.weight_fmt == "nvfp4":
                body.extend([
                    f'  {acc} = "tsp.matmul_nvfp4"({x}, %wq{wname}, %ws{wname}) : ({T(K)}, tensor<{K // 2}x{Nn}xi8>, '
                    f'tensor<{K // 16}x{Nn}xf8E4M3FN>) -> {T(Nn, "i32")}',
                    f'  {y} = "tsp.requant_r"({acc}, {r}, %s{wname}) : ({T(Nn, "i32")}, tensor<{N}xf32>, tensor<{Nn}xf32>) -> {T(Nn)}'])
                args.extend([f"%wq{wname}: tensor<{K // 2}x{Nn}xi8>", f"%ws{wname}: tensor<{K // 16}x{Nn}xf8E4M3FN>",
                             f"%s{wname}: tensor<{Nn}xf32>"])
                return y
            body.extend([
                f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
                f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f"  {acc} = linalg.matmul ins({x}, %w{wname} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f'  {y} = "tsp.requant_r"({acc}, {r}, %s{wname}) : ({T(Nn, "i32")}, tensor<{N}xf32>, tensor<{Nn}xf32>) -> {T(Nn)}'])
            args.extend([f"%w{wname}: tensor<{K}x{Nn}xi8>", f"%s{wname}: tensor<{Nn}xf32>"])
            return y

        def rms_r(x, s_in, rt):
            r = fresh("rr")
            body.append(f'  {r} = "tsp.rms_r"({x}) <{{scale_in = {s_in:.10e} : f64, eps = {S.eps:.6e} : f64}}> : '
                        f'({T(d, rt)}) -> tensor<{N}xf32>')
            return r

        def norm(x, wname, s_in, s_out, rt):
            y = fresh("n")
            body.append(f'  {y} = "tsp.rmsnorm"({x}, %{wname}) <{{scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_out:.10e} : f64, eps = {S.eps:.6e} : f64}}> : ({T(d, rt)}, tensor<{d}xi8>) -> {T(d)}')
            args.append(f"%{wname}: tensor<{d}xi8>")
            return y

        def add(x, y, sa, sb, rt_in, rt_out):
            z = fresh("r")
            body.append(f'  {z} = "tsp.add"({x}, {y}) <{{scale_a = {sa:.10e} : f64, scale_b = {sb:.10e} : f64}}> '
                        f": ({T(d, rt_in)}, {T(d)}) -> {T(d, rt_out)}")
            return z

        def qkn(x, D, which, l, P):              # Qwen3:投影之后逐 head 的 RMSNorm(q_norm / k_norm)
            if not S.qk_norm:
                return x
            y = fresh("qn")
            s_in, s_out = a[f"{which}p{l}"], a[f"{which}p{l}"] * self.weights[f"{which}n{P}s"] / a[f"{which}{l}"]
            body.append(f'  {y} = "tsp.rmsnorm_head"({x}, %{which}n{P}) <{{head_dim = {hd} : i64, scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_out:.10e} : f64, eps = {S.eps:.6e} : f64}}> : ({T(D)}, tensor<{hd}xi8>) -> {T(D)}')
            args.append(f"%{which}n{P}: tensor<{hd}xi8>")
            return y

        def rope(x, D, c, s):
            y = fresh("p")
            body.append(f'  {y} = "tsp.rope"({x}, %{c}, %{s}) <{{head_dim = {hd} : i64}}> : '
                        f"({T(D)}, {T(D, 'i8')}, {T(D, 'i8')}) -> {T(D)}")
            return y

        sh_p = (f', seq_shards = {self.attn_shards} : i64' if self.attn_shards > 1 else '') + \
               (f', head_shards = {self.head_shards} : i64' if self.head_shards > 1 else '')
        h, rt_cur, kv_out, hid_out = "%x", RT0, [], []
        for l in range(L):
            P = f"L{l}"
            sh, sa_ = a[f"h{l}"], a[f"a{l}"]
            rt_next = rt_of(l + 1) if l + 1 < L else rt_cur
            fold_l = self.fold_norm and rt_cur != "bf16"
            if fold_l:
                r1 = rms_r(h, sh, rt_cur)
                q = rope(qkn(lin_r(h, d, f"q{P}", H * hd, r1), H * hd, "q", l, P), H * hd, "cos", "sin")
                k = rope(qkn(lin_r(h, d, f"k{P}", kvd, r1), kvd, "k", l, P), kvd, "cosk", "sink")
                v = lin_r(h, d, f"v{P}", kvd, r1)
            else:
                an = norm(h, f"n1{P}", sh, sh * self.weights[f"n1{P}s"] / sa_, rt_cur)
                q = rope(qkn(lin(an, d, f"q{P}", H * hd), H * hd, "q", l, P), H * hd, "cos", "sin")
                k = rope(qkn(lin(an, d, f"k{P}", kvd), kvd, "k", l, P), kvd, "cosk", "sink")
                v = lin(an, d, f"v{P}", kvd)
            att = fresh("att")
            cache = f"tensor<{Lm}x{kvd}x{AT}>"
            body.append(f'  {att} = "tsp.attention"({q}, %kc{P}, %vc{P}, {k}, {v}, %mask) <{{heads = {H} : i64, '
                        f'kv_heads = {KVH} : i64, head_dim = {hd} : i64, '
                        f'scale_qk = {a[f"q{l}"] * a[f"k{l}"] / math.sqrt(hd):.10e} : f64, '
                        f'scale_out = {a[f"v{l}"] / (127.0 * a[f"att{l}"]):.10e} : f64{sh_p}}}> : '
                        f'({T(H * hd)}, {cache}, {cache}, {T(kvd)}, {T(kvd)}, '
                        f'tensor<{N}x{Lm + N}xi8>) -> {T(H * hd)}')
            args += [f"%kc{P}: {cache}", f"%vc{P}: {cache}"]
            if self.head_shards > 1:
                sp_ = max(1, self.attn_shards)
                o = lin(att, H * hd, f"o{P}", d, ks=self.head_shards * sp_,
                        kb=(H // self.head_shards) * hd // sp_, kf=self.o_fmt)
            else:
                o = lin(att, H * hd, f"o{P}", d)
            h = add(h, o, sh / a[f"hm{l}"], a[f"o{l}"] / a[f"hm{l}"], rt_cur, rt_cur)
            if fold_l:
                r2 = rms_r(h, a[f"hm{l}"], rt_cur)
                g, u = lin_r(h, d, f"g{P}", F, r2), lin_r(h, d, f"u{P}", F, r2)
            else:
                m = norm(h, f"n2{P}", a[f"hm{l}"], a[f"hm{l}"] * self.weights[f"n2{P}s"] / a[f"m{l}"], rt_cur)
                g, u = lin(m, d, f"g{P}", F), lin(m, d, f"u{P}", F)
            silu = make_lut(lambda t: t / (1 + np.exp(-t)), a[f"g{l}"], a[f"sg{l}"], self.act_fmt, self.act_fmt)
            sg, gu = fresh("sg"), fresh("gu")
            body.append(f'  {sg} = "tsp.lut"({g}) <{{table = array<i8: {", ".join(map(str, silu))}>}}> : ({T(F)}) -> {T(F)}')
            body.append(f'  {gu} = "tsp.mul"({sg}, {u}) <{{scale = {a[f"sg{l}"] * a[f"u{l}"] / a[f"gu{l}"]:.10e} : f64}}> '
                        f": ({T(F)}, {T(F)}) -> {T(F)}")
            dn = lin(gu, F, f"d{P}", d, ks=self.down_shards)
            hprev = h
            h = add(h, dn, a[f"hm{l}"] / a[f"h{l + 1}"], a[f"dn{l}"] / a[f"h{l + 1}"], rt_cur, rt_next)
            kv_out += [(k, kvd), (v, kvd)]
            if l in self.hidden_out:               # 同一个残差加按特征的 scale 再写一份(FP8;DFlash 的上下文特征)
                ft = fresh("ft")
                body.append(f'  {ft} = "tsp.add"({hprev}, {dn}) <{{scale_a = {a[f"hm{l}"] / a["feat"]:.10e} : f64, '
                            f'scale_b = {a[f"dn{l}"] / a["feat"]:.10e} : f64}}> : ({T(d, rt_cur)}, {T(d)}) -> {T(d)}')
                hid_out.append(ft)
            rt_cur = rt_next
        sl = a[f"h{L}"]
        f = norm(h, "nf", sl, sl * self.weights["nfs"] / a["f"], rt_cur)
        LT = "bf16" if self.out_fmt == "bf16" else None        # logits 的元素类型(None = 与激活相同)
        logits = lin(f, d, "lm", Vv, OT=LT)
        rets = [(logits, Vv)] + kv_out + [(x_, d) for x_ in hid_out]
        rt = [T(Vv, LT) if LT else T(Vv)] + [T(n) for _, n in kv_out] + [T(d)] * len(hid_out)
        body.append(f"  func.return {', '.join(r for r, _ in rets)} : {', '.join(rt)}")
        return (f"func.func @llama({', '.join(args)}) -> ({', '.join(rt)}) {{\n"
                + "\n".join(body) + "\n}\n")


def quantize(S: LlamaShape, W, calib_tokens, lmax=64, act_fmt="e4m3", weight_fmt="i8", resid_fmt="act",
             out_fmt="act", headroom=1.0, fold_norm=False, rec=None) -> QuantLlama:
    """在 calib_tokens 上跑 float 前向做校准,再把权重量化(int8 逐通道,或 NVFP4);激活格式默认 FP8 E4M3。
    headroom:激活 scale 在校准最大值之上留的余量(新文本常超出校准范围,FP8 饱和会截断)。
    rec:已有的校准结果(float_forward 记下的各中间量 max|x|),给了就不再跑 float 前向。"""
    if rec is None:
        rec = {}
        float_forward(S, W, calib_tokens, rec)
    qmax = ACT_TYPE[act_fmt][1]
    act = {k: max(v, 1e-6) * headroom / qmax for k, v in rec.items()}
    qm = QuantLlama(S, lmax, act=act, emb=W["emb"].astype(np.float64), act_fmt=act_fmt, weight_fmt=weight_fmt,
                    resid_fmt=resid_fmt, out_fmt=out_fmt, fold_norm=fold_norm)

    def qw(name, m):                              # 线性层权重 [out, in] -> 存进 qm.weights,返回每个输出通道的 scale
        if weight_fmt == "nvfp4":
            wq, ws, g = nvfp4_encode(np.asarray(m, np.float64).T)
            w[f"wq{name}"], w[f"ws{name}"] = wq, ws
            return np.full(m.shape[0], g)
        w[f"w{name}"], s = _qw(m)
        return s
    w = qm.weights
    for l in range(S.n_layers):
        P = f"L{l}"
        for key in "qkvogud":
            m_ = W[l][key]
            if fold_norm and key in "qkvgu":             # norm 的权重沿输入维折进去:W'[o, i] = W[o, i]·w[i]
                m_ = np.asarray(m_, np.float64) * np.asarray(W[l]["n1" if key in "qkv" else "n2"], np.float64)[None, :]
            qm._qs[f"{key}{P}"] = qw(f"{key}{P}", m_)
        for nk in ("n1", "n2") + (("qn", "kn") if S.qk_norm else ()):
            s = float(np.abs(W[l][nk]).max()) / 127.0
            w[f"{nk}{P}"] = np.clip(np.rint(W[l][nk] / s), -127, 127).astype(np.int8)
            w[f"{nk}{P}s"] = s
    s = float(np.abs(W["nf"]).max()) / 127.0
    w["nf"], w["nfs"] = np.clip(np.rint(W["nf"] / s), -127, 127).astype(np.int8), s
    qm._qs["lm"] = qw("lm", W["lm"])
    _set_scales(qm)
    return qm


def _set_scales(qm: QuantLlama):
    """逐通道重量化的 scale = 输入激活 scale × 权重通道 scale / 输出激活 scale(随激活 scale 变)。"""
    S, act, w = qm.S, qm.act, qm.weights
    for l in range(S.n_layers):
        P = f"L{l}"
        a1, a2 = (f"h{l}", f"hm{l}") if qm.fold_norm else (f"a{l}", f"m{l}")   # 折叠后矩阵乘直接吃残差流
        qo, ko = (f"qp{l}", f"kp{l}") if S.qk_norm else (f"q{l}", f"k{l}")      # Qwen3:投影输出在 q/k norm 之前
        for key, (sin_, sout) in {"q": (a1, qo), "k": (a1, ko), "v": (a1, f"v{l}"),
                                  "o": (f"att{l}", f"o{l}"), "g": (a2, f"g{l}"), "u": (a2, f"u{l}"),
                                  "d": (f"gu{l}", f"dn{l}")}.items():
            w[f"s{key}{P}"] = (act[sin_] * qm._qs[f"{key}{P}"] / act[sout]).astype(np.float32)
    w["slm"] = (act["f"] * qm._qs["lm"] / act["logits"]).astype(np.float32)


def variant(qm: QuantLlama, rec=None, headroom=1.0, share=(), **kw) -> QuantLlama:
    """同一份量化权重(int8 数组是同一批对象)换一套激活 scale / 格式:例如 prefill 与 decode 各用各的校准。
    rec:新的校准结果;share:与 qm 保持相同 scale 的中间量(如 KV cache 的 k、v —— 两段程序共用一份 cache)。"""
    q = dataclasses.replace(qm, weights=dict(qm.weights), **kw)
    if rec is not None:
        qmax = ACT_TYPE[q.act_fmt][1]
        q.act = {k: max(v, 1e-6) * headroom / qmax for k, v in rec.items()}
        q.act.update({k: qm.act[k] for k in share})
    _set_scales(q)
    return q


def program_weights(qm: QuantLlama, n_layers: int) -> dict:
    """只取前 n_layers 层的静态参数(去掉 norm 的标量 scale 记录项)。"""
    keep = {}
    for k, v in qm.weights.items():
        if k.endswith("s") and not isinstance(v, np.ndarray):
            continue
        if "L" in k and int(k.split("L")[-1]) >= n_layers:
            continue
        keep[k] = v
    return keep
