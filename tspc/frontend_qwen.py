"""Qwen3-Next / 3.5 式混合模型的缩小版(随机权重):每 4 层里 3 层 Gated DeltaNet + 1 层全注意力,FP8 量化后
在模拟芯片上真跑。

Gated DeltaNet 层(与 HF transformers 的 Qwen3NextGatedDeltaNet 一致的计算图):
  a = RMSNorm(h);qkv = a·W_qkv -> 因果短卷积(K=4,深度卷积)+ SiLU -> 切成 q、k、v
  z = a·W_z(输出门);α 的输入 a·W_a、β 的输入 a·W_b(每个 value head 一个)
  o = 递推 gated delta rule(状态 float32,见 tsp.gdn);y = RMSNorm_head(o)·w·silu(z);h += y·W_o
  KV cache 换成两样定长的东西:递推状态 [dk, H·dv](float32)和短卷积历史(最近 K-1 个 qkv 行)
全注意力层:LLaMA 式 GQA + RoPE。[简化] 省略了 Qwen3-Next 全注意力层的 q/k norm、输出门、部分 RoPE;
FFN 用 dense SwiGLU(真模型是 512 专家 MoE)。
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .frontend_hf import ACT_TYPE, _qw, _rms, _rope_f
from .numerics import encode, make_lut, rope_tables


@dataclass
class HybridShape:
    types: tuple = ("gdn", "gdn", "gdn", "attn")
    d: int = 320
    hk: int = 2                 # GDN 的 key head 数
    hv: int = 4                 # GDN 的 value head 数
    dk: int = 64
    dv: int = 64
    conv: int = 4
    heads: int = 4              # 全注意力
    kv_heads: int = 2
    head_dim: int = 80
    ffn: int = 640
    vocab: int = 640
    eps: float = 1e-6
    theta: float = 10000.0

    @property
    def n_layers(self):
        return len(self.types)

    @property
    def C(self):                # 短卷积的通道数 = q、k、v 拼在一起
        return 2 * self.hk * self.dk + self.hv * self.dv

    @property
    def kvd(self):
        return self.kv_heads * self.head_dim


def random_weights(S: HybridShape, seed=0):
    rng = np.random.default_rng(seed)

    def g(*s, std=None):
        return rng.normal(0, std or 1 / math.sqrt(s[-1]), s)
    W = {"emb": g(S.vocab, S.d, std=1.0), "nf": 1 + 0.1 * g(S.d, std=1), "lm": g(S.vocab, S.d)}
    for l, ty in enumerate(S.types):
        w = {"n1": 1 + 0.1 * g(S.d, std=1), "n2": 1 + 0.1 * g(S.d, std=1), "g": g(S.ffn, S.d), "u": g(S.ffn, S.d),
             "d": g(S.d, S.ffn)}
        if ty == "gdn":
            # A_log、dt_bias 按 HF / Mamba 的初始化:A ~ U(1, 16),dt ~ logU(0.001, 0.1),dt_bias = softplus⁻¹(dt)。
            # (随手取 dt_bias ~ N(0, 0.5) 会让衰减 α 对门控输入 a 极其敏感,FP8 误差被放大十倍以上)
            dt = np.exp(rng.uniform(np.log(1e-3), np.log(0.1), S.hv))
            w.update({"qkv": g(S.C, S.d), "z": g(S.hv * S.dv, S.d), "a": g(S.hv, S.d), "b": g(S.hv, S.d),
                      "cw": g(S.C, S.conv, std=0.5), "alog": np.log(rng.uniform(1, 16, S.hv)),
                      "dtb": np.log(np.expm1(dt)), "nw": 1 + 0.1 * g(S.dv, std=1), "o": g(S.d, S.hv * S.dv)})
        else:
            w.update({"q": g(S.heads * S.head_dim, S.d), "k": g(S.kvd, S.d), "v": g(S.kvd, S.d),
                      "o": g(S.d, S.heads * S.head_dim)})
        W[l] = w
    return W


def float_forward(S: HybridShape, W, tokens, rec=None, n_layers=None, fq=None):
    """整段序列的 float 前向(GDN 从零状态起按 token 递推;注意力因果),返回 logits。
    fq:{中间量名: 函数},对这些中间量做模拟量化(诊断哪类张量的量化误差最大)。"""
    T = len(tokens)
    pos = np.arange(T, dtype=np.float64)
    causal = np.tril(np.ones((T, T), bool))

    def r(name, v):
        if rec is not None:
            rec[name] = max(rec.get(name, 0.0), float(np.abs(v).max()))
        if fq is not None and name in fq:
            v = fq[name](v)
        return v

    h = r("h0", W["emb"][tokens])
    for l in range(n_layers if n_layers is not None else S.n_layers):
        w = W[l]
        a = r(f"a{l}", _rms(h, w["n1"], S.eps))
        if S.types[l] == "gdn":
            qkv = r(f"qkv{l}", a @ w["qkv"].T)
            xx = np.concatenate([np.zeros((S.conv - 1, S.C)), qkv])
            c = sum(xx[t:t + T] * w["cw"][:, t] for t in range(S.conv))
            c = r(f"qkvc{l}", c / (1 + np.exp(-c)))
            KD = S.hk * S.dk
            q, k, v = c[:, :KD], c[:, KD:2 * KD], c[:, 2 * KD:]
            z = r(f"z{l}", a @ w["z"].T)
            ga, gb = r(f"ga{l}", a @ w["a"].T), r(f"gb{l}", a @ w["b"].T)
            grp = S.hv // S.hk
            St = np.zeros((S.hv, S.dk, S.dv))
            y = np.zeros((T, S.hv * S.dv))
            for n in range(T):
                for hh in range(S.hv):
                    kh = hh // grp
                    kk = k[n, kh * S.dk:(kh + 1) * S.dk]
                    qq = q[n, kh * S.dk:(kh + 1) * S.dk]
                    kk = kk / math.sqrt((kk * kk).sum() + 1e-6)
                    qq = qq / math.sqrt((qq * qq).sum() + 1e-6) / math.sqrt(S.dk)
                    beta = 1 / (1 + math.exp(-gb[n, hh]))
                    alpha = math.exp(-math.exp(w["alog"][hh]) * math.log1p(math.exp(ga[n, hh] + w["dtb"][hh])))
                    St[hh] = alpha * St[hh]
                    St[hh] += np.outer(kk, beta * (v[n, hh * S.dv:(hh + 1) * S.dv] - kk @ St[hh]))
                    o = r(f"o{l}", qq @ St[hh])
                    zz = z[n, hh * S.dv:(hh + 1) * S.dv]
                    y[n, hh * S.dv:(hh + 1) * S.dv] = (o / math.sqrt(r(f"osq{l}", o * o).mean() + S.eps) * w["nw"]
                                                       * zz / (1 + np.exp(-zz)))
            att = r(f"y{l}", y)
        else:
            H, KVH, hd = S.heads, S.kv_heads, S.head_dim
            q0, k0, v = a @ w["q"].T, a @ w["k"].T, r(f"v{l}", a @ w["v"].T)
            q, k = _rope_f(q0, pos, H, hd, S.theta), _rope_f(k0, pos, KVH, hd, S.theta)
            r(f"q{l}", np.concatenate([q0, q]))
            r(f"k{l}", np.concatenate([k0, k]))
            att = np.zeros((T, H * hd))
            for hh in range(H):
                g_ = hh // (H // KVH)
                sc = np.where(causal, q[:, hh * hd:(hh + 1) * hd] @ k[:, g_ * hd:(g_ + 1) * hd].T / math.sqrt(hd), -np.inf)
                p = np.exp(sc - sc.max(-1, keepdims=True))
                att[:, hh * hd:(hh + 1) * hd] = (p / p.sum(-1, keepdims=True)) @ v[:, g_ * hd:(g_ + 1) * hd]
            r(f"att{l}", att)
        h = r(f"hm{l}", h + r(f"o{l}x", att @ w["o"].T))
        m = r(f"m{l}", _rms(h, w["n2"], S.eps))
        g_, u = r(f"g{l}", m @ w["g"].T), r(f"u{l}", m @ w["u"].T)
        sg = r(f"sg{l}", g_ / (1 + np.exp(-g_)))
        gu = r(f"gu{l}", sg * u)
        h = r(f"h{l + 1}", h + r(f"dn{l}", gu @ w["d"].T))
    f = r("f", _rms(h, W["nf"], S.eps))
    return r("logits", f @ W["lm"].T)


def _q8(x):
    s = max(float(np.abs(x).max()), 1e-12) / 127.0
    return np.clip(np.rint(x / s), -127, 127).astype(np.int8), s


@dataclass
class QuantHybrid:
    S: HybridShape
    lmax: int
    weights: dict = field(default_factory=dict)
    act: dict = field(default_factory=dict)
    sc: dict = field(default_factory=dict)        # 各种逐张量 scale
    emb: np.ndarray = None
    act_fmt: str = "e4m3"
    tags: dict = field(default_factory=dict)      # mlir() 生成时记录:中间量名(同 float 前向)-> SSA 名(排查用)

    @property
    def logits_fmt(self):
        return self.act_fmt

    @property
    def n_layers(self):
        return self.S.n_layers

    @property
    def kvd(self):
        return self.S.kvd

    def io(self, n_layers):
        """logits 之后的返回值:GDN 层 = (qkv 新行 -> 短卷积历史, 新状态);注意力层 = (k 行, v 行)。"""
        S, out = self.S, []
        for l in range(n_layers):
            if S.types[l] == "gdn":
                out += [(f"cvL{l}", "conv", (S.conv - 1, S.C), np.int8),
                        (f"ssL{l}", "state", (S.dk, S.hv * S.dv), np.float32)]
            else:
                out += [(f"kcL{l}", "append", (self.lmax, S.kvd), np.int8),
                        (f"vcL{l}", "append", (self.lmax, S.kvd), np.int8)]
        return out

    def weights_for(self, n_layers):
        return {k: v for k, v in self.weights.items()
                if isinstance(v, np.ndarray) and not ("L" in k and int(k.split("L")[-1]) >= n_layers)}

    def step_inputs(self, tokens, positions):
        S = self.S
        x = encode(self.emb[list(tokens)] / self.act["h0"], self.act_fmt)
        cq, sq = rope_tables(positions, S.heads, S.head_dim, S.theta)
        ck, sk = rope_tables(positions, S.kv_heads, S.head_dim, S.theta)
        return {"x": x, "cos": cq, "sin": sq, "cosk": ck, "sink": sk}

    def mlir(self, N: int, n_layers: int | None = None, parents=None) -> str:
        """parents:树式投机解码时每个新 token 的父节点(GDN 的状态、短卷积的窗口都沿父节点走);None = 链式。"""
        S, a, sc = self.S, self.act, self.sc
        pa = f", parents = array<i64: {', '.join(map(str, parents))}>" if parents is not None else ""
        L = S.n_layers if n_layers is None else n_layers
        d, F, Vv, Lm, C = S.d, S.ffn, S.vocab, self.lmax, S.C
        H, KVH, hd, kvd = S.heads, S.kv_heads, S.head_dim, S.kvd
        AT = ACT_TYPE[self.act_fmt][0]
        T = lambda n, e=AT: f"tensor<{N}x{n}x{e}>"            # noqa: E731
        body, cnt = ["  %c0 = arith.constant 0 : i32"], [0]
        args = [f"%x: {T(d)}"]
        if "attn" in S.types[:L]:
            args += [f"%mask: tensor<{N}x{Lm + N}xi8>", f"%cos: {T(H * hd, 'i8')}", f"%sin: {T(H * hd, 'i8')}",
                     f"%cosk: {T(kvd, 'i8')}", f"%sink: {T(kvd, 'i8')}"]

        def fresh(p):
            cnt[0] += 1
            return f"%{p}{cnt[0]}"

        def lin(x, K, wname, Nn):
            e, z, acc, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
            body.extend([
                f"  {e} = tensor.empty() : {T(Nn, 'i32')}",
                f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f"  {acc} = linalg.matmul ins({x}, %w{wname} : {T(K)}, tensor<{K}x{Nn}xi8>) outs({z} : {T(Nn, 'i32')}) -> {T(Nn, 'i32')}",
                f'  {y} = "tsp.requant_pc"({acc}, %s{wname}) : ({T(Nn, "i32")}, tensor<{Nn}xf32>) -> {T(Nn)}'])
            args.extend([f"%w{wname}: tensor<{K}x{Nn}xi8>", f"%s{wname}: tensor<{Nn}xf32>"])
            return y

        def norm(x, wname, s_in, s_out):
            y = fresh("n")
            body.append(f'  {y} = "tsp.rmsnorm"({x}, %{wname}) <{{scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_out:.10e} : f64, eps = {S.eps:.6e} : f64}}> : ({T(d)}, tensor<{d}xi8>) -> {T(d)}')
            args.append(f"%{wname}: tensor<{d}xi8>")
            return y

        def add(x, y, sa, sb):
            z = fresh("r")
            body.append(f'  {z} = "tsp.add"({x}, {y}) <{{scale_a = {sa:.10e} : f64, scale_b = {sb:.10e} : f64}}> '
                        f": ({T(d)}, {T(d)}) -> {T(d)}")
            return z

        def shuffle(x, Nin, lo, hi):
            y = fresh("sl")
            body.append(f'  {y} = "tsp.shuffle"({x}) <{{perm = array<i32: {", ".join(map(str, range(lo, hi)))}>}}> : '
                        f"({T(Nin)}) -> {T(hi - lo)}")
            return y

        h, outs = "%x", []
        for l in range(L):
            P = f"L{l}"
            sh = a[f"h{l}"]
            an = norm(h, f"n1{P}", sh, sh * self.weights[f"n1{P}s"] / a[f"a{l}"])
            tag = lambda k, v: self.tags.__setitem__(k, v[1:]) or v          # noqa: E731
            tag(f"a{l}", an)
            if S.types[l] == "gdn":
                KD, VD = S.hk * S.dk, S.hv * S.dv
                qkv = tag(f"qkv{l}", lin(an, d, f"qkv{P}", C))
                cv = fresh("cv")
                body.append(f'  {cv} = "tsp.conv1d"({qkv}, %cv{P}, %cw{P}) <{{scale_x = {a[f"qkv{l}"]:.10e} : f64, '
                            f'scale_w = {sc[f"cw{P}"]:.10e} : f64, scale_out = {a[f"qkvc{l}"]:.10e} : f64, silu{pa}}}> : '
                            f'({T(C)}, tensor<{S.conv - 1}x{C}x{AT}>, tensor<{S.conv}x{C}xi8>) -> {T(C)}')
                args += [f"%cv{P}: tensor<{S.conv - 1}x{C}x{AT}>", f"%cw{P}: tensor<{S.conv}x{C}xi8>"]
                tag(f"qkvc{l}", cv)
                q, k, v = shuffle(cv, C, 0, KD), shuffle(cv, C, KD, 2 * KD), shuffle(cv, C, 2 * KD, C)
                z, ga, gb = lin(an, d, f"z{P}", VD), lin(an, d, f"a{P}", S.hv), lin(an, d, f"b{P}", S.hv)
                y, st = fresh("y"), fresh("st")
                s = a[f"qkvc{l}"]
                scales = [s, s, s, a[f"ga{l}"], a[f"gb{l}"], a[f"z{l}"], sc[f"nw{P}"], a[f"o{l}"], a[f"y{l}"], S.eps]
                body.append(f'  {y}, {st} = "tsp.gdn"({q}, {k}, {v}, {ga}, {gb}, {z}, %ss{P}, %alog{P}, %dtb{P}, %nw{P}) '
                            f'<{{heads = {S.hv} : i64, kv_heads = {S.hk} : i64, dk = {S.dk} : i64, dv = {S.dv} : i64, '
                            f'scales = array<f64: {", ".join(f"{x:.10e}" for x in scales)}>{pa}}}> : '
                            f'({T(KD)}, {T(KD)}, {T(VD)}, {T(S.hv)}, {T(S.hv)}, {T(VD)}, tensor<{S.dk}x{VD}xf32>, '
                            f'tensor<{S.hv}xf32>, tensor<{S.hv}xf32>, tensor<{S.dv}xi8>) -> ({T(VD)}, tensor<{N * S.dk}x{VD}xf32>)')   # 每个 token 之后的状态
                args += [f"%ss{P}: tensor<{S.dk}x{VD}xf32>", f"%alog{P}: tensor<{S.hv}xf32>",
                         f"%dtb{P}: tensor<{S.hv}xf32>", f"%nw{P}: tensor<{S.dv}xi8>"]
                tag(f"y{l}", y)
                o = lin(y, VD, f"o{P}", d)
                outs += [(qkv, T(C)), (st, f"tensor<{N * S.dk}x{VD}xf32>")]
            else:
                def rope(x, D, c_, s_):
                    y_ = fresh("p")
                    body.append(f'  {y_} = "tsp.rope"({x}, %{c_}, %{s_}) <{{head_dim = {hd} : i64}}> : '
                                f"({T(D)}, {T(D, 'i8')}, {T(D, 'i8')}) -> {T(D)}")
                    return y_
                q = rope(lin(an, d, f"q{P}", H * hd), H * hd, "cos", "sin")
                k = rope(lin(an, d, f"k{P}", kvd), kvd, "cosk", "sink")
                v = lin(an, d, f"v{P}", kvd)
                att = fresh("att")
                cache = f"tensor<{Lm}x{kvd}x{AT}>"
                body.append(f'  {att} = "tsp.attention"({q}, %kc{P}, %vc{P}, {k}, {v}, %mask) <{{heads = {H} : i64, '
                            f'kv_heads = {KVH} : i64, head_dim = {hd} : i64, '
                            f'scale_qk = {a[f"q{l}"] * a[f"k{l}"] / math.sqrt(hd):.10e} : f64, '
                            f'scale_out = {a[f"v{l}"] / (127.0 * a[f"att{l}"]):.10e} : f64}}> : '
                            f'({T(H * hd)}, {cache}, {cache}, {T(kvd)}, {T(kvd)}, tensor<{N}x{Lm + N}xi8>) -> {T(H * hd)}')
                args += [f"%kc{P}: {cache}", f"%vc{P}: {cache}"]
                o = lin(att, H * hd, f"o{P}", d)
                outs += [(k, T(kvd)), (v, T(kvd))]
            h = add(h, o, sh / a[f"hm{l}"], a[f"o{l}x"] / a[f"hm{l}"])
            m = norm(h, f"n2{P}", a[f"hm{l}"], a[f"hm{l}"] * self.weights[f"n2{P}s"] / a[f"m{l}"])
            g, u = lin(m, d, f"g{P}", F), lin(m, d, f"u{P}", F)
            silu = make_lut(lambda t: t / (1 + np.exp(-t)), a[f"g{l}"], a[f"sg{l}"], self.act_fmt, self.act_fmt)
            sg, gu = fresh("sg"), fresh("gu")
            body.append(f'  {sg} = "tsp.lut"({g}) <{{table = array<i8: {", ".join(map(str, silu))}>}}> : ({T(F)}) -> {T(F)}')
            body.append(f'  {gu} = "tsp.mul"({sg}, {u}) <{{scale = {a[f"sg{l}"] * a[f"u{l}"] / a[f"gu{l}"]:.10e} : f64}}> '
                        f": ({T(F)}, {T(F)}) -> {T(F)}")
            h = add(h, lin(gu, F, f"d{P}", d), a[f"hm{l}"] / a[f"h{l + 1}"], a[f"dn{l}"] / a[f"h{l + 1}"])
        sl = a[f"h{L}"]
        f = norm(h, "nf", sl, sl * self.weights["nfs"] / a["f"])
        logits = lin(f, d, "lm", Vv)
        rets = [(logits, T(Vv))] + outs
        body.append(f"  func.return {', '.join(r for r, _ in rets)} : {', '.join(t for _, t in rets)}")
        return (f"func.func @hybrid({', '.join(args)}) -> ({', '.join(t for _, t in rets)}) {{\n"
                + "\n".join(body) + "\n}\n")


def quantize(S: HybridShape, W, calib_tokens, lmax=32, act_fmt="e4m3") -> QuantHybrid:
    rec = {}
    float_forward(S, W, calib_tokens, rec)
    qmax = ACT_TYPE[act_fmt][1]
    act = {k: max(v, 1e-6) / qmax for k, v in rec.items()}
    qm = QuantHybrid(S, lmax, act=act, emb=W["emb"], act_fmt=act_fmt)
    w, qs = qm.weights, {}
    io = {}
    for l, ty in enumerate(S.types):
        P, wl = f"L{l}", W[l]
        mats = {"g": wl["g"], "u": wl["u"], "d": wl["d"], "o": wl["o"]}
        io.update({f"g{P}": (f"m{l}", f"g{l}"), f"u{P}": (f"m{l}", f"u{l}"), f"d{P}": (f"gu{l}", f"dn{l}")})
        if ty == "gdn":
            mats.update({"qkv": wl["qkv"], "z": wl["z"], "a": wl["a"], "b": wl["b"]})
            io.update({f"qkv{P}": (f"a{l}", f"qkv{l}"), f"z{P}": (f"a{l}", f"z{l}"), f"a{P}": (f"a{l}", f"ga{l}"),
                       f"b{P}": (f"a{l}", f"gb{l}"), f"o{P}": (f"y{l}", f"o{l}x")})
            w[f"cw{P}"], qm.sc[f"cw{P}"] = _q8(wl["cw"].T)                 # [K, C]
            w[f"nw{P}"], qm.sc[f"nw{P}"] = _q8(wl["nw"])
            w[f"alog{P}"] = wl["alog"].astype(np.float32)
            w[f"dtb{P}"] = wl["dtb"].astype(np.float32)
        else:
            mats.update({"q": wl["q"], "k": wl["k"], "v": wl["v"]})
            io.update({f"q{P}": (f"a{l}", f"q{l}"), f"k{P}": (f"a{l}", f"k{l}"), f"v{P}": (f"a{l}", f"v{l}"),
                       f"o{P}": (f"att{l}", f"o{l}x")})
        for key, m in mats.items():
            w[f"w{key}{P}"], qs[f"{key}{P}"] = _qw(m)
        for nk in ("n1", "n2"):
            w[f"{nk}{P}"], w[f"{nk}{P}s"] = _q8(wl[nk])
    w["nf"], w["nfs"] = _q8(W["nf"])
    w["wlm"], qs["lm"] = _qw(W["lm"])
    io["lm"] = ("f", "logits")
    for key, (si, so) in io.items():
        w[f"s{key}"] = (act[si] * qs[key] / act[so]).astype(np.float32)
    return qm
