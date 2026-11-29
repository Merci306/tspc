"""DeepSeek 系注意力(MLA)的缩小版模型:随机权重 -> float 前向 -> FP8 量化 -> tsp MLIR,在模拟芯片上真跑。

MLA(DeepSeek V2 / V3 / V3.2 的注意力;V4 在它基础上再压缩 KV):
  q 路径:x -> W_DQ(降到 q_lora 维)-> RMSNorm -> W_UQ -> 每个 head [q_nope | q_pe],q_pe 做 RoPE
  kv 路径:x -> W_DKV -> [c_kv | k_pe]:c_kv 是 kv_lora 维潜向量(再 RMSNorm),k_pe 所有 head 共享(做 RoPE)
  标准形式:k_nope_h = c_kv·W_UK_hᵀ,v_h = c_kv·W_UV_hᵀ,逐 head 做注意力
decode 用吸收形式(芯片上跑的就是它;float 前向里两种形式互相校验):
  q_lat_h = q_nope_h·W_UK_h(每个 head 一块 -> 块对角矩阵),q_h = [q_lat_h | q_pe_h]
  KV cache 每个位置只存一行潜向量 [c_kv | k_pe](kv_lora + rope 维,所有 head 共享)-> 多查询注意力(MQA)
  o_lat_h = Σ p·[c_kv | k_pe];o_h = o_lat_h·W_UV_hᵀ(块对角,k_pe 那几维的权重为 0)
FFN 用 dense SwiGLU(DeepSeek 前几层就是 dense;MoE 层的路由在 tsp.moe_ffn 里单独验证过)。
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .frontend_hf import ACT_TYPE, _qw, _rms, _rope_f
from .numerics import encode, make_lut, rope_tables


@dataclass
class MLAShape:
    n_layers: int = 2
    d: int = 320
    heads: int = 4
    q_lora: int = 192
    kv_lora: int = 384
    nope: int = 64
    rope: int = 64
    vh: int = 64
    ffn: int = 640
    vocab: int = 640
    eps: float = 1e-6
    theta: float = 10000.0

    @property
    def lat(self):                      # KV cache 每个位置的维数(所有 head 共享)
        return self.kv_lora + self.rope

    @property
    def kvd(self):
        return self.lat


def random_weights(S: MLAShape, seed=0):
    """HF 布局([out, in])的随机 float 权重。"""
    rng = np.random.default_rng(seed)

    def g(*s, std=None):
        return (rng.normal(0, std or 1 / math.sqrt(s[-1]), s)).astype(np.float64)
    H = S.heads
    W = {"emb": g(S.vocab, S.d, std=1.0), "nf": 1 + 0.1 * g(S.d, std=1), "lm": g(S.vocab, S.d)}
    for l in range(S.n_layers):
        W[l] = {"n1": 1 + 0.1 * g(S.d, std=1), "dq": g(S.q_lora, S.d), "nq": 1 + 0.1 * g(S.q_lora, std=1),
                "uq": g(H * (S.nope + S.rope), S.q_lora), "dkv": g(S.lat, S.d), "nkv": 1 + 0.1 * g(S.kv_lora, std=1),
                "ukv": g(H * (S.nope + S.vh), S.kv_lora), "o": g(S.d, H * S.vh), "n2": 1 + 0.1 * g(S.d, std=1),
                "g": g(S.ffn, S.d), "u": g(S.ffn, S.d), "d": g(S.d, S.ffn)}
    return W


def _split_ukv(S, w):
    u = w["ukv"].reshape(S.heads, S.nope + S.vh, S.kv_lora)
    return u[:, :S.nope, :], u[:, S.nope:, :]          # W_UK [H, nope, kl], W_UV [H, vh, kl]


def float_forward(S: MLAShape, W, tokens, rec=None, n_layers=None, check_absorb=True):
    """整段序列的 float 前向(因果),返回 logits。注意力按标准形式计算;check_absorb 时同时按吸收形式算一遍并比对。"""
    T, H, kl, nope, rp = len(tokens), S.heads, S.kv_lora, S.nope, S.rope
    pos = np.arange(T, dtype=np.float64)
    causal = np.tril(np.ones((T, T), bool))
    scale = 1 / math.sqrt(nope + rp)

    def r(name, v):
        if rec is not None:
            rec[name] = max(rec.get(name, 0.0), float(np.abs(v).max()))
        return v

    def softmax_rows(sc):
        sc = np.where(causal, sc, -np.inf)
        p = np.exp(sc - sc.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    h = r("h0", W["emb"][tokens])
    for l in range(n_layers if n_layers is not None else S.n_layers):
        w = W[l]
        a = r(f"a{l}", _rms(h, w["n1"], S.eps))
        cq0 = r(f"cq0{l}", a @ w["dq"].T)
        cq = r(f"cq{l}", _rms(cq0, w["nq"], S.eps))
        q = (cq @ w["uq"].T).reshape(T, H, nope + rp)
        qn, qp0 = r(f"qn{l}", q[..., :nope]), q[..., nope:]
        qp = _rope_f(qp0.reshape(T, H * rp), pos, H, rp, S.theta).reshape(T, H, rp)
        kv0 = a @ w["dkv"].T
        ckv0, kp0 = r(f"ckv0{l}", kv0[:, :kl]), kv0[:, kl:]
        ckv = _rms(ckv0, w["nkv"], S.eps)
        kp = _rope_f(kp0, pos, 1, rp, S.theta)
        Wuk, Wuv = _split_ukv(S, w)
        att = np.zeros((T, H, S.vh))
        for hh in range(H):                                       # 标准形式
            kf = np.concatenate([ckv @ Wuk[hh].T, kp], 1)
            qf = np.concatenate([qn[:, hh], qp[:, hh]], 1)
            att[:, hh] = softmax_rows(qf @ kf.T * scale) @ (ckv @ Wuv[hh].T)
        # 吸收形式(芯片上的计算顺序):记录 q_lat / 潜向量 / o_lat 的范围用于量化
        qlat = np.einsum("thn,hnk->thk", qn, Wuk)
        lat = np.concatenate([ckv, kp], 1)
        qa = np.concatenate([qlat, qp], 2)
        r(f"q{l}", np.concatenate([qa.ravel(), qp0.ravel()]))
        r(f"lat{l}", np.concatenate([lat.ravel(), kp0.ravel()]))
        olat = np.stack([softmax_rows(qa[:, hh] @ lat.T * scale) @ lat for hh in range(H)], 1)
        r(f"olat{l}", olat)
        if check_absorb:
            att2 = np.einsum("thk,hvk->thv", olat[..., :kl], Wuv)
            assert np.allclose(att, att2, atol=1e-9 * max(1.0, np.abs(att).max())), "MLA 吸收形式与标准形式不一致"
        r(f"att{l}", att)
        o = r(f"o{l}", att.reshape(T, H * S.vh) @ w["o"].T)
        h = r(f"hm{l}", h + o)
        m = r(f"m{l}", _rms(h, w["n2"], S.eps))
        g_, u = r(f"g{l}", m @ w["g"].T), r(f"u{l}", m @ w["u"].T)
        sg = r(f"sg{l}", g_ / (1 + np.exp(-g_)))
        gu = r(f"gu{l}", sg * u)
        h = r(f"h{l + 1}", h + r(f"dn{l}", gu @ w["d"].T))
    f = r("f", _rms(h, W["nf"], S.eps))
    return r("logits", f @ W["lm"].T)


@dataclass
class QuantMLA:
    """接口与 frontend_hf.QuantLlama / specrun.LM 一致;KV cache 每层只有一个(潜向量),caches = ("kc",)。"""
    S: MLAShape
    lmax: int
    weights: dict = field(default_factory=dict)
    act: dict = field(default_factory=dict)
    emb: np.ndarray = None
    act_fmt: str = "e4m3"
    caches = ("kc",)

    @property
    def logits_fmt(self):
        return self.act_fmt

    @property
    def n_layers(self):
        return self.S.n_layers

    @property
    def kvd(self):
        return self.S.kvd

    def weights_for(self, n_layers):
        keep = {}
        for k, v in self.weights.items():
            if not isinstance(v, np.ndarray):
                continue
            if "L" in k and int(k.split("L")[-1]) >= n_layers:
                continue
            keep[k] = v
        return keep

    def step_inputs(self, tokens, positions):
        S = self.S
        x = encode(self.emb[list(tokens)] / self.act["h0"], self.act_fmt)
        cq, sq = rope_tables(positions, S.heads, S.rope, S.theta)
        ck, sk = rope_tables(positions, 1, S.rope, S.theta)
        return {"x": x, "cos": cq, "sin": sq, "cosk": ck, "sink": sk}

    def mlir(self, N: int, n_layers: int | None = None) -> str:
        S, a = self.S, self.act
        L = S.n_layers if n_layers is None else n_layers
        d, H, kl, rp, nope, vh, F, Vv, Lm, LAT = (S.d, S.heads, S.kv_lora, S.rope, S.nope, S.vh, S.ffn, S.vocab,
                                                  self.lmax, S.lat)
        AT = ACT_TYPE[self.act_fmt][0]
        T = lambda n, e=AT: f"tensor<{N}x{n}x{e}>"            # noqa: E731
        body, cnt = ["  %c0 = arith.constant 0 : i32"], [0]
        args = [f"%x: {T(d)}", f"%mask: tensor<{N}x{Lm + N}xi8>", f"%cos: {T(H * rp, 'i8')}", f"%sin: {T(H * rp, 'i8')}",
                f"%cosk: {T(rp, 'i8')}", f"%sink: {T(rp, 'i8')}"]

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

        def norm(x, D, wname, s_in, s_out):
            y = fresh("n")
            body.append(f'  {y} = "tsp.rmsnorm"({x}, %{wname}) <{{scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_out:.10e} : f64, eps = {S.eps:.6e} : f64}}> : ({T(D)}, tensor<{D}xi8>) -> {T(D)}')
            args.append(f"%{wname}: tensor<{D}xi8>")
            return y

        def add(x, y, sa, sb):
            z = fresh("r")
            body.append(f'  {z} = "tsp.add"({x}, {y}) <{{scale_a = {sa:.10e} : f64, scale_b = {sb:.10e} : f64}}> '
                        f": ({T(d)}, {T(d)}) -> {T(d)}")
            return z

        def rope(x, D, c, s):
            y = fresh("p")
            body.append(f'  {y} = "tsp.rope"({x}, %{c}, %{s}) <{{head_dim = {rp} : i64}}> : '
                        f"({T(D)}, {T(D, 'i8')}, {T(D, 'i8')}) -> {T(D)}")
            return y

        def shuffle(ins, perm, Nn):
            y = fresh("sh")
            body.append(f'  {y} = "tsp.shuffle"({", ".join(v for v, _ in ins)}) <{{perm = array<i32: '
                        f'{", ".join(map(str, perm))}>}}> : ({", ".join(T(n) for _, n in ins)}) -> {T(Nn)}')
            return y

        # q 每个 head = [q_lat | q_pe];潜向量一行 = [c_kv | k_pe]
        qperm = [h * kl + j if j < kl else H * kl + h * rp + (j - kl) for h in range(H) for j in range(LAT)]
        h, outs = "%x", []
        for l in range(L):
            P = f"L{l}"
            sh, sa_ = a[f"h{l}"], a[f"a{l}"]
            an = norm(h, d, f"n1{P}", sh, sh * self.weights[f"n1{P}s"] / sa_)
            cq0 = lin(an, d, f"dq{P}", S.q_lora)
            cq = norm(cq0, S.q_lora, f"nq{P}", a[f"cq0{l}"], a[f"cq0{l}"] * self.weights[f"nq{P}s"] / a[f"cq{l}"])
            qn = lin(cq, S.q_lora, f"uqn{P}", H * nope)
            qp = rope(lin(cq, S.q_lora, f"uqr{P}", H * rp), H * rp, "cos", "sin")
            qlat = lin(qn, H * nope, f"uk{P}", H * kl)
            q = shuffle([(qlat, H * kl), (qp, H * rp)], qperm, H * LAT)
            ckv0 = lin(an, d, f"dkv{P}", kl)
            ckv = norm(ckv0, kl, f"nkv{P}", a[f"ckv0{l}"], a[f"ckv0{l}"] * self.weights[f"nkv{P}s"] / a[f"lat{l}"])
            kp = rope(lin(an, d, f"kr{P}", rp), rp, "cosk", "sink")
            lat = shuffle([(ckv, kl), (kp, rp)], list(range(LAT)), LAT)
            att = fresh("att")
            cache = f"tensor<{Lm}x{LAT}x{AT}>"
            body.append(f'  {att} = "tsp.attention"({q}, %kc{P}, %kc{P}, {lat}, {lat}, %mask) <{{heads = {H} : i64, '
                        f'kv_heads = 1 : i64, head_dim = {LAT} : i64, '
                        f'scale_qk = {a[f"q{l}"] * a[f"lat{l}"] / math.sqrt(nope + rp):.10e} : f64, '
                        f'scale_out = {a[f"lat{l}"] / (127.0 * a[f"olat{l}"]):.10e} : f64}}> : '
                        f'({T(H * LAT)}, {cache}, {cache}, {T(LAT)}, {T(LAT)}, tensor<{N}x{Lm + N}xi8>) -> {T(H * LAT)}')
            args.append(f"%kc{P}: {cache}")
            ov = lin(att, H * LAT, f"uv{P}", H * vh)
            o = lin(ov, H * vh, f"o{P}", d)
            h = add(h, o, sh / a[f"hm{l}"], a[f"o{l}"] / a[f"hm{l}"])
            m = norm(h, d, f"n2{P}", a[f"hm{l}"], a[f"hm{l}"] * self.weights[f"n2{P}s"] / a[f"m{l}"])
            g, u = lin(m, d, f"g{P}", F), lin(m, d, f"u{P}", F)
            silu = make_lut(lambda t: t / (1 + np.exp(-t)), a[f"g{l}"], a[f"sg{l}"], self.act_fmt, self.act_fmt)
            sg, gu = fresh("sg"), fresh("gu")
            body.append(f'  {sg} = "tsp.lut"({g}) <{{table = array<i8: {", ".join(map(str, silu))}>}}> : ({T(F)}) -> {T(F)}')
            body.append(f'  {gu} = "tsp.mul"({sg}, {u}) <{{scale = {a[f"sg{l}"] * a[f"u{l}"] / a[f"gu{l}"]:.10e} : f64}}> '
                        f": ({T(F)}, {T(F)}) -> {T(F)}")
            dn = lin(gu, F, f"d{P}", d)
            h = add(h, dn, a[f"hm{l}"] / a[f"h{l + 1}"], a[f"dn{l}"] / a[f"h{l + 1}"])
            outs.append((lat, LAT))
        sl = a[f"h{L}"]
        f = norm(h, d, "nf", sl, sl * self.weights["nfs"] / a["f"])
        logits = lin(f, d, "lm", Vv)
        rets = [(logits, Vv)] + outs
        body.append(f"  func.return {', '.join(r for r, _ in rets)} : {', '.join(T(n) for _, n in rets)}")
        return (f"func.func @mla({', '.join(args)}) -> ({', '.join(T(n) for _, n in rets)}) {{\n"
                + "\n".join(body) + "\n}\n")


def quantize(S: MLAShape, W, calib_tokens, lmax=64, act_fmt="e4m3") -> QuantMLA:
    rec = {}
    float_forward(S, W, calib_tokens, rec)
    qmax = ACT_TYPE[act_fmt][1]
    act = {k: max(v, 1e-6) / qmax for k, v in rec.items()}
    qm = QuantMLA(S, lmax, act=act, emb=W["emb"], act_fmt=act_fmt)
    w, qs = qm.weights, {}
    H, kl, nope, rp, vh = S.heads, S.kv_lora, S.nope, S.rope, S.vh
    for l in range(S.n_layers):
        P, wl = f"L{l}", W[l]
        Wuk, Wuv = _split_ukv(S, wl)
        uq = wl["uq"].reshape(H, nope + rp, S.q_lora)
        bk = np.zeros((H * nope, H * kl))                     # 块对角:q_lat_h = q_nope_h · W_UK_h
        bv = np.zeros((H * S.lat, H * vh))                    # 块对角:o_h = o_lat_h[:kl] · W_UV_hᵀ,k_pe 那几维为 0
        for h in range(H):
            bk[h * nope:(h + 1) * nope, h * kl:(h + 1) * kl] = Wuk[h]
            bv[h * S.lat:h * S.lat + kl, h * vh:(h + 1) * vh] = Wuv[h].T
        mats = {"dq": wl["dq"], "uqn": uq[:, :nope].reshape(H * nope, S.q_lora),
                "uqr": uq[:, nope:].reshape(H * rp, S.q_lora), "uk": bk.T, "dkv": wl["dkv"][:kl], "kr": wl["dkv"][kl:],
                "uv": bv.T, "o": wl["o"], "g": wl["g"], "u": wl["u"], "d": wl["d"]}
        for key, m in mats.items():
            w[f"w{key}{P}"], qs[f"{key}{P}"] = _qw(m)
        for nk in ("n1", "nq", "nkv", "n2"):
            s = float(np.abs(wl[nk]).max()) / 127.0
            w[f"{nk}{P}"] = np.clip(np.rint(wl[nk] / s), -127, 127).astype(np.int8)
            w[f"{nk}{P}s"] = s
        io = {"dq": (f"a{l}", f"cq0{l}"), "uqn": (f"cq{l}", f"qn{l}"), "uqr": (f"cq{l}", f"q{l}"),
              "uk": (f"qn{l}", f"q{l}"), "dkv": (f"a{l}", f"ckv0{l}"), "kr": (f"a{l}", f"lat{l}"),
              "uv": (f"olat{l}", f"att{l}"), "o": (f"att{l}", f"o{l}"), "g": (f"m{l}", f"g{l}"),
              "u": (f"m{l}", f"u{l}"), "d": (f"gu{l}", f"dn{l}")}
        for key, (si, so) in io.items():
            w[f"s{key}{P}"] = (act[si] * qs[f"{key}{P}"] / act[so]).astype(np.float32)
    s = float(np.abs(W["nf"]).max()) / 127.0
    w["nf"], w["nfs"] = np.clip(np.rint(W["nf"] / s), -127, 127).astype(np.int8), s
    w["wlm"], qs["lm"] = _qw(W["lm"])
    w["slm"] = (act["f"] * qs["lm"] / act["logits"]).astype(np.float32)
    return qm
