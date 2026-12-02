"""DeepSeek V4.1 的 Engram(n-gram 条件记忆)上模拟芯片。

结构按 DeepSeek 公开的 Engram 参考实现(github.com/deepseek-ai/Engram,engram_demo_v1.py)的语义自己实现。
V4.1-Flash 的 config 只给了超参数(engram_*),但有两处可以逐位核对:各表的行数与参考实现的素数取法相同
(tests/test_engram.py),用 V4.1-Flash 的 tokenizer.json 按参考实现压缩词表正好得到 config 里的 99092
(compress_lookup)。所以 host 端流程与参考实现相同;只有乘数的随机种子未公开(只影响取哪几行,不影响代价)。

host 端(numpy,NgramHash):
    词表压缩(多对一查表;V4.1:129280 -> 99092)
    -> 每个位置的后缀 n-gram(n = 2..N;序列开头不够的用 pad 补)
    -> 每个 n、每个头一个哈希:mix = ⊕_j tok[t-j]·mult[j](int64 乘法 + 异或),行号 = mix mod p(各不相同的素数)
    -> 从该层的大表取 (N-1)·heads 行、每行 hd 维(FP8),拼成 e [E = (N-1)·heads·hd]
芯片上(一个程序;M = hyper-connection 路数,残差流有 M 份):
    v = e·W_V                                          所有分支共享
    对每个分支 m:
        k = e·W_K[m];  kn = RMSNorm(k)·wk[m];  hn = RMSNorm(h_m)·wh[m]
        u = σ(sgn(s)·√|s|)·v,s = kn·hn / √d               tsp.engram_gate
        c = SiLU(conv1d(RMSNorm(u)·wc[m]))                深度卷积,核 K = 4,膨胀 = N(最大 n-gram)
        h_m ← h_m + (u + c)
短卷积的历史(之前 (K-1)·N 个位置的 RMSNorm(u))由 host 保存,同 Gated DeltaNet 的短卷积。
查表地址只取决于输入 token:host 在 token 确定后即可取数,与前面各层的计算重叠(见 zoo.py 的预取窗口)。
"""
from dataclasses import dataclass, field

import numpy as np

from . import numerics as nm
from .driver import compile_mlir, reference_all, run
from .target import Target

PRIME_1 = 10007          # 参考实现:第 l 层乘数的随机种子 = seed + PRIME_1·l
FP8_MAX = 448.0


# ======================= host:词表压缩 + n-gram 哈希 =======================
def compress_lookup(tokenizer_json: str) -> np.ndarray:
    """参考实现的词表压缩:每个 token 单独解码,NFKC → NFD → 去重音 → 小写 → 空白合并成一个空格 → 去首尾空白
    (单独一个空格保留),归一化后相同的 token 合并;解码出半个 UTF-8 字符(含 U+FFFD)的按原 token 字符串算。
    V4.1-Flash 的 tokenizer.json 得到 129280 -> 99092,与 config 的 engram_compressed_vocab_size 相同。
    需要 tokenizers 库;tokenizer.json 只当数据读。"""
    from tokenizers import Regex, Tokenizer, normalizers
    sent = ""
    nz = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
                               normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sent),
                               normalizers.Strip(), normalizers.Replace(sent, " ")])
    tok = Tokenizer.from_file(tokenizer_json)
    n = tok.get_vocab_size(with_added_tokens=True)
    key2new, lut = {}, np.zeros(n, np.int64)
    for i in range(n):
        text = tok.decode([i], skip_special_tokens=False)
        if "�" in text:
            key = tok.id_to_token(i)
        else:
            key = nz.normalize_str(text) or text
        lut[i] = key2new.setdefault(key, len(key2new))
    return lut



def _isprime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def table_primes(layer_ids, max_n: int, heads: int, vocab_size) -> dict:
    """各层、各 n(2..max_n)、各头的表行数。参考实现:每个 n 从 vocab_size 往上依次取素数,
    所有层、所有 n 共用一个“已用”集合(所以各表大小互不相同)。返回 {层: [[每个头的素数] 每个 n]}。"""
    sizes = list(vocab_size) if isinstance(vocab_size, (list, tuple)) else [vocab_size] * (max_n - 1)
    seen, out = set(), {}
    for l in layer_ids:
        per = []
        for n in range(max_n - 1):
            cur, ps = sizes[n] - 1, []
            for _ in range(heads):
                c = cur + 1
                while c in seen or not _isprime(c):
                    c += 1
                seen.add(c)
                ps.append(c)
                cur = c
            per.append(ps)
        out[l] = per
    return out


@dataclass
class NgramHash:
    """token -> 每层 (max_n-1)·heads 个表行号(已加各头的偏移,指向该层的一张大表)。
    lookup:原词表 id -> 压缩后的 id(多对一)。"""
    layer_ids: tuple
    max_n: int
    heads: int
    vocab_size: object                 # 每个 n 的表大小起点(int 或每个 n 一个)
    lookup: np.ndarray
    pad_id: int = 2
    seed: int = 0

    def __post_init__(self):
        self.lookup = np.asarray(self.lookup, np.int64)
        self.comp_vocab = int(self.lookup.max()) + 1
        self.primes = table_primes(self.layer_ids, self.max_n, self.heads, self.vocab_size)
        lim = np.iinfo(np.int64).max // self.comp_vocab      # 乘数上界:token·乘数不溢出 int64
        self.mult, self.offsets = {}, {}
        for l in self.layer_ids:
            r = np.random.default_rng(self.seed + PRIME_1 * l).integers(0, max(1, lim // 2), size=self.max_n,
                                                                        dtype=np.int64)
            self.mult[l] = r * 2 + 1                         # 奇数
            ps = [p for row in self.primes[l] for p in row]
            self.offsets[l] = np.concatenate([[0], np.cumsum(ps)[:-1]]).astype(np.int64)

    def rows(self, l) -> int:
        """第 l 层大表的总行数(= config 里的 engram_num_embeddings)。"""
        return int(sum(p for row in self.primes[l] for p in row))

    def hash(self, tokens, l, start: int = 0) -> np.ndarray:
        """tokens:原词表 id 序列(从序列开头,或至少含所求位置之前 max_n-1 个);
        返回第 start 个位置起每个位置的表行号 [T - start, (max_n-1)·heads],按 (n, 头) 排列。"""
        x = self.lookup[np.asarray(tokens, np.int64)]
        pad = self.lookup[self.pad_id]
        T = len(x)
        sh = [x] + [np.concatenate([np.full(k, pad, np.int64), x[:max(0, T - k)]])[:T] for k in range(1, self.max_n)]
        m, cols = self.mult[l], []
        for n in range(2, self.max_n + 1):
            mix = sh[0] * m[0]
            for k in range(1, n):
                mix = np.bitwise_xor(mix, sh[k] * m[k])
            for p in self.primes[l][n - 2]:
                cols.append(mix % p)
        return (np.stack(cols, 1) + self.offsets[l][None, :])[start:]


# ======================= 形状与 float 参考 =======================
@dataclass(frozen=True)
class EngramShape:
    d: int = 320              # 隐藏维度(V4.1:5120)
    M: int = 2                # hyper-connection 路数(V4.1:4)
    max_n: int = 3            # 最大 n-gram(V4.1:4)
    heads: int = 2            # 每个 n 的哈希头数(V4.1:8)
    hd: int = 64              # 每个头取出的维度(V4.1:256)
    K: int = 4                # 短卷积核
    eps: float = 1e-6

    @property
    def E(self):              # 拼起来的 e 的维度(V4.1:3·8·256 = 6144)
        return (self.max_n - 1) * self.heads * self.hd

    @property
    def dil(self):            # 短卷积的膨胀 = 最大 n-gram
        return self.max_n

    @property
    def hist(self):           # 短卷积要保存的历史行数
        return (self.K - 1) * self.dil


V41 = EngramShape(d=5120, M=4, max_n=4, heads=8, hd=256)


def v41_hash(lookup=None) -> NgramHash:
    """V4.1-Flash 的哈希配置(config:engram_layer_ids、engram_max_ngram_size、engram_n_heads、engram_vocab_size)。
    lookup 缺省时用恒等映射截到 99092(真实的压缩表要由 tokenizer 归一化得到)。"""
    lookup = np.arange(129280) % 99092 if lookup is None else lookup
    return NgramHash((1, 14), 4, 8, 16_000_000, lookup, pad_id=2)


def random_weights(S: EngramShape, rows: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    E, d, M = S.E, S.d, S.M
    return {"table": rng.normal(0, 1, (rows, S.hd)).astype(np.float32),
            "wv": rng.normal(0, 1 / np.sqrt(E), (E, d)),
            "wk": [rng.normal(0, 1 / np.sqrt(E), (E, d)) for _ in range(M)],
            "nk": [1 + 0.2 * rng.normal(size=d) for _ in range(M)],
            "nh": [1 + 0.2 * rng.normal(size=d) for _ in range(M)],
            "nc": [1 + 0.2 * rng.normal(size=d) for _ in range(M)],
            "cw": [rng.normal(0, 0.5, (S.K, d)) for _ in range(M)]}


def _rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def engram_float(S: EngramShape, W, e, h, rec: dict | None = None):
    """float64 参考,整段序列一次算完(卷积开头补 0)。e [T, E];h [M, T, d]。返回 [M, T, d]。"""
    e = np.asarray(e, np.float64)
    v = e @ W["wv"]
    out = []
    for m in range(S.M):
        hm = np.asarray(h[m], np.float64)
        k = e @ W["wk"][m]
        kn, hn = _rms(k, S.eps) * W["nk"][m], _rms(hm, S.eps) * W["nh"][m]
        s = (kn * hn).sum(-1) / np.sqrt(S.d)
        g = 1 / (1 + np.exp(-np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6))))
        u = g[:, None] * v
        un = _rms(u, S.eps) * W["nc"][m]
        T = len(e)
        pad = np.concatenate([np.zeros((S.hist, S.d)), un])
        c = sum(W["cw"][m][j] * pad[j * S.dil:j * S.dil + T] for j in range(S.K))
        c = c / (1 + np.exp(-c))
        o = u + c
        out.append(hm + o)
        if rec is not None:
            for name, val in (("k", k), ("kn", kn), ("hn", hn), ("u", u), ("un", un), ("c", c), ("o", o),
                              ("h", hm), ("ho", hm + o)):
                rec.setdefault(f"{name}{m}", []).append(np.abs(val).max())
            rec.setdefault("v", []).append(np.abs(v).max())
    return np.stack(out)


# ======================= 量化 + MLIR =======================
def _q_cols(W):
    """逐列 int8:返回 (码字, 每列 scale)。"""
    qs = np.maximum(np.abs(W).max(0), 1e-12) / 127
    return np.clip(np.rint(W / qs), -127, 127).astype(np.int8), qs


def _q_vec(w):
    s = max(float(np.abs(w).max()), 1e-12) / 127
    return np.clip(np.rint(np.asarray(w) / s), -127, 127).astype(np.int8), s


@dataclass
class QuantEngram:
    S: EngramShape
    act: dict = field(default_factory=dict)        # 激活 scale(实数 = 码字 · scale)
    w: dict = field(default_factory=dict)          # 程序的权重参数(int8 码字 / float32 逐通道 scale)
    ws: dict = field(default_factory=dict)         # 逐张量权重 scale(norm、卷积)
    resid_fmt: str = "act"                         # 残差流:"act"(FP8)或 "bf16"(16 位,双 E4M3)

    @property
    def rfmt(self):
        return "e4m3x2" if self.resid_fmt == "bf16" else "e4m3"

    def mlir(self, N: int) -> str:
        S, a, ws = self.S, self.act, self.ws
        d, E, M, K, Hn = S.d, S.E, S.M, S.K, S.hist
        T = lambda n, e="f8E4M3FN", rows=N: f"tensor<{rows}x{n}x{e}>"      # noqa: E731
        RT = "bf16" if self.resid_fmt == "bf16" else "f8E4M3FN"
        args = [f"%e: {T(E)}"] + [f"%h{m}: {T(d, RT)}" for m in range(M)]
        body = ["  %c0 = arith.constant 0 : i32"]

        def lin(x, wname, out):
            args.extend([f"%w{wname}: tensor<{E}x{d}xi8>", f"%s{wname}: tensor<{d}xf32>"])
            body.extend([f"  %e{out} = tensor.empty() : {T(d, 'i32')}",
                         f"  %z{out} = linalg.fill ins(%c0 : i32) outs(%e{out} : {T(d, 'i32')}) -> {T(d, 'i32')}",
                         f"  %a{out} = linalg.matmul ins({x}, %w{wname} : {T(E)}, tensor<{E}x{d}xi8>) "
                         f"outs(%z{out} : {T(d, 'i32')}) -> {T(d, 'i32')}",
                         f'  %{out} = "tsp.requant_pc"(%a{out}, %s{wname}) : ({T(d, "i32")}, tensor<{d}xf32>) -> {T(d)}'])
            return f"%{out}"

        def norm(x, xt, wname, s_in, s_out, out):
            args.append(f"%{wname}: tensor<{d}xi8>")
            body.append(f'  %{out} = "tsp.rmsnorm"({x}, %{wname}) <{{scale_in = {s_in:.10e} : f64, '
                        f'scale_out = {s_out:.10e} : f64, eps = {S.eps:.6e} : f64}}> : ({xt}, tensor<{d}xi8>) -> {T(d)}')
            return f"%{out}"

        def add(x, xt, y, sa, sb, out, ot):
            body.append(f'  %{out} = "tsp.add"({x}, {y}) <{{scale_a = {sa:.10e} : f64, scale_b = {sb:.10e} : f64}}> '
                        f": ({xt}, {T(d)}) -> {ot}")
            return f"%{out}"

        v = lin("%e", "v", "v")
        hout, unout = [], []
        for m in range(M):
            k = lin("%e", f"k{m}", f"k{m}")
            kn = norm(k, T(d), f"nk{m}", a[f"k{m}"], a[f"k{m}"] * ws[f"nk{m}"] / a[f"kn{m}"], f"kn{m}")
            hn = norm(f"%h{m}", T(d, RT), f"nh{m}", a[f"h{m}"], a[f"h{m}"] * ws[f"nh{m}"] / a[f"hn{m}"], f"hn{m}")
            body.append(f'  %u{m} = "tsp.engram_gate"({kn}, {hn}, {v}) <{{scale = '
                        f'{a[f"kn{m}"] * a[f"hn{m}"] / np.sqrt(d):.10e} : f64, scale_out = {a["v"] / a[f"u{m}"]:.10e} : f64}}> '
                        f": ({T(d)}, {T(d)}, {T(d)}) -> {T(d)}")
            un = norm(f"%u{m}", T(d), f"nc{m}", a[f"u{m}"], a[f"u{m}"] * ws[f"nc{m}"] / a[f"un{m}"], f"un{m}")
            args.extend([f"%hist{m}: {T(d, rows=Hn)}", f"%cw{m}: tensor<{K}x{d}xi8>"])
            body.append(f'  %cv{m} = "tsp.conv1d"({un}, %hist{m}, %cw{m}) <{{scale_x = {a[f"un{m}"]:.10e} : f64, '
                        f'scale_w = {ws[f"cw{m}"]:.10e} : f64, scale_out = {a[f"c{m}"]:.10e} : f64, silu, '
                        f'dilation = {S.dil} : i64}}> : ({T(d)}, {T(d, rows=Hn)}, tensor<{K}x{d}xi8>) -> {T(d)}')
            o = add(f"%u{m}", T(d), f"%cv{m}", a[f"u{m}"] / a[f"o{m}"], a[f"c{m}"] / a[f"o{m}"], f"o{m}", T(d))
            hout.append(add(f"%h{m}", T(d, RT), o, a[f"h{m}"] / a[f"ho{m}"], a[f"o{m}"] / a[f"ho{m}"], f"ho{m}",
                            T(d, RT)))
            unout.append(un)
        rets = hout + unout
        rtys = [T(d, RT)] * M + [T(d)] * M
        body.append(f"  func.return {', '.join(rets)} : {', '.join(rtys)}")
        return f"func.func @engram({', '.join(args)}) -> ({', '.join(rtys)}) {{\n" + "\n".join(body) + "\n}\n"

    def inputs(self, e_codes, h_codes, hist) -> dict:
        x = {"e": e_codes, **{f"h{m}": h_codes[m] for m in range(self.S.M)},
             **{f"hist{m}": hist[m] for m in range(self.S.M)}}
        x.update(self.w)
        return x


def quantize(S: EngramShape, W, rec: dict, headroom: float = 1.0, resid_fmt: str = "act") -> QuantEngram:
    """按 float 统计(rec 里各量的 max|x|)选 FP8 scale;线性层逐列 int8,norm / 卷积权重逐张量 int8。"""
    q = QuantEngram(S, resid_fmt=resid_fmt)
    q.act = {k: max(vals) * headroom / FP8_MAX for k, vals in rec.items()}
    q.act["e"] = float(np.abs(W["table"]).max()) / FP8_MAX
    for name, Wm in [("v", W["wv"])] + [(f"k{m}", W["wk"][m]) for m in range(S.M)]:
        codes, qs = _q_cols(Wm)
        q.w[f"w{name}"] = codes
        q.w[f"s{name}"] = (q.act["e"] * qs / q.act[name]).astype(np.float32)
    for m in range(S.M):
        for nm_ in ("nk", "nh", "nc"):
            q.w[f"{nm_}{m}"], q.ws[f"{nm_}{m}"] = _q_vec(W[nm_][m])
        q.w[f"cw{m}"], q.ws[f"cw{m}"] = _q_vec(W["cw"][m])
    # 写进 MLIR 的 scale 按 10 位有效数字;参考实现读的是同一段文本,两边一致
    return q


def cost_quant(S: EngramShape, resid_fmt: str = "act") -> QuantEngram:
    """只为编译 / 计周期用的量化参数(scale 取典型值;周期数与权重、scale 的取值无关)。"""
    q = QuantEngram(S, resid_fmt=resid_fmt)
    names = ["v", "e"] + [f"{p}{m}" for m in range(S.M) for p in ("k", "kn", "hn", "u", "un", "c", "o", "h", "ho")]
    q.act = {k: 1 / 64 for k in names}
    q.ws = {f"{p}{m}": 1 / 64 for m in range(S.M) for p in ("nk", "nh", "nc", "cw")}
    return q


def table_codes(q: QuantEngram, W) -> np.ndarray:
    """host 内存里的大表:FP8 码字(每层一个 scale)。"""
    return nm.encode(np.asarray(W["table"], np.float64) / q.act["e"], "e4m3")


# ======================= host 循环 =======================
class EngramRunner:
    """一层 Engram 的 host 端:维护 token 历史与短卷积的历史行,每步哈希 + 查表 + 执行程序。
    backend = "sim":模拟芯片(check = True 时每步与参考实现逐字节对拍);"ref":只用参考实现。"""

    def __init__(self, q: QuantEngram, hasher: NgramHash, layer: int, table, target: Target = Target(),
                 backend: str = "sim", check: bool = True, n_chips: int = 1, tp: int = 1):
        self.q, self.hasher, self.layer, self.table = q, hasher, layer, table
        self.t, self.backend, self.check, self.n_chips, self.tp = target, backend, check, n_chips, tp
        self.texts, self.progs, self.cycles = {}, {}, []
        self.reset()

    def reset(self):
        S = self.q.S
        self.toks = []
        self.hist = [np.zeros((S.hist, S.d), np.int8) for _ in range(S.M)]

    def program(self, N):
        if N not in self.texts:
            self.texts[N] = self.q.mlir(N)
            if self.backend == "sim":
                self.progs[N] = compile_mlir(self.texts[N], self.t, self.n_chips, self.tp)
        return self.texts[N]

    def gather(self, tokens_new):
        """哈希 + 查表:本步 N 个新 token 的 e(FP8 码字 [N, E])。只需每个位置之前 max_n-1 个 token。"""
        S, N = self.q.S, len(tokens_new)
        ctx = self.toks + list(tokens_new)
        lo = max(0, len(ctx) - N - (S.max_n - 1))
        idx = self.hasher.hash(ctx[lo:], self.layer, start=len(ctx) - lo - N)
        return self.table[idx].reshape(N, S.E), idx

    def step(self, tokens_new, h_codes, keep: int | None = None):
        """tokens_new:本步 N 个 token;h_codes:每个分支 [N, d] 的残差流码字。keep:只把前 keep 个 token 记入历史
        (投机解码按接受长度回滚)。返回每个分支 [N, d] 的输出码字。"""
        S, N = self.q.S, len(tokens_new)
        e, _ = self.gather(tokens_new)
        text = self.program(N)
        x = self.q.inputs(e, h_codes, self.hist)
        if self.backend == "sim":
            out, st = run(self.progs[N], x)
            self.cycles.append(st.cycles)
            if self.check:
                ref = reference_all(text, x)
                bad = [k for k in ref if not np.array_equal(out[k], ref[k])]
                assert not bad, f"模拟芯片与参考实现不一致:{bad}"
        else:
            out = reference_all(text, x)
        keep = N if keep is None else keep
        names = ["out"] + [f"out{i}" for i in range(1, 2 * S.M)]
        for m in range(S.M):
            un = out[names[S.M + m]]
            self.hist[m] = np.concatenate([self.hist[m], un[:keep]])[-S.hist:] if S.hist else self.hist[m]
        self.toks += list(tokens_new[:keep])
        return [out[names[m]] for m in range(S.M)]
