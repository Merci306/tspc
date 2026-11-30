"""DeepSeek V4 式 HCA(重压缩注意力)层的整层 decode 循环,在模拟芯片上真跑。

一层(单 token decode):
    kv = x·W_kv(所有 head 共享的一行 K/V,MQA)        q = x·W_q
    注意力键值 = [已压缩条目(每 r 个位置汇成一条)| 滑动窗口(最近 W 个位置)| 本 token]
    logits = 注意力输出·W_lm,贪心取下一个 token
压缩器:[近似] 用 K = r 的深度卷积表示可学习的池化(与 CSA 块的测试相同);每满 r 个位置压缩一次。

静态芯片上的做法:
  * 两段程序按步分档预编译 —— 普通步、压缩步(多一个 tsp.conv1d,把最近 r 行汇成一条);host 选择执行哪一段
  * 程序的 cache 参数形状固定为 [C_max + W, hd]:前 C_max 行放压缩条目,后 W 行放窗口(最旧的在前),
    没用到的行由 mask 屏蔽;压缩条目只在压缩步由 host 追加,窗口每步滑动一行
  * 每步的周期数与已生成多少个 token 无关(位置数固定为 C_max + W + 1),上下文 n 时只需 n/r + W 个键
"""
from dataclasses import dataclass

import numpy as np

from . import numerics as nm
from .driver import compile_mlir, reference_all, run
from .target import Target

E = "f8E4M3FN"


@dataclass
class HCAShape:
    d: int = 320
    heads: int = 4
    hd: int = 128
    vocab: int = 320
    r: int = 4             # 压缩比(V4 的 HCA 是 128;结构与 r 无关,测试用小的 r)
    win: int = 8           # 滑动窗口
    cmax: int = 8          # 压缩条目容量(上下文最多 r·cmax + 窗口)

    @property
    def lc(self):
        return self.cmax + self.win


def _T(*s, e=E):
    return f"tensor<{'x'.join(map(str, s))}x{e}>"


def hca_text(S: HCAShape, sc: dict, compress: bool) -> str:
    """一层 HCA + lm_head 的 MLIR;compress = True 时多返回本步压缩出的条目。"""
    d, H, hd, V, r, lc = S.d, S.heads, S.hd, S.vocab, S.r, S.lc

    def lin(x, K, w, N, s):
        return [f"  %e{w} = tensor.empty() : {_T(1, N, e='i32')}",
                f"  %z{w} = linalg.fill ins(%c0 : i32) outs(%e{w} : {_T(1, N, e='i32')}) -> {_T(1, N, e='i32')}",
                f"  %a{w} = linalg.matmul ins({x}, %{w} : {_T(1, K)}, {_T(K, N, e='i8')}) outs(%z{w} : {_T(1, N, e='i32')}) -> {_T(1, N, e='i32')}",
                f'  %y{w} = "tsp.requant"(%a{w}) <{{scale = {s:.6e} : f64}}> : ({_T(1, N, e="i32")}) -> {_T(1, N)}']
    body = ["  %c0 = arith.constant 0 : i32"]
    body += lin("%x", d, "wkv", hd, sc["kv"]) + lin("%x", d, "wq", H * hd, sc["q"])
    body.append(f'  %att = "tsp.attention"(%ywq, %cache, %cache, %ywkv, %ywkv, %mask) <{{heads = {H} : i64, kv_heads = 1 : i64, '
                f'head_dim = {hd} : i64, scale_qk = {sc["qk"]:.6e} : f64, scale_out = {sc["out"]:.6e} : f64}}> : '
                f'({_T(1, H * hd)}, {_T(lc, hd)}, {_T(lc, hd)}, {_T(1, hd)}, {_T(1, hd)}, {_T(1, lc + 1, e="i8")}) -> {_T(1, H * hd)}')
    body += lin("%att", H * hd, "wlm", V, sc["lm"])
    args = [f"%x: {_T(1, d)}", f"%wkv: {_T(d, hd, e='i8')}", f"%wq: {_T(d, H * hd, e='i8')}",
            f"%wlm: {_T(H * hd, V, e='i8')}", f"%cache: {_T(lc, hd)}", f"%mask: {_T(1, lc + 1, e='i8')}"]
    rets, rtys = ["%ywlm", "%ywkv"], [_T(1, V), _T(1, hd)]
    if compress:
        args += [f"%tail: {_T(r - 1, hd)}", f"%cw: {_T(r, hd, e='i8')}"]
        body.append(f'  %cmp = "tsp.conv1d"(%ywkv, %tail, %cw) <{{scale_x = 1.0 : f64, scale_w = {sc["cw"]:.6e} : f64, '
                    f'scale_out = 1.0 : f64}}> : ({_T(1, hd)}, {_T(r - 1, hd)}, {_T(r, hd, e="i8")}) -> {_T(1, hd)}')
        rets.append("%cmp")
        rtys.append(_T(1, hd))
    body.append(f"  func.return {', '.join(rets)} : {', '.join(rtys)}")
    return f"func.func @hca({', '.join(args)}) -> ({', '.join(rtys)}) {{\n" + "\n".join(body) + "\n}\n"


def random_weights(S: HCAShape, seed=0):
    rng = np.random.default_rng(seed)
    w8 = lambda *s: np.clip(np.rint(rng.normal(0, 40, s)), -127, 127).astype(np.int8)     # noqa: E731
    return {"emb": nm.encode(rng.normal(0, 8, (S.vocab, S.d)), "e4m3"), "wkv": w8(S.d, S.hd),
            "wq": w8(S.d, S.heads * S.hd), "wlm": w8(S.heads * S.hd, S.vocab),
            "cw": rng.integers(0, 128, (S.r, S.hd), dtype=np.int8)}      # 池化权重非负:压缩条目是最近 r 行的加权和


def calibrate(S: HCAShape, W) -> dict:
    """按 float 统计选各处的 scale(激活落在 FP8 的舒适区,注意力分数的标准差约 2)。"""
    x = nm.decode(W["emb"], "e4m3").astype(np.float64)
    kv, q = x @ W["wkv"], x @ W["wq"]
    sc = {"kv": 16 / kv.std(), "q": 16 / q.std()}
    s = (q * sc["q"]).reshape(len(x), S.heads, S.hd) @ (kv * sc["kv"])[:, :, None]
    sc["qk"] = 2 / s.std()
    sc["out"] = 1 / 127
    sc["lm"] = 8 / (8 * W["wlm"].std() * np.sqrt(S.heads * S.hd))     # 注意力输出约为 kv 的加权平均(量级约 8)
    sc["cw"] = 1 / (W["cw"].astype(np.float64).sum(0).mean())     # 加权和的权重总和约 1:压缩条目与 kv 同量级
    return {k: float(f"{v:.6e}") for k, v in sc.items()}          # 与写进 MLIR 的精度一致


class HCARunner:
    """host 端的 decode 循环:维护压缩条目、滑动窗口和压缩器的历史行,每步选普通 / 压缩程序执行。
    backend = "sim" 在模拟芯片上执行(check = True 时每步与参考实现逐字节对拍);"ref" 只用参考实现。"""

    def __init__(self, S: HCAShape, W, sc, target: Target = Target(), backend="sim", check=True):
        self.S, self.W, self.sc, self.t = S, W, sc, target
        self.backend, self.check = backend, check
        self.texts = {k: hca_text(S, sc, k) for k in (False, True)}
        self.progs = {k: compile_mlir(v, target) for k, v in self.texts.items()} if backend == "sim" else {}

    def layout(self, comp, win):
        """压缩条目 + 窗口 -> 程序的 cache 参数和 mask。"""
        S = self.S
        cache = np.zeros((S.lc, S.hd), np.int8)
        mask = np.zeros((1, S.lc + 1), np.int8)
        for j, row in enumerate(comp):
            cache[j], mask[0, j] = row, 1
        for j, row in enumerate(win):
            cache[S.cmax + j], mask[0, S.cmax + j] = row, 1
        mask[0, S.lc] = 1
        return cache, mask

    def generate(self, tok0: int, steps: int):
        S, W = self.S, self.W
        comp, hist, toks = [], [], [tok0]
        self.cycles = {False: [], True: []}
        self.trace = []
        for t in range(steps):
            compress = (t + 1) % S.r == 0
            if compress and len(comp) >= S.cmax:
                raise RuntimeError("压缩条目容量不够:增大 cmax")
            cache, mask = self.layout(comp, hist[-S.win:] if S.win else [])
            x = {"x": W["emb"][[toks[-1]]], "wkv": W["wkv"], "wq": W["wq"], "wlm": W["wlm"], "cache": cache, "mask": mask}
            if compress:
                x["tail"] = np.stack(hist[t - S.r + 1:t]) if S.r > 1 else np.zeros((0, S.hd), np.int8)
                x["cw"] = W["cw"]
            text = self.texts[compress]
            if self.backend == "sim":
                out, st = run(self.progs[compress], x)
                self.cycles[compress].append(st.cycles)
                if self.check:
                    ref = reference_all(text, x)
                    assert all(np.array_equal(out[k], ref[k]) for k in ref), f"第 {t} 步:模拟芯片与参考实现不一致"
            else:
                out = reference_all(text, x)
            kv = out["out1"][0]
            self.trace.append({"t": t, "n_comp": len(comp), "n_win": min(t, S.win), "logits": out["out"][0], "kv": kv})
            hist.append(kv)
            if compress:
                comp.append(out["out2"][0])
            toks.append(int(np.argmax(nm.decode(out["out"][0], "e4m3").astype(np.float64))))
        self.comp, self.hist = comp, hist
        return toks[1:]


def scratch_logits(S: HCAShape, W, sc, hist, t: int, tok_in: int):
    """独立的“从头算”参考:第 t 步的键值按定义直接拼出来 —— 前 t//r 个完整块各压缩成一条
    (压缩直接用全部历史 kv 行重算)、最近 W 个位置、本 token —— 不经过 host 的增量维护和 mask。"""
    r = S.r
    comp = [nm.conv1d(np.stack(hist[j * r + r - 1:j * r + r]), np.stack(hist[j * r:j * r + r - 1]) if r > 1 else np.zeros((0, S.hd), np.int8),
                      W["cw"], 1.0, sc["cw"], 1.0, False, "e4m3", "e4m3")[0] for j in range(t // r)]
    keys = comp + hist[max(0, t - S.win):t]
    x = W["emb"][[tok_in]]
    xu = nm.decode(x, "e4m3").astype(np.float64)
    q = nm.requant(xu @ W["wq"], sc["q"], fo="e4m3")
    kv = nm.requant(xu @ W["wkv"], sc["kv"], fo="e4m3")
    kc = np.stack(keys) if keys else np.zeros((0, S.hd), np.int8)
    att = nm.attention(q, kc, kc, kv, kv, np.ones((1, len(keys) + 1), np.int8), S.heads, 1, S.hd, sc["qk"], sc["out"],
                       "e4m3", "e4m3", "e4m3", "e4m3")
    return nm.requant(nm.decode(att, "e4m3").astype(np.float64) @ W["wlm"], sc["lm"], fo="e4m3")[0]
