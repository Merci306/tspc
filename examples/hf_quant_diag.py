"""量化诊断:比较 int8 / int16 / FP8 / FP4 等格式下,真实 LLaMA 的 top-1 与 float 的一致率。

做法:float 前向里对指定的中间张量(激活)和权重做“量化后再反量化”,其余保持 float。
  1. 每次只量化一类激活(int8),找出是哪一类把模型搞坏
  2. 比较整套方案:激活格式 × 权重格式
用法:python examples/hf_quant_diag.py [模型名]
"""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc.frontend_hf import float_forward, load_hf  # noqa: E402
from tspc.numerics import quant_fp, quant_nvfp4  # noqa: E402

CAL = ("The history of the city goes back to the Roman period. In the nineteenth century it became an important "
       "industrial centre, and today it is known for its university, its museums and its parks. Many people visit "
       "the old town every year to see the cathedral and the river.")
TEST = ("Scientists have discovered a new species of bird in the mountains of South America. The bird is small and "
        "has bright blue feathers. Researchers believe that the species has lived in the forest for thousands of years.")

GROUPS = {"残差 h/hm": r"^(h|hm)\d+$", "norm 输出 a/m/f": r"^(a\d+|m\d+|f)$", "q/k/v": r"^[qkv]\d+$",
          "注意力输出 att": r"^att\d+$", "o / down 输出": r"^(o|dn)\d+$", "FFN 中间 g/u/sg/gu": r"^(g|u|sg|gu)\d+$",
          "logits": r"^logits$"}
RESID = r"^(h|hm)\d+$"
FUSED = r"^(o|dn)\d+$"          # 残差加法融合进 o / down 的重量化时,这两类不单独量化


def qint(amax, bits):
    lim = 2 ** (bits - 1) - 1
    s = amax / lim
    return lambda v: np.clip(np.rint(v / s), -lim, lim) * s


def qfp(amax, fmt):
    s = amax / {"e4m3": 448.0, "e5m2": 57344.0}[fmt]
    return lambda v: quant_fp(v, fmt, s)


def quant_weights(S, W, fmt):
    """线性层权重:int8 逐通道 / e4m3 逐通道 / nvfp4(16 元素一块)。"""
    if fmt is None:
        return W
    out = dict(W)
    for l in range(S.n_layers):
        out[l] = dict(W[l])
        for k in "qkvogud":
            w = W[l][k]                                     # [out, in]
            amax = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12)
            if fmt == "int8":
                out[l][k] = np.clip(np.rint(w / (amax / 127)), -127, 127) * (amax / 127)
            elif fmt == "e4m3":
                out[l][k] = quant_fp(w, "e4m3", amax / 448)
            elif fmt == "nvfp4":
                out[l][k] = quant_nvfp4(w, 16)
    out["lm"] = quant_weights_lm(W["lm"], fmt)
    return out


def quant_weights_lm(w, fmt):
    amax = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12)
    if fmt == "int8":
        return np.clip(np.rint(w / (amax / 127)), -127, 127) * (amax / 127)
    if fmt == "e4m3":
        return quant_fp(w, "e4m3", amax / 448)
    if fmt == "nvfp4":
        return quant_nvfp4(w, 16)
    return w


def act_plan(rec, fmt, resid=None, fuse=False):
    """激活量化方案:fmt 是大多数激活的格式,resid 单独指定残差流格式,fuse 表示 o/down 不单独量化。"""
    fq = {}
    for k, amax in rec.items():
        if fuse and re.match(FUSED, k):
            continue
        f = resid if (resid and re.match(RESID, k)) else fmt
        if f == "int8":
            fq[k] = qint(amax, 8)
        elif f == "int16":
            fq[k] = qint(amax, 16)
        elif f in ("e4m3", "e5m2"):
            fq[k] = qfp(amax, f)
        elif f == "nvfp4":
            fq[k] = lambda v: quant_nvfp4(v, 16)
    return fq


def main(name="JackFram/llama-160m"):
    S, W, tok, _ = load_hf(name)
    cal, ids = tok(CAL).input_ids, tok(TEST).input_ids
    rec = {}
    float_forward(S, W, cal, rec)
    base = float_forward(S, W, ids).argmax(-1)

    def agree(Wq, fq):
        return (float_forward(S, Wq, ids, fq=fq).argmax(-1) == base).mean() * 100

    print(f"{name}({len(ids)} 个 token 逐位置比较 top-1)")
    print("  残差流各层 max|h|:", " ".join(f"{rec[f'h{l}']:.0f}" for l in range(S.n_layers + 1)))
    print("\n  [1] 只把一类激活量化成 int8(权重保持 float):")
    for gname, pat in GROUPS.items():
        print(f"      {gname:<20} {agree(W, {k: qint(v, 8) for k, v in rec.items() if re.match(pat, k)}):5.1f}%")
    print("\n  [2] 整套方案(激活 / 残差流 / 权重):")
    plans = [
        ("W8A8 int8 全部", "int8", None, False, "int8"),
        ("int8 + 残差 int16 + 融合残差加", "int8", "int16", True, "int8"),
        ("FP8 E4M3 激活 + int8 权重", "e4m3", None, False, "int8"),
        ("FP8 E4M3 激活 + E4M3 权重", "e4m3", None, False, "e4m3"),
        ("FP8 激活 + 融合残差加 + E4M3 权重", "e4m3", None, True, "e4m3"),
        ("FP8 E5M2 激活 + E4M3 权重", "e5m2", None, False, "e4m3"),
        ("FP8 激活 + NVFP4 权重(W4A8)", "e4m3", None, True, "nvfp4"),
        ("NVFP4 激活 + NVFP4 权重(W4A4)", "nvfp4", "e4m3", True, "nvfp4"),
    ]
    wcache = {}
    for label, fmt, resid, fuse, wf in plans:
        if wf not in wcache:
            wcache[wf] = quant_weights(S, W, wf)
        print(f"      {label:<34} {agree(wcache[wf], act_plan(rec, fmt, resid, fuse)):5.1f}%")
    return rec


if __name__ == "__main__":
    main(*sys.argv[1:])
