"""在模拟芯片上真跑一个 decoder 块(QKV -> 注意力 -> O -> 残差 -> SwiGLU FFN -> 残差):
  1. 普通 decode:1 个新 token
  2. 投机解码验证:4 个候选 token 组成的草稿树(树注意力 mask),一次前向
对比两者的周期数 —— 这是投机解码“验证几乎免费”在周期级模拟上的直接测量。
用法:python examples/transformer_block.py
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import compile_mlir, random_inputs, reference, run  # noqa: E402
from tspc.models import block_text, causal_mask, tree_mask  # noqa: E402

D, H, KVH, HD, FFN, LC = 640, 10, 5, 64, 960, 256


def one(B, mask, label):
    text = block_text(B, D, H, KVH, HD, FFN, LC)
    t0 = time.time()
    c = compile_mlir(text)
    x = random_inputs(text)
    x["mask"] = mask
    out, st = run(c, x)
    ok = np.array_equal(out["out"], reference(text, x))
    attn = sum(1 for i in c.binary.instrs if i.op in ("tsp.tload", "tsp.temit", "tsp.perm"))
    print(f"[{label}] {st.summary(c.target)} | SXM 指令 {attn} 条 | "
          f"{'逐字节一致' if ok else '不一致!'} | 编译+模拟 {time.time() - t0:.1f}s")
    return st.cycles


def main():
    print(f"decoder 块:d={D}, {H} 个 query head / {KVH} 个 kv head(GQA), head_dim={HD}, FFN={FFN}, 已有上下文 {LC}")
    c1 = one(1, causal_mask(1, LC), "decode 1 个 token   ")
    c4 = one(4, tree_mask([-1, 0, 0, 1], LC), "验证 4 节点草稿树   ")
    print(f"验证 4 个 token 的耗时 = decode 1 个的 {c4 / c1:.2f} 倍")


if __name__ == "__main__":
    main()
