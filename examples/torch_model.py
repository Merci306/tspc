"""PyTorch 模型 -> int8 量化 -> MLIR -> 编译到 2 颗模拟芯片 -> 运行。

模型:Linear+ReLU+Linear 的 FFN、残差 + GELU、MoE FFN(8 专家取 2)+ 残差、带 bias 的输出层。
检查两件事:
  1. 模拟芯片的输出与量化 IR 的 numpy 参考逐字节一致(验证编译器 + 模拟器)
  2. 反量化后与 float PyTorch 输出的余弦相似度(衡量朴素 int8 PTQ 的精度,与编译器无关)
用法:python examples/torch_model.py   (需要 torch)
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import compile_mlir, reference, run  # noqa: E402
from tspc.frontend_torch import MoEFFN, export  # noqa: E402


class Block(nn.Module):
    def __init__(self, d=640, f=960, n_experts=8, k=2):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, f), nn.Linear(f, d)
        self.act = nn.GELU()
        self.moe = MoEFFN(d, f, n_experts, k)
        self.head = nn.Linear(d, 320)

    def forward(self, x):
        x = self.act(x + self.fc2(torch.relu(self.fc1(x))))
        x = x + self.moe(x)
        return self.head(x)


def main(chips=2):
    torch.manual_seed(0)
    model = Block()
    ex = export(model, torch.randn(64, 640), batch=2)
    print(f"[导出] MLIR {len(ex.mlir.splitlines())} 行,{len(ex.weights)} 个参数张量,"
          f"int8 权重 {sum(w.nbytes for w in ex.weights.values()) / 1e6:.2f} MB")
    c = compile_mlir(ex.mlir, n_chips=chips)
    print(f"[编译] {c.sched.summary(c.target)}")
    x = torch.randn(2, 640)
    inputs = ex.inputs(x)
    out, st = run(c, inputs)
    print(f"[运行] {st.summary(c.target)}")
    exact = np.array_equal(out["out"], reference(ex.mlir, inputs))
    print(f"[对拍] 模拟芯片 vs 量化 IR 参考: {'逐字节一致' if exact else '不一致!'}")
    with torch.no_grad():
        ref = model(x).numpy()
    got = ex.dequant(out["out"])
    cos = float((got * ref).sum() / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"[精度] 与 float PyTorch 的余弦相似度 {cos:.4f}(朴素 per-tensor int8 PTQ)")
    return exact, cos


if __name__ == "__main__":
    main()
