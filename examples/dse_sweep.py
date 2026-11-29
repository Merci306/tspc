"""设计空间探索示例:扫“每 plane 每拍装几行权重 × batch”,看一层 1280x1280 int8 GEMM 的周期数。

每个点都是:改 Target -> 重新编译 -> 在模拟芯片上执行 -> 与 numpy 逐字节对拍。
用法:python examples/dse_sweep.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target, compile_mlir, random_inputs, reference, run  # noqa: E402


def layer(B, K, N):
    return f"""
func.func @fc(%x: tensor<{B}x{K}xi8>, %w: tensor<{K}x{N}xi8>) -> tensor<{B}x{N}xi8> {{
  %c0 = arith.constant 0 : i32
  %e = tensor.empty() : tensor<{B}x{N}xi32>
  %z = linalg.fill ins(%c0 : i32) outs(%e : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %a = linalg.matmul ins(%x, %w : tensor<{B}x{K}xi8>, tensor<{K}x{N}xi8>) outs(%z : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>
  %y = "tsp.requant"(%a) <{{scale = 5.0e-04 : f64}}> : (tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi8>
  func.return %y : tensor<{B}x{N}xi8>
}}
"""


def main():
    K = N = 1280
    rows_list = [4, 8, 16, 32]
    batches = [1, 8, 32, 64]
    print(f"一层 [B,{K}]x[{K},{N}] int8;单元格 = 总周期 / 每个 batch 向量平均周期 / MXM 占用率")
    print("每拍装权重行数 \\ batch | " + " | ".join(f"B={b:<3}" for b in batches))
    for rows in rows_list:
        t = Target().with_(install_rows_per_cycle=rows)
        cells = []
        for B in batches:
            text = layer(B, K, N)
            c = compile_mlir(text, t)
            x = random_inputs(text, seed=B)
            out, st = run(c, x)
            assert np.array_equal(out["out"], reference(text, x)), "结果与参考不一致"
            mv = sum(v for (u, p), v in st.busy.items() if p == "mv")
            cells.append(f"{st.cycles:5d} / {st.cycles / B:6.1f} / {mv / (st.cycles * t.n_planes) * 100:4.1f}%")
        print(f"{rows:>2} 行/拍 (装一个 tile {320 // rows:>3} 拍) | " + " | ".join(cells))


if __name__ == "__main__":
    main()
