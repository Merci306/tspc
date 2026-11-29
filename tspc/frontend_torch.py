"""PyTorch 前端:torch.fx 抓图 + 训练后 int8 量化 -> tsp MLIR 文本。

支持的结构(输入形状 [B, D]):
  * nn.Linear(带或不带 bias);紧跟其后的 ReLU 会融合进重量化
  * ReLU / GELU / SiLU / Tanh / Sigmoid(模块或函数形式)-> int8 查表(tsp.lut)
  * 残差加法 a + b                                        -> tsp.add
  * tspc.frontend_torch.MoEFFN(MoE FFN,整体作为叶子模块) -> tsp.moe_ffn

量化方案:权重按张量对称 int8(scale = max|W|/127);激活 scale = 校准数据上的 max|x|/127;
bias 量化为 int32(scale = s_x·s_w)。这是最朴素的 PTQ,目的是把真实模型跑上模拟芯片,
精度不是重点(导出后会报告与 float 模型的余弦相似度)。

说明:这里没有用 torch-mlir,而是用 torch.fx 直接生成 MLIR 文本 —— 依赖更轻、
对 int8 量化图的控制更直接。换成 torch-mlir 时,只需把它输出的 linalg 图接到 tsp-lower 前面。
"""
import math
import operator
from dataclasses import dataclass

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .numerics import make_lut


class MoEFFN(nn.Module):
    """MoE FFN:gate -> top-k -> softmax -> Σ g_j · W2[e_j](act(x·W1[e_j]))。专家无 bias,激活为 ReLU。"""

    def __init__(self, d: int, f: int, n_experts: int, k: int):
        super().__init__()
        self.gate = nn.Linear(d, n_experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(n_experts, d, f) / math.sqrt(d))
        self.w2 = nn.Parameter(torch.randn(n_experts, f, d) / math.sqrt(f))
        self.k = k
        self.h_absmax = 0.0            # 校准时记录专家隐层的最大幅值

    def forward(self, x):
        top, idx = torch.topk(self.gate(x), self.k, dim=-1)
        g = torch.softmax(top, dim=-1)
        rows = []
        for b in range(x.shape[0]):
            acc = torch.zeros_like(x[b])
            for j in range(self.k):
                e = idx[b, j]
                h = torch.relu(x[b] @ self.w1[e])
                self.h_absmax = max(self.h_absmax, float(h.abs().max()))
                acc = acc + g[b, j] * (h @ self.w2[e])
            rows.append(acc)
        return torch.stack(rows)


class _Tracer(fx.Tracer):
    def is_leaf_module(self, m, name):
        return isinstance(m, MoEFFN) or super().is_leaf_module(m, name)


_ACT_MODULES = {nn.ReLU: torch.relu, nn.GELU: F.gelu, nn.SiLU: F.silu, nn.Tanh: torch.tanh, nn.Sigmoid: torch.sigmoid}
_ACT_FUNCS = {torch.relu: torch.relu, F.relu: torch.relu, F.gelu: F.gelu, F.silu: F.silu,
              torch.tanh: torch.tanh, torch.sigmoid: torch.sigmoid}


class _Recorder(fx.Interpreter):
    """跑一遍 float 模型,记录每个节点输出的形状和 max|x|。"""

    def __init__(self, gm):
        super().__init__(gm)
        self.absmax, self.shape = {}, {}

    def run_node(self, n):
        out = super().run_node(n)
        if isinstance(out, torch.Tensor):
            self.absmax[n.name] = max(self.absmax.get(n.name, 0.0), float(out.detach().abs().max()))
            self.shape[n.name] = tuple(out.shape)
        return out


def _q(w, scale, dtype=np.int8, lim=127):
    return np.clip(np.rint(np.asarray(w, np.float64) / scale), -lim - 1, lim).astype(dtype)


@dataclass
class Exported:
    mlir: str
    weights: dict          # 参数名 -> 量化后的 numpy 数组
    in_scale: float
    out_scale: float

    def inputs(self, x) -> dict:
        x = x.detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        return {"x": _q(x, self.in_scale), **self.weights}

    def dequant(self, y_q) -> np.ndarray:
        return np.asarray(y_q, np.float32) * np.float32(self.out_scale)


def export(model: nn.Module, calib: torch.Tensor, batch: int | None = None) -> Exported:
    """calib:校准输入 [N, D](决定各激活的 scale);batch:生成的 MLIR 的 batch 大小,默认等于 N。"""
    model = model.eval()
    gm = fx.GraphModule(model, _Tracer().trace(model))
    rec = _Recorder(gm)
    with torch.no_grad():
        rec.run(calib)
    B = batch or calib.shape[0]
    sc = lambda name: max(rec.absmax[name], 1e-8) / 127.0          # noqa: E731
    mods = dict(gm.named_modules())

    args, body, weights = [], ["  %c0 = arith.constant 0 : i32"], {}
    env = {}               # fx 节点名 -> (MLIR 值名, 特征维, scale)
    fused = {}             # 被融合掉的 relu 节点 -> 它的 Linear 节点
    cnt = [0]

    def fresh(p="v"):
        cnt[0] += 1
        return f"%{p}{cnt[0]}"

    def ty(n, el="i8"):
        return f"tensor<{B}x{n}x{el}>"

    def act_fn(n):
        if n.op == "call_module" and type(mods[n.target]) in _ACT_MODULES:
            return _ACT_MODULES[type(mods[n.target])]
        if n.op == "call_function" and n.target in _ACT_FUNCS:
            return _ACT_FUNCS[n.target]
        return None

    for n in gm.graph.nodes:
        if n.op == "placeholder":
            D = rec.shape[n.name][1]
            args.append(f"%x: {ty(D)}")
            env[n.name] = ("%x", D, sc(n.name))
        elif n.op == "call_module" and isinstance(mods[n.target], nn.Linear):
            lin = mods[n.target]
            xv, K, sx = env[n.args[0].name]
            N = lin.out_features
            users = list(n.users)
            relu = len(users) == 1 and act_fn(users[0]) is torch.relu
            out_node = users[0] if relu else n
            sy = sc(out_node.name)
            W = lin.weight.detach().numpy().T                       # [K, N]
            sw = max(float(np.abs(W).max()), 1e-8) / 127.0
            wn = f"w{len(weights)}"
            weights[wn] = _q(W, sw)
            args.append(f"%{wn}: tensor<{K}x{N}xi8>")
            e, z, a, y = fresh("e"), fresh("z"), fresh("a"), fresh("y")
            body += [f"  {e} = tensor.empty() : {ty(N, 'i32')}",
                     f"  {z} = linalg.fill ins(%c0 : i32) outs({e} : {ty(N, 'i32')}) -> {ty(N, 'i32')}",
                     f"  {a} = linalg.matmul ins({xv}, %{wn} : {ty(K)}, tensor<{K}x{N}xi8>) "
                     f"outs({z} : {ty(N, 'i32')}) -> {ty(N, 'i32')}"]
            props = f"scale = {sx * sw / sy:.17e} : f64" + (", relu" if relu else "")
            if lin.bias is not None:
                bn = f"b{len(weights)}"
                weights[bn] = _q(lin.bias.detach().numpy(), sx * sw, np.int32, 2 ** 31 - 2)
                args.append(f"%{bn}: tensor<{N}xi32>")
                body.append(f'  {y} = "tsp.requant"({a}, %{bn}) <{{{props}}}> : ({ty(N, "i32")}, tensor<{N}xi32>) -> {ty(N)}')
            else:
                body.append(f'  {y} = "tsp.requant"({a}) <{{{props}}}> : ({ty(N, "i32")}) -> {ty(N)}')
            env[n.name] = (y, N, sy)
            if relu:
                fused[users[0].name] = n.name
                env[users[0].name] = env[n.name]
        elif n.name in fused:
            continue
        elif act_fn(n) is not None:
            fn = act_fn(n)
            xv, D, sx = env[n.args[0].name]
            sy = sc(n.name)
            table = make_lut(lambda v: fn(torch.from_numpy(v)).double().numpy(), sx, sy)
            y = fresh("g")
            body.append(f'  {y} = "tsp.lut"({xv}) <{{table = array<i8: {", ".join(map(str, table))}>}}> : ({ty(D)}) -> {ty(D)}')
            env[n.name] = (y, D, sy)
        elif n.op == "call_function" and n.target in (operator.add, torch.add):
            (av, D, sa), (bv, _, sb) = env[n.args[0].name], env[n.args[1].name]
            sy = sc(n.name)
            y = fresh("r")
            body.append(f'  {y} = "tsp.add"({av}, {bv}) <{{scale_a = {sa / sy:.17e} : f64, scale_b = {sb / sy:.17e} : f64}}> '
                        f": ({ty(D)}, {ty(D)}) -> {ty(D)}")
            env[n.name] = (y, D, sy)
        elif n.op == "call_module" and isinstance(mods[n.target], MoEFFN):
            m = mods[n.target]
            xv, D, sx = env[n.args[0].name]
            E, _, Fh = m.w1.shape
            sy = sc(n.name)
            sh = max(m.h_absmax, 1e-8) / 127.0
            Wg = m.gate.weight.detach().numpy().T
            W1, W2 = m.w1.detach().numpy(), m.w2.detach().numpy()
            sg, s1, s2 = (max(float(np.abs(w).max()), 1e-8) / 127.0 for w in (Wg, W1, W2))
            i = len(weights)
            names = [f"wg{i}", f"wu{i}", f"wd{i}"]     # 注意:xDSL 会把 “_数字” 结尾当成去重后缀去掉
            for nm_, w, s in zip(names, (Wg, W1, W2), (sg, s1, s2)):
                weights[nm_] = _q(w, s)
            args += [f"%{names[0]}: tensor<{D}x{E}xi8>", f"%{names[1]}: tensor<{E}x{D}x{Fh}xi8>",
                     f"%{names[2]}: tensor<{E}x{Fh}x{D}xi8>"]
            y = fresh("m")
            body.append(
                f'  {y} = "tsp.moe_ffn"({xv}, %{names[0]}, %{names[1]}, %{names[2]}) <{{k = {m.k} : i64, '
                f"scale_gate = {sx * sg:.17e} : f64, scale1 = {sx * s1 / sh:.17e} : f64, "
                f"scale2 = {sh * s2 / sy:.17e} : f64, relu}}> : ({ty(D)}, tensor<{D}x{E}xi8>, "
                f"tensor<{E}x{D}x{Fh}xi8>, tensor<{E}x{Fh}x{D}xi8>) -> {ty(D)}")
            env[n.name] = (y, D, sy)
        elif n.op == "output":
            yv, D, sy = env[n.args[0].name]
            body.append(f"  func.return {yv} : {ty(D)}")
            out_scale, out_dim = sy, D
        else:
            raise NotImplementedError(f"暂不支持的节点: {n.op} {n.target}")

    text = (f"func.func @model({', '.join(args)}) -> {ty(out_dim)} {{\n" + "\n".join(body) + "\n}\n")
    in_scale = env[next(n.name for n in gm.graph.nodes if n.op == "placeholder")][2]
    return Exported(text, weights, in_scale, out_scale)
