"""HF 模型的 FX 规范化(借鉴 torch_tpu):用 torch.export 抓出 ATen 级的计算图,按子图模式识别出
RMSNorm、线性层、RoPE、注意力(含 GQA)、SwiGLU、残差,整理成与手写前端(frontend_hf.load_hf)相同的
(LlamaShape, float32 权重),再交给同一套量化与 MLIR 生成。不依赖模块名和参数名 —— 结构从图里认出来。

识别规则(ATen 图上):
  * RMSNorm:rsqrt(add(mean(pow(x, 2), -1), eps)) -> mul(x, ·) -> mul(w, ·);取出输入、eps、权重 w
  * 线性层:aten.linear(x, W[, b]);带 bias 的投影(如 Qwen2 的 q/k/v)暂不支持
  * 注意力:aten.scaled_dot_product_attention(q, k, v, ...);从 q/k/v 往回穿过 view / transpose / RoPE /
    repeat_kv(expand + reshape)找到各自的投影;从输出往前找到 o_proj
  * RoPE:q、k 的路径上有 rotate_half(slice + neg + cat);θ 由 inv_freq 反推(必须是等比数列,带缩放的 RoPE 不支持)
  * SwiGLU:mul(silu(gate(x)), up(x)) -> down
  * head 数、head_dim 从注意力输入张量的形状读
"""
import operator

import numpy as np

from .frontend_hf import LlamaShape


class FxImportError(Exception):
    pass


def _aten(n, name):
    return n.op == "call_function" and str(n.target).startswith(f"aten.{name}.")


def _shape(n):
    v = n.meta.get("val")
    return tuple(v.shape) if v is not None else None


def export_graph(model, seq_len: int = 8):
    import torch
    ids = torch.arange(1, seq_len + 1).reshape(1, seq_len) % max(2, model.config.vocab_size)
    ep = torch.export.export(model.eval(), (ids,), kwargs={"use_cache": False})
    sig = ep.graph_signature
    names = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
    params = {}
    for n in ep.graph_module.graph.nodes:
        if n.op == "placeholder" and n.name in names:
            t = ep.state_dict.get(names[n.name])
            if t is None:
                t = dict(ep.named_buffers()).get(names[n.name])
            params[n] = t.detach().float().numpy() if t is not None else None
    return ep.graph_module.graph, params


def import_llama(model, seq_len: int = 8):
    """返回 (LlamaShape, W),W 的格式与 frontend_hf.load_hf 相同。"""
    g, params = export_graph(model, seq_len)
    nodes = list(g.nodes)
    pos = {n: i for i, n in enumerate(nodes)}

    def param(n):
        while n.op == "call_function" and n.args and (_aten(n, "to") or _aten(n, "alias")):
            n = n.args[0]
        return params.get(n)

    def back(n, stop):
        """沿第一个张量参数往回走,直到遇到满足 stop 的节点。"""
        seen = 0
        while n is not None and not stop(n):
            ins = n.all_input_nodes
            n = ins[0] if ins else None
            seen += 1
            if seen > 200:
                return None
        return n

    def path_has(start, stop, pred):
        """从 start 往回(所有张量参数)找到 stop 为止,路径上有没有满足 pred 的节点。"""
        stack, seen = [start], set()
        while stack:
            n = stack.pop()
            if n in seen or stop(n):
                continue
            seen.add(n)
            if pred(n):
                return True
            stack += list(n.all_input_nodes)
        return False

    # ---- 线性层 ----
    linears = {}
    for n in nodes:
        if _aten(n, "linear"):
            w = param(n.args[1])
            if w is None:
                raise FxImportError(f"线性层 {n} 的权重不是参数")
            if len(n.args) > 2 and n.args[2] is not None:
                raise FxImportError("带 bias 的线性层暂不支持(例如 Qwen2 的 q/k/v 投影)")
            linears[n] = (n.args[0], w)

    # ---- RMSNorm ----
    norms = {}                                    # 输出节点 -> (输入节点, 权重, eps)
    for n in nodes:
        if not _aten(n, "rsqrt"):
            continue
        add = n.args[0]
        mean = add.args[0] if _aten(add, "add") else None
        if mean is None or not _aten(mean, "mean") or not _aten(mean.args[0], "pow"):
            raise FxImportError(f"{n}:不像 RMSNorm")
        eps = float(add.args[1])
        x = mean.args[0].args[0]
        while _aten(x, "to"):
            x = x.args[0]
        mul1 = next(u for u in n.users if _aten(u, "mul"))
        out = mul1
        for _ in range(4):                        # mul(x, r) -> to -> mul(w, ·)(跳过导出时插入的形状断言)
            nxt = next((u for u in out.users if not str(u.target).startswith("aten._assert")), None)
            if nxt is None:
                break
            if _aten(nxt, "to"):
                out = nxt
                continue
            if _aten(nxt, "mul"):
                w = next((param(a) for a in nxt.args if hasattr(a, "op") and param(a) is not None), None)
                if w is not None:
                    norms[nxt] = (x, w, eps)
                    break
            break
        else:
            raise FxImportError(f"{n}:找不到 RMSNorm 的权重")
    norm_of = {}                                  # 节点 -> 它是哪个 norm 的输出(穿过 to / alias)

    def as_norm(n):
        while n not in norms and n.op == "call_function" and (_aten(n, "to") or _aten(n, "alias")):
            n = n.args[0]
        return n if n in norms else None

    # ---- 注意力 ----
    is_lin = lambda n: n in linears                # noqa: E731
    attns = [n for n in nodes if _aten(n, "scaled_dot_product_attention")]
    if not attns:
        raise FxImportError("图里没有 scaled_dot_product_attention")
    layers = []
    for at in attns:
        q, k, v = at.args[:3]
        lq, lk, lv = back(q, is_lin), back(k, is_lin), back(v, is_lin)
        if None in (lq, lk, lv):
            raise FxImportError("找不到 q / k / v 的投影")
        for tgt, lin in ((q, lq), (k, lk)):
            if not path_has(tgt, lambda n: n is lin, lambda n: _aten(n, "neg")):
                raise FxImportError("q / k 上没有 RoPE(rotate_half)")
        sq, sk = _shape(q), _shape(k)
        H, hd = sq[1], sq[3]
        kvh = linears[lk][1].shape[0] // hd
        lo = next(n for n in nodes[pos[at]:] if is_lin(n))                 # 输出投影
        n1 = as_norm(linears[lq][0])
        if n1 is None or as_norm(linears[lk][0]) is not n1 or as_norm(linears[lv][0]) is not n1:
            raise FxImportError("q / k / v 的输入不是同一个 RMSNorm")
        res1 = next(u for u in lo.users if _aten(u, "add"))               # 残差
        n2 = next(nm for nm in norms if norms[nm][0] is res1 or as_norm(norms[nm][0]) is None and
                  back(norms[nm][0], lambda m: m is res1) is res1)
        ffn = [l for l in linears if as_norm(linears[l][0]) is n2]
        silu = [n for n in nodes if _aten(n, "silu") and n.args[0] in ffn]
        if len(ffn) != 2 or len(silu) != 1:
            raise FxImportError("找不到 SwiGLU 的 gate / up")
        lg = silu[0].args[0]
        lu = next(l for l in ffn if l is not lg)
        mul = next(u for u in silu[0].users if _aten(u, "mul"))
        ld = next(u for u in mul.users if is_lin(u))
        layers.append(dict(H=H, hd=hd, kvh=kvh, n1=norms[n1], n2=norms[n2],
                           q=linears[lq][1], k=linears[lk][1], v=linears[lv][1], o=linears[lo][1],
                           g=linears[lg][1], u=linears[lu][1], d=linears[ld][1]))
    used = {id(l["n1"]) for l in layers} | {id(l["n2"]) for l in layers}
    final = [nm for nm in norms if id(norms[nm]) not in used]
    if len(final) != 1:
        raise FxImportError("找不到末层 norm")
    head = next(l for l in linears if as_norm(linears[l][0]) is final[0])
    emb = next(n for n in nodes if _aten(n, "embedding"))
    inv = next((v for n, v in params.items() if v is not None and "inv_freq" in n.name), None)
    L0 = layers[0]
    if inv is None or inv.size != L0["hd"] // 2:
        raise FxImportError("找不到 RoPE 的 inv_freq")
    i_ = np.arange(1, inv.size)                   # inv[i] = θ^(-2i/hd):用全部项在 float64 里拟合,再取 5 位有效数字
    theta = float(f"{np.exp(np.mean(-np.log(inv[1:].astype(np.float64)) * L0['hd'] / (2 * i_))):.5g}")
    ref = 1.0 / theta ** (np.arange(0, L0["hd"], 2) / L0["hd"])
    if not np.allclose(inv, ref, rtol=1e-5):
        raise FxImportError("inv_freq 不是等比数列(带缩放的 RoPE 暂不支持)")
    if any((l["H"], l["hd"], l["kvh"]) != (L0["H"], L0["hd"], L0["kvh"]) for l in layers):
        raise FxImportError("各层的 head 配置不同")
    emb_w = param(emb.args[0])
    S = LlamaShape(len(layers), emb_w.shape[1], L0["H"], L0["kvh"], L0["hd"], L0["g"].shape[0], emb_w.shape[0],
                   L0["n1"][2], theta)
    W = {"emb": emb_w, "nf": norms[final[0]][1], "lm": linears[head][1]}
    for i, l in enumerate(layers):
        W[i] = {"n1": l["n1"][1], "n2": l["n2"][1], **{k: l[k] for k in "qkvogud"}}
    return S, W
