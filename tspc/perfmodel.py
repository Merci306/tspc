"""解析性能模型:用和编译器 / 模拟器同一份 Target,快速估算大模型(周期级模拟跑不动的规模)。

它复刻调度器的主要行为,而不逐条排指令:
  * 每个 MXM plane 串行处理分给它的 tile;双缓冲下每个 tile 的稳态时间 = max(装权重 320/r 拍, batch 拍)
  * 下一层的第一个 tile 可以在上一层计算时提前装好(影子缓冲),之后的 tile 必须等输入到达
  * 层与层之间的数据延迟 = MXM 流水 + 横穿芯片 + VXM + 写回;跨芯片再加链路串行化 + 链路延迟
先用 validate() 在周期级模拟能跑的规模上校验误差,再用 decoder_decode() 估 70B 级模型。
"""
import math
from collections import defaultdict
from dataclasses import dataclass

from .target import Target


def cdiv(a, b):
    return -(-a // b)


@dataclass
class Layer:
    K: int
    N: int
    B: int = 1             # 该层每个 tile 要过几个向量
    name: str = ""
    fixed: float | None = None   # 不是 matmul 的段(注意力核心):直接给出周期数,输出宽度为 N
    groups: int = 1              # 块对角:groups 个独立的 (K/groups)×(N/groups) 矩阵(每个 head / 每个专家一块)


def attn_cycles(t: Target, NL: int, J: int, kvd: int = 0, shards: int = 1, out_vecs: int = 0) -> float:
    """一颗芯片上注意力核心(tsp.attention 的实现)的周期数,对周期级模拟拟合(误差约 2%):
    softmax 两遍,每遍 K 的每一行占 1 拍 -> 2·NL;AV 每个 320 位置块装一次 V、过 J 个 query(Σe 在另一个 plane 上同时求);
    其余(构造 q 权重、转置、拼回输出、流水延迟)约 450 拍。J = 该芯片上的 query 数 = token 数 × head 数。
    kvd(kv 维)占满 4 个 plane 时,Σe 没有空闲 plane,只能在 AV 之前单独做,多 J·⌈NL/320⌉ 拍。
    shards > 1:序列并行,每颗芯片只算 ⌈NL/shards⌉ 个位置;合并要把各段输出(out_vecs 个向量)+ lse(4 个)
    经链路送到第一颗芯片:一跳延迟 + 串行化 + 约 120 拍的合并计算(与周期级模拟的误差约 5%)。"""
    if shards > 1:
        return (attn_cycles(t, cdiv(NL, shards), J, kvd)
                + t.c2c_latency + t.c2c_ser * (out_vecs + 4) + 120)
    r_eff = min(t.install_rows_per_cycle, t.streams_per_dir // t.mxm_planes_per_side)
    inst = math.ceil(t.vl / r_eff)
    nb = cdiv(NL, t.vl)
    rem = NL - (nb - 1) * t.vl
    av = (nb - 1) * max(inst, J) + max(math.ceil(rem / r_eff), J)
    qtiles = cdiv(J, t.vl)                     # query 超过 320 个时要多块 q 权重,K 要多流几遍
    extra = nb * J + math.ceil(min(t.vl, NL) / r_eff) if cdiv(kvd, t.vl) >= t.n_planes else 0
    return 2 * NL * qtiles + av + 420 + extra


def rmsnorm_cycles(t: Target, d: int, batch: int = 1) -> float:
    """一层 RMSNorm 的解析周期估算:Phase 1(sqf -> 全 1 矩阵求和 -> rms) + Phase 2(rmsmul -> 写回)。"""
    half = t.mem_slices_per_side / 2 + 2
    full = t.mem_slices_per_side + 2
    T = cdiv(d, t.vl)
    p1 = t.lat_mem_read + half + t.lat_vxm + full + T * batch + t.lat_mxm + full + t.lat_vxm
    p2 = t.lat_mem_read + half + t.lat_vxm + half + 1 + T * batch
    return p1 + p2


def elemwise_cycles(t: Target, width: int, batch: int = 1, tp: int = 1) -> float:
    """单个逐元素阶段(残差加 / lut / mul)经 VXM 的解析周期估算。"""
    half = t.mem_slices_per_side / 2 + 2
    return t.lat_mem_read + half + t.lat_vxm + half + 1 + cdiv(cdiv(width, t.vl), max(1, tp)) * batch
def best_attn_cycles(t: Target, NL: int, batch: int, heads: int, hd: int, kvd: int, tp: int) -> float:
    """tp 颗芯片上做一层注意力:位置切 S 段(S 整除 tp、S ≤ 8)× head 分 tp/S 组,取最快的。"""
    best = None
    for S in [s for s in (1, 2, 4, 8) if tp % s == 0 and s <= tp]:
        hg = max(1, heads // (tp // S))                 # 每颗芯片上的 head 数
        c = attn_cycles(t, NL, batch * hg, kvd, S, batch * cdiv(hg * hd, t.vl))
        best = c if best is None else min(best, c)
    return best


def chain_cycles(layers: list[Layer], t: Target, n_chips: int = 1, tp: int = 1,
                 stage_of=None, breakdown: dict | None = None) -> int:
    """一串 matmul 层(前一层输出是后一层输入)在 n_chips 片上、按流水线 x 张量并行切分时的总周期数。
    stage_of(i) 给出第 i 层所在 stage;默认与编译器一致:均分。"""
    V = t.vl
    S = n_chips // tp
    L = len(layers)
    stage_of = stage_of or (lambda i: i * S // max(1, L))
    half = t.mem_slices_per_side / 2 + 2                 # slice 到芯片边缘 / 中心的平均距离
    x_to_mxm = t.lat_mem_read + half
    out_lat = t.lat_mxm + (t.mem_slices_per_side + 2) + t.lat_vxm + half + 1
    link_lat = t.c2c_ser + t.c2c_latency + t.lat_recv + half
    # 同侧两个 plane 同时装权重时共用该方向的 stream,有效装权重速率被 stream 条数封顶
    r_eff = min(t.install_rows_per_cycle, t.streams_per_dir // t.mxm_planes_per_side)
    inst = math.ceil(V / r_eff)
    plane_free = defaultdict(lambda: x_to_mxm)       # plane 上一个 tile 激活的时刻(影子缓冲从此空闲)
    ready = 0.0
    bd = defaultdict(float) if breakdown is None else breakdown
    for i, ly in enumerate(layers):
        s = stage_of(i)
        chips = list(range(s * tp, s * tp + tp))
        g = max(1, ly.groups)
        KT, NT = cdiv(ly.K // g, V), g * cdiv(ly.N // g, V)
        Tt = max(inst, ly.B)
        count = defaultdict(int)
        out_tiles = defaultdict(int)
        for nt in range(NT):
            c, p = chips[nt % tp], (nt // tp) % t.n_planes
            count[(c, p)] += KT
            out_tiles[c] += 1
        end = 0.0
        if ly.fixed is not None:                 # 注意力核心或固定开销段(如 RMSNorm / 逐元素算子)
            end = ready + ly.fixed
            if ly.name == "attn":
                for c in chips:
                    for p in range(t.n_planes):
                        plane_free[(c, p)] = end
                bd["注意力核心"] += ly.fixed
            else:
                bd["norm/逐元素"] += ly.fixed
            count = {k: 0 for k in count}
        for (c, p), n in count.items():
            if ly.fixed is not None:
                break
            # 第一个 tile 的权重在上一个 tile 激活后即可开始装(读指令提前发出,不额外等路程)
            start = max(ready + x_to_mxm, plane_free[(c, p)] + inst)
            last_act = start + (n - 1) * Tt
            plane_free[(c, p)] = last_act
            end = max(end, last_act + ly.B)
        compute = 0.0 if ly.fixed is not None else end - ready
        step_out_lat = 0.0 if (ly.fixed is not None and ly.name != "attn") else out_lat
        ready = end + step_out_lat
        nxt = stage_of(i + 1) if i + 1 < L else None
        if nxt is not None and (ly.fixed is None or ly.name == "attn") and (tp > 1 or nxt != s):     # 最后一层的输出留在本芯片,由 host 取走
            # 跨 node 边界时所有输出 tile 都要经过唯一一条 node 间链路(7 -> 8);同 node 内各芯片并行走各自链路
            cross_node = nxt != s and (s * tp) // t.chips_per_node != (nxt * tp) // t.chips_per_node
            n_vec = (NT if cross_node else max(out_tiles.values())) * ly.B
            span = (ly.fixed or 0) + max(count.values(), default=0) * Tt
            hops = 2 if cross_node else 1
            extra_link = hops * link_lat + max(0.0, n_vec * t.c2c_ser - span)
            ready += extra_link
            bd["链路"] += extra_link
        bd["计算(装权重/matvec)"] += compute
        bd["流水延迟(横穿芯片)"] += step_out_lat
    return int(round(ready))


# ---------------- 校验:与周期级模拟对比 ----------------
def _mlp_text(B, dims):
    args = [f"%x: tensor<{B}x{dims[0]}xi8>"] + [f"%w{i}: tensor<{dims[i]}x{dims[i + 1]}xi8>" for i in range(len(dims) - 1)]
    body, cur = ["  %c0 = arith.constant 0 : i32"], "%x"
    for i in range(len(dims) - 1):
        K, N = dims[i], dims[i + 1]
        body += [f"  %e{i} = tensor.empty() : tensor<{B}x{N}xi32>",
                 f"  %z{i} = linalg.fill ins(%c0 : i32) outs(%e{i} : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>",
                 f"  %a{i} = linalg.matmul ins({cur}, %w{i} : tensor<{B}x{K}xi8>, tensor<{K}x{N}xi8>) "
                 f"outs(%z{i} : tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi32>",
                 f'  %h{i} = "tsp.requant"(%a{i}) <{{scale = 6.0e-04 : f64}}> : (tensor<{B}x{N}xi32>) -> tensor<{B}x{N}xi8>']
        cur = f"%h{i}"
    ret = f"tensor<{B}x{dims[-1]}xi8>"
    return f"func.func @m({', '.join(args)}) -> {ret} {{\n" + "\n".join(body) + f"\n  func.return {cur} : {ret}\n}}\n"


VALIDATION_CASES = [
    # (B, dims, chips, tp, install_rows_per_cycle)
    (1, [1280, 1280], 1, 1, 8),
    (1, [640, 960, 320], 1, 1, 8),
    (8, [1280, 1280], 1, 1, 8),
    (64, [1280, 1280], 1, 1, 8),
    (1, [1280, 1280], 1, 1, 32),
    (1, [2560, 1280], 1, 1, 4),
    (1, [640, 640, 640, 640, 640], 4, 1, 8),
    (1, [640, 1280, 640], 4, 4, 8),
    (1, [1280, 1280, 1280], 2, 2, 8),
    (4, [320, 640, 640, 640, 640], 8, 2, 8),
]


def validate_against_sim(cases=VALIDATION_CASES, verbose=True):
    """每个用例:周期级模拟(编译 + 执行)vs 解析模型,返回 [(用例, 模拟, 模型, 误差)]。"""
    from .driver import compile_mlir, random_inputs, run
    rows = []
    for B, dims, chips, tp, r in cases:
        t = Target().with_(install_rows_per_cycle=r)
        text = _mlp_text(B, dims)
        c = compile_mlir(text, t, chips, tp)
        _, st = run(c, random_inputs(text))
        model = chain_cycles([Layer(dims[i], dims[i + 1], B) for i in range(len(dims) - 1)], t, chips, tp)
        err = (model - st.cycles) / st.cycles
        rows.append(((B, dims, chips, tp, r), st.cycles, model, err))
        if verbose:
            print(f"  B={B:<3} dims={str(dims):<28} chips={chips} tp={tp} r={r:<2} | "
                  f"模拟 {st.cycles:6d} 拍 | 模型 {model:6d} 拍 | 误差 {err * 100:+6.1f}%")
    return rows


# ---------------- decoder-only 大模型的单 token decode ----------------
@dataclass
class DecoderConfig:
    name: str
    layers: int
    d: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int

    @property
    def weight_bytes(self) -> int:     # int8
        kvd = self.kv_heads * self.head_dim
        per = self.d * (self.d + 2 * kvd) + self.d * self.d + 3 * self.d * self.ffn
        return self.layers * per + self.vocab * self.d


LLAMA2_70B = DecoderConfig("Llama-2-70B", 80, 8192, 28672, 64, 8, 128, 32000)
LLAMA3_8B = DecoderConfig("Llama-3-8B", 32, 4096, 14336, 32, 8, 128, 128256)


def decoder_layers(cfg: DecoderConfig, ctx: int, batch: int = 1, t: Target = Target(), tp: int = 1,
                   seq_parallel: bool = True):
    """一个 transformer 层表示成串行的段:RMSNorm -> QKV -> 注意力核心 -> O -> 残差加+RMSNorm -> gate+up -> SwiGLU -> down。
    注意力核心按 tsp.attention 的实现计时(attn_cycles,经周期级模拟拟合)。stage 内 tp 颗芯片可以按位置切 S 段
    (序列并行,S ≤ 8)、再把 head 分成 tp/S 组,取最快的组合;同时计入两段 RMSNorm、残差加与 SwiGLU 逐元素延迟。"""
    kvd = cfg.kv_heads * cfg.head_dim
    attn = best_attn_cycles(t, ctx + batch, batch, cfg.heads, cfg.head_dim, kvd, tp if seq_parallel else 1)
    norm_c = rmsnorm_cycles(t, cfg.d, batch)
    ew_add = elemwise_cycles(t, cfg.d, batch, tp)
    ew_swiglu = 2 * elemwise_cycles(t, cfg.ffn, batch, tp)
    return [Layer(0, cfg.d, batch, "norm1", fixed=norm_c),
            Layer(cfg.d, cfg.d + 2 * kvd, batch, "QKV"),
            Layer(0, cfg.heads * cfg.head_dim, batch, "attn", fixed=attn),
            Layer(cfg.d, cfg.d, batch, "O"),
            Layer(0, cfg.d, batch, "add+norm2", fixed=ew_add + norm_c),
            Layer(cfg.d, 2 * cfg.ffn, batch, "gate+up"),
            Layer(0, cfg.ffn, batch, "swiglu", fixed=ew_swiglu),
            Layer(cfg.ffn, cfg.d, batch, "down")]


def decoder_decode(cfg: DecoderConfig, t: Target, tp: int, layers_per_stage: int, ctx: int = 2048,
                   batch: int = 1, n_layers: int | None = None, lm_head: bool = True):
    """单次前向(decode):每个 stage = tp 片、放 layers_per_stage 层;batch 个 token 同时处理。返回 dict。
    n_layers 可覆盖层数(用来描述 draft 模型这种“目标模型宽度、但只有几层”的结构)。"""
    L = n_layers if n_layers is not None else cfg.layers
    stages = max(1, math.ceil(L / layers_per_stage))
    chain = []
    for _ in range(L):
        chain += decoder_layers(cfg, ctx, batch, t, tp)
    per_layer = len(decoder_layers(cfg, ctx))
    if lm_head:
        chain.append(Layer(cfg.d, cfg.vocab, batch, "lm_head"))
    stage_of = lambda i: min(i // (per_layer * layers_per_stage), stages - 1)   # noqa: E731
    bd = defaultdict(float)
    cyc = chain_cycles(chain, t, stages * tp, tp, stage_of, bd)
    chips = stages * tp
    kvd = cfg.kv_heads * cfg.head_dim
    w = L * (cfg.d * (cfg.d + 2 * kvd) + cfg.d * cfg.d + 3 * cfg.d * cfg.ffn) + (cfg.vocab * cfg.d if lm_head else 0)
    per_chip = w / chips
    us = t.cycles_to_us(cyc)
    return {"model": cfg.name, "tp": tp, "layers_per_stage": layers_per_stage, "chips": chips,
            "weights_per_chip_MB": per_chip / 1e6, "fits": per_chip <= t.sram_bytes * 0.95,
            "cycles": cyc, "us_per_token": us, "tok_per_s": 1e6 / us,
            "breakdown_us": {k: t.cycles_to_us(v) for k, v in bd.items()}}
