"""模型库:直接读 HuggingFace 的 config.json,把 DeepSeek V3 ~ V4.1、Qwen3 ~ 3.8(dense / MoE / 混合线性注意力)
统一拆成“每层 = 注意力块 + FFN 块”,在 TSP 性能模型上估算参数量、SRAM 需求和 decode 速度。

支持的结构
  注意力:GQA / MQA;MLA(DeepSeek V3,decode 时用吸收形式,KV cache 只存 576 维潜向量);
          DSA(V3.2,indexer 选 top-k 个位置);V4 的压缩注意力(CSA:先压缩 4 倍再由 indexer 选 top-k;
          HCA:压缩 128 倍;均带 128 的滑动窗口);Gated DeltaNet(Qwen3-Next / 3.5 / 3.6 / 3.8 的线性注意力,
          固定大小的递推状态)
  FFN:dense SwiGLU;MoE(路由专家 top-k + 共享专家;batch 为 B 时被激活的不同专家数取期望)
标 [近似] 的地方:配置里给了超参数但公开资料没有给出精确计算图的部分(V4 / V4.1 的 O-LoRA 分组方式、压缩器、
hyper-connection、Engram;Qwen3.8 的 n-gram 嵌入等)。Engram / n-gram 表放在 host 内存里查表,不计入片上 SRAM。
"""
import json
import math
from dataclasses import dataclass, field

from .perfmodel import Layer, attn_cycles, best_attn_cycles, chain_cycles, cdiv
from .target import Target


@dataclass
class AttnSpec:
    kind: str                 # gqa | mla | csa | hca | swa | gdn
    weights: list             # [(K, N, groups)] 投影矩阵
    q_heads: int = 0
    kv_heads: int = 1
    head_dim: int = 0
    kv_bytes_per_token: float = 0.0        # 每个位置在本层 KV cache 里占的字节(FP8)
    attended: object = None                # 函数 ctx -> 实际参与注意力的位置数
    state_bytes: float = 0.0               # 线性注意力的递推状态(每条序列)
    indexer_positions: object = None       # 函数 ctx -> indexer 需要扫描的位置数
    indexer_heads: int = 64
    indexer_dim: int = 128


@dataclass
class FfnSpec:
    kind: str                 # dense | moe
    d: int
    inter: int = 0
    experts: int = 0
    topk: int = 0
    shared_inter: int = 0
    expert_bpw: float = 1.0   # 专家权重每个参数的字节数(FP4 约 0.53,含块 scale)


@dataclass
class EngramSpec:
    """Engram(V4.1 的 n-gram 条件记忆,结构见 frontend_engram.py):大表放 host 内存,芯片上只有投影、门控、短卷积。"""
    layers: tuple             # 带 Engram 的层号
    rows: int                 # 每个 token 每层取几行 = (最大 n-gram - 1) · 哈希头数
    hd: int                   # 每行的维度(host 上存 FP8,1 字节)
    M: int                    # hyper-connection 路数(每路一个 W_K、一个门)
    d: int
    table_params: list        # 每层大表的参数量

    @property
    def E(self):
        return self.rows * self.hd

    @property
    def onchip_params(self):  # 每层:W_V + M 个 W_K(norm、卷积权重可忽略)
        return (1 + self.M) * self.E * self.d

    @property
    def bytes_per_token(self):   # 每个 token 每层从 host 送上芯片的字节数(FP8)
        return self.E


@dataclass
class ModelSpec:
    name: str
    d: int
    vocab: int
    layers: list = field(default_factory=list)       # [(AttnSpec, FfnSpec)]
    notes: list = field(default_factory=list)
    host_params: float = 0.0                         # 放在 host 的查表参数(Engram / n-gram 嵌入)
    engram: EngramSpec | None = None

    # ---------- 参数量 ----------
    def params(self):
        """返回 (总参数, 每 token 激活参数),不含 host 查表参数。"""
        tot = 2 * self.d * self.vocab                # embedding + lm_head
        act = self.d * self.vocab                    # decode 时只有 lm_head 参与矩阵乘
        for a, f in self.layers:
            w = sum(K * N // g for K, N, g in a.weights)
            tot += w
            act += w
            if f.kind == "dense":
                tot += 3 * self.d * f.inter
                act += 3 * self.d * f.inter
            else:
                e = 3 * self.d * f.inter
                tot += f.experts * e + 3 * self.d * f.shared_inter + self.d * f.experts
                act += f.topk * e + 3 * self.d * f.shared_inter + self.d * f.experts
        if self.engram is not None:                  # Engram 的片上投影(大表在 host,不计)
            tot += len(self.engram.layers) * self.engram.onchip_params
            act += len(self.engram.layers) * self.engram.onchip_params
        return tot, act

    def layer_bytes(self, a, f, expert_bpw, l=None):
        b = sum(K * N // g for K, N, g in a.weights)
        if self.engram is not None and l in self.engram.layers:
            b += self.engram.onchip_params
        if f.kind == "dense":
            return b + 3 * self.d * f.inter
        return b + f.experts * 3 * self.d * f.inter * expert_bpw + 3 * self.d * f.shared_inter

    def weight_bytes(self, expert_bpw=None):
        """片上权重字节:dense 部分 FP8(1 B/参数);专家按 expert_bpw(默认用配置里的格式)。"""
        return 2 * self.d * self.vocab + sum(
            self.layer_bytes(a, f, f.expert_bpw if expert_bpw is None else expert_bpw, l)
            for l, (a, f) in enumerate(self.layers))

    def seq_bytes(self, ctx):
        """一条序列的 KV cache + 线性注意力状态(字节)。"""
        return sum(a.kv_bytes_per_token * ctx + a.state_bytes for a, _ in self.layers)


# ======================= 解析 config.json =======================
def _get(c, *keys, default=None):
    for k in keys:
        if k in c and c[k] is not None:
            return c[k]
    return default


def _moe(c, d, expert_bpw=1.0):
    E = _get(c, "n_routed_experts", "num_experts", default=0)
    if not E:
        return None
    inter = c["moe_intermediate_size"]
    shared = _get(c, "shared_expert_intermediate_size", default=None)
    if shared is None:
        shared = _get(c, "n_shared_experts", default=0) * inter
    return FfnSpec("moe", d, inter, E, c["num_experts_per_tok"], shared, expert_bpw)


def parse(c: dict, name: str = "") -> ModelSpec:
    c = {**c, **c.get("text_config", {})}
    mt = c.get("model_type", "")
    d, L, V = c["hidden_size"], c["num_hidden_layers"], c["vocab_size"]
    m = ModelSpec(name or mt, d, V)
    if mt in ("deepseek_v3", "deepseek_v32"):
        H, ql, kl = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
        nope, rope, vh = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        # MLA decode 吸收形式:q 经 W_UK 吸收进 512 维潜空间,输出经 W_UV 从潜空间映射回来
        w = [(d, ql, 1), (ql, H * (nope + rope), 1), (H * nope, H * kl, H), (d, kl + rope, 1),
             (H * kl, H * vh, H), (H * vh, d, 1)]
        topk = c.get("index_topk")
        if topk:                                    # V3.2 DSA:indexer 扫全部位置,选 top-k
            w += [(ql, c["index_n_heads"] * c["index_head_dim"], 1), (d, c["index_head_dim"], 1)]
            m.notes.append(f"DSA:indexer 每 token 扫描全部上下文,注意力只算 top-{topk} 个位置")
        a = AttnSpec("mla", w, H, 1, kl + rope, kv_bytes_per_token=kl + rope,
                     attended=(lambda ctx, k=topk: min(ctx, k)) if topk else (lambda ctx: ctx),
                     indexer_positions=(lambda ctx: ctx) if topk else None,
                     indexer_heads=c.get("index_n_heads", 64), indexer_dim=c.get("index_head_dim", 128))
        moe = _moe(c, d)
        nd = c.get("first_k_dense_replace", 0)
        for l in range(L):
            m.layers.append((a, FfnSpec("dense", d, c["intermediate_size"]) if l < nd else moe))
        m.notes.append(f"MLA:KV cache 每位置 {kl + rope} 维潜向量(所有 head 共享)")
    elif mt in ("deepseek_v4", "deepseek_v41_text"):
        H, hd, ql, ol, og = c["num_attention_heads"], c["head_dim"], c["q_lora_rank"], c["o_lora_rank"], c["o_groups"]
        win, topk = c["sliding_window"], c["index_topk"]
        # [近似] O-LoRA 分组:H·hd 按 o_groups 分组各自降到 o_lora/o_groups,再合起来映射回 d
        base = [(d, ql, 1), (ql, H * hd, 1), (d, hd, 1), (H * hd, ol, og), (ol, d, 1)]
        ratios = c["compress_ratios"]
        if isinstance(ratios, dict):
            seq = [int(r) for r, n in ratios.items() for _ in range(n)]
        else:
            seq = list(ratios)
        seq = sorted(seq, key=lambda r: (r != 0,))[:L]       # [近似] 比例为 0 的层(滑动窗口)放在最前
        kv_src = set(c.get("kv_source_layer_ids") or range(L))
        moe = _moe(c, d, 0.53 if c.get("expert_dtype") == "fp4" or mt == "deepseek_v41_text" else 1.0)
        ratio_of = {0: 0, 1: 4, 2: 128} if mt == "deepseek_v41_text" else {r: r for r in (0, 4, 128)}
        for l in range(L):
            r = ratio_of.get(seq[l], seq[l]) if l < len(seq) else 4
            own_kv = l in kv_src or not c.get("kv_source_layer_ids")
            if r == 0:
                a = AttnSpec("swa", base, H, 1, hd, kv_bytes_per_token=0, attended=lambda ctx, w=win: min(ctx, w))
                a.state_bytes = win * hd
            elif r == 4:
                w_ = base + [(ql, c["index_n_heads"] * c["index_head_dim"], 1), (d, c["index_head_dim"], 1)]
                a = AttnSpec("csa", w_, H, 1, hd, kv_bytes_per_token=(hd / 4 if own_kv else 0) + c["index_head_dim"] / 4,
                             attended=lambda ctx, k=topk, w=win: min(ctx // 4, k) + min(ctx, w),
                             indexer_positions=lambda ctx: ctx // 4,
                             indexer_heads=c["index_n_heads"], indexer_dim=c["index_head_dim"])
            else:
                a = AttnSpec("hca", base, H, 1, hd, kv_bytes_per_token=hd / r if own_kv else 0,
                             attended=lambda ctx, r=r, w=win: ctx // r + min(ctx, w))
            m.layers.append((a, moe))
        m.notes.append(f"压缩注意力:{seq.count(0) if 0 in seq else 0} 层滑动窗口 / CSA(4 倍压缩 + top-{topk})/ HCA(128 倍压缩)")
        if c.get("hc_mult"):
            m.notes.append(f"[近似] hyper-connection ×{c['hc_mult']}:残差流变宽,混合矩阵很小,计算忽略")
        if c.get("engram_num_embeddings"):
            m.host_params = sum(c["engram_num_embeddings"]) * c["engram_head_dim"]
            rows = (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"]
            m.engram = EngramSpec(tuple(c["engram_layer_ids"]), rows, c["engram_head_dim"], c.get("hc_mult", 1), d,
                                  [n * c["engram_head_dim"] for n in c["engram_num_embeddings"]])
            m.notes.append(f"Engram:第 {list(m.engram.layers)} 层;大表约 {m.host_params / 1e9:.0f}B 参数放 host 内存,"
                           f"每 token 每层取 {rows} 行 × {m.engram.hd} 维(FP8 {m.engram.bytes_per_token / 1024:.0f} KB);"
                           f"片上投影每层 {m.engram.onchip_params / 1e6:.0f}M 参数")
        if c.get("kv_source_layer_ids"):
            m.notes.append(f"跨层共享 KV:只有 {len(kv_src)} 层自己算 KV")
        if c.get("dspark_block_size"):
            m.notes.append(f"自带 DSpark drafter:块大小 {c['dspark_block_size']},{c['dspark_n_routed_experts']} 专家取 "
                           f"{c['dspark_num_experts_per_tok']}")
    else:   # Qwen3 / Qwen3-Next / Qwen3.5 / 3.6 / 3.8
        H, KVH = c["num_attention_heads"], c["num_key_value_heads"]
        hd = _get(c, "head_dim", default=d // H)
        gate = 2 if (c.get("attn_output_gate") or c.get("output_gate_type") or mt in ("qwen3_next",)) else 1
        full = [(d, H * hd * gate, 1), (d, KVH * hd, 1), (d, KVH * hd, 1), (H * hd, d, 1)]
        types = c.get("layer_types")
        if types is None:
            iv = c.get("full_attention_interval")
            types = [("full_attention" if (l + 1) % iv == 0 else "linear_attention") if iv else "full_attention"
                     for l in range(L)]
        budget = c.get("indexer_budget")
        moe = _moe(c, d)
        dense = FfnSpec("dense", d, c.get("intermediate_size", 0))
        for l in range(L):
            if types[l] == "linear_attention":
                hk, dk = c["linear_num_key_heads"], c["linear_key_head_dim"]
                hv, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
                w = [(d, 2 * hk * dk + 2 * hv * dv + 2 * hv, 1), (hv * dv, d, 1)]     # q,k,v,z,a,b + 输出投影
                sb = {"float32": 4, "bfloat16": 2}.get(c.get("mamba_ssm_dtype", "float32"), 4)
                a = AttnSpec("gdn", w, hv, hk, dk, state_bytes=hv * dk * dv * sb)
            else:
                a = AttnSpec("gqa", full, H, KVH, hd, kv_bytes_per_token=2 * KVH * hd,
                             attended=(lambda ctx, b=budget: min(ctx, b)) if budget else (lambda ctx: ctx),
                             indexer_positions=(lambda ctx, r=c.get("indexer_compress_ratio", 1): ctx // r) if budget else None)
            m.layers.append((a, moe or dense))
        ng = sum(1 for t in types if t == "linear_attention")
        if ng:
            m.notes.append(f"Gated DeltaNet {ng} 层 + 全注意力 {L - ng} 层;状态 {c.get('mamba_ssm_dtype', 'float32')}")
        if c.get("ngram_vocab_size_base"):
            m.host_params = c["ngram_vocab_size_base"] * d
            m.notes.append("[近似] n-gram 嵌入表放 host 内存查表")
    return m


# ======================= 在 TSP 上估算 decode =======================
def engram_core_cycles(t: Target, d: int, M: int, batch: int) -> float:
    """Engram 投影之后的部分(每路:两个 RMSNorm → 门控 → RMSNorm → 膨胀短卷积 → 两个残差加)的周期数。
    这些都是逐 token 的 VXM 运算 + 全 1 矩阵求和,M 路挤在 stage 第一颗芯片上排队;系数按周期级模拟拟合
    (整块 − 只有投影的程序;TP = 8,d = 1280 ~ 5120,M = 1 ~ 4,N = 1 / 5 共 18 点,误差平均 2.8%、最大 9.4%;
    见 examples/engram_v41.py --fit):固定约 1340 拍(链路一跳 + 各段流水延迟),每路约 420 拍,
    每路每 tile 每 token 约 22 拍(几遍逐 tile 的 VXM / 求和)。"""
    T = cdiv(d, t.vl)
    return ENGRAM_FIT[0] + ENGRAM_FIT[1] * M + ENGRAM_FIT[2] * M * T * batch + ENGRAM_FIT[3] * T


ENGRAM_FIT = (1339.4, 417.3, 21.7, 21.4)


def layer_chain(m: ModelSpec, t: Target, tp: int, ctx: int, batch: int = 1, expert_bpw=None,
                owners: list | None = None, engram: bool = True):
    """把一层拆成性能模型的 Layer 序列(与 perfmodel.decoder_layers 同一套计时)。
    owners 不为 None 时,依次记下每一段属于第几层(lm_head 记为 L);engram = False 时不含 Engram 的片上计算。"""
    chain = []
    for l, (a, f) in enumerate(m.layers):
        start = len(chain)
        eg = m.engram
        if engram and eg is not None and l in eg.layers:     # Engram 在本层注意力之前,结果加回残差流
            chain.append(Layer(eg.E, (1 + eg.M) * eg.d, batch, "engram k/v"))
            chain.append(Layer(0, eg.M * eg.d, batch, "engram core", fixed=engram_core_cycles(t, eg.d, eg.M, batch)))
        for K, N, g in a.weights:
            chain.append(Layer(K, N, batch, a.kind, groups=g))
        if a.kind == "gdn":
            # 递推状态每个 token 都变:每个 value head 的 dk×dv 状态当作权重装一次,并由 VXM 更新
            heads = max(1, a.q_heads // tp)
            rows = heads * a.head_dim
            upd = heads * a.head_dim * a.head_dim * 4 / (t.vl * t.vxm_alus)
            chain.append(Layer(0, a.q_heads * 128, batch, "gdn-core",
                               fixed=rows / (t.n_planes * t.install_rows_per_cycle) + upd + 100))
        else:
            NL = a.attended(ctx) + batch
            # 序列并行:位置切到 stage 内的 tp 颗芯片(最多 8 段),每颗芯片算全部 head
            cyc = best_attn_cycles(t, NL, batch, a.q_heads, a.head_dim, a.kv_heads * a.head_dim, tp)
            if a.indexer_positions is not None:
                # indexer:每个 token 扫一遍候选位置(按位置切到各芯片)。每 320 个位置一个 tile:每个 token 每个
                # indexer head 一次矩阵向量乘,两个西侧 plane 轮流 —— 周期级实测每 tile = B·H/2 拍(装 key 只要 di/8 拍)
                tiles = cdiv(cdiv(a.indexer_positions(ctx), min(tp, 8)), t.vl)
                cyc += tiles * max(cdiv(batch * a.indexer_heads, t.mxm_planes_per_side),
                                   cdiv(a.indexer_dim, t.install_rows_per_cycle)) + 160
            chain.append(Layer(0, a.q_heads * a.head_dim, batch, "attn", fixed=cyc))
        if f.kind == "dense":
            chain += [Layer(f.d, 2 * f.inter, batch, "gate+up"), Layer(f.inter, f.d, batch, "down")]
        else:
            # batch 个 token 各选 topk 个专家:被激活的不同专家数取期望;每个专家只处理分到它的 token
            U = f.experts * (1 - (1 - f.topk / f.experts) ** batch)
            Ue = max(1, math.ceil(U))
            bpe = max(1, math.ceil(batch * f.topk / U))
            bpw = f.expert_bpw if expert_bpw is None else expert_bpw     # FP4 时一行 320 字节装 640 个权重
            chain += [Layer(f.d, f.experts, batch, "router"),
                      Layer(f.d, int(2 * f.inter * Ue * bpw), bpe, "experts gate+up"),
                      Layer(f.inter * Ue, int(f.d * bpw) * Ue, bpe, "experts down", groups=Ue)]
            if f.shared_inter:
                chain += [Layer(f.d, 2 * f.shared_inter, batch, "shared"), Layer(f.shared_inter, f.d, batch, "shared down")]
        if owners is not None:
            owners.extend([l] * (len(chain) - start))
    chain.append(Layer(m.d, m.vocab, batch, "lm_head"))
    if owners is not None:
        owners.append(len(m.layers))
    return chain


def estimate(m: ModelSpec, t: Target = Target(), ctx: int = 8192, tp: int = 8, batch: int = 1, expert_bpw=None,
             host_us: float = 5.0, host_gbps: float = 25.0):
    """返回 dict:参数、片上权重、每序列 KV/状态、所需芯片、decode 速度。
    tp:每个 stage 的最少芯片数;若单层放不下,自动加宽(对 MoE 层相当于专家并行)。
    expert_bpw:专家权重每参数字节数(None = 按配置;1.0 = FP8;0.53 = FP4 含块 scale)。
    带 Engram 时另算 host 取数能否藏住(结果里的 "engram"):
      host_us   [假设] host 端一次取数的固定延迟(哈希 + 主存随机读 24 行 + PCIe DMA 启动),比送 embedding 多出的部分
      host_gbps [假设] host → 芯片的带宽(PCIe Gen4 x16 的有效值)
      窗口 = 本步开始(新 token 确定、embedding 送出)到该层 Engram 开始的时间;取数时间超出窗口的部分才真正拖慢 decode。"""
    tot, act = m.params()
    wb = m.weight_bytes(expert_bpw)
    seq = m.seq_bytes(ctx)
    per_chip = t.sram_bytes * 0.9
    biggest = max(m.layer_bytes(a, f, f.expert_bpw if expert_bpw is None else expert_bpw, l) + a.kv_bytes_per_token * ctx
                  + a.state_bytes for l, (a, f) in enumerate(m.layers))
    tp = max(tp, 8 * math.ceil(biggest / per_chip / 8))
    chips_min = math.ceil((wb + seq) / per_chip)
    stages = max(1, math.ceil(chips_min / tp))
    chips = stages * tp
    L = len(m.layers)
    lps = math.ceil(L / stages)

    def run_chain(engram):
        owners = []
        chain = layer_chain(m, t, tp, ctx, batch, expert_bpw, owners, engram)
        stage_of = lambda i: min(owners[i] // lps, stages - 1)      # noqa: E731
        return chain, owners, stage_of, chain_cycles(chain, t, chips, tp, stage_of)

    chain, owners, stage_of, cyc = run_chain(True)
    us = t.cycles_to_us(cyc)
    res = {"name": m.name, "total_B": tot / 1e9, "active_B": act / 1e9, "weights_GB": wb / 1e9,
           "seq_MB": seq / 1e6, "host_B": m.host_params / 1e9, "chips": chips, "stages": stages, "tp": tp,
           "us_per_token": us, "tok_s": 1e6 / us, "notes": m.notes}
    eg = m.engram
    if eg is not None:
        us0 = t.cycles_to_us(run_chain(False)[3])
        layers, stall = [], 0.0
        for l in eg.layers:
            i = next(j for j, ly in enumerate(chain) if ly.name == "engram k/v" and owners[j] == l)
            win = t.cycles_to_us(chain_cycles(chain[:i], t, chips, tp, stage_of)) if i else 0.0
            fetch = host_us + batch * eg.bytes_per_token / (host_gbps * 1e3)
            stall += max(0.0, fetch - win)
            layers.append({"layer": l, "window_us": win, "fetch_us": fetch, "stall_us": max(0.0, fetch - win)})
        table_bytes = sum(eg.table_params)                     # FP8:1 字节 / 参数
        res["us_per_token"] = us + stall
        res["tok_s"] = 1e6 / res["us_per_token"]
        res["engram"] = {"layers": layers, "onchip_us": us - us0, "stall_us": stall,
                         "bytes_per_token": len(eg.layers) * eg.bytes_per_token,
                         "host_GBps_needed": len(eg.layers) * eg.bytes_per_token * batch / res["us_per_token"] / 1e3,
                         "table_GB": table_bytes / 1e9, "table_chips_if_onchip": math.ceil(table_bytes / per_chip)}
    return res


def load(path: str, name: str = "") -> ModelSpec:
    with open(path, encoding="utf-8") as f:
        return parse(json.load(f), name)
