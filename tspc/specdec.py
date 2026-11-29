"""投机解码(speculative decoding)在 TSP 上的性能模型。

一步 = 草稿(draft)+ 验证(verify)+ host 决策:
  * 验证:目标模型一次前向处理 N 个候选 token(链或树)。N 个 token 共享同一次装权重,
    所以在这种“装权重受限”的芯片上,N 不超过约 320/r 时验证几乎不变贵
  * 草稿:各方法的 drafter 结构和前向次数不同(见 presets)
  * 每步平均接受 τ 个 token(含 bonus token)。τ 取决于模型、drafter 训练和数据,这里不臆造,作为输入
输出两个量:
  τ*      = 一步耗时 / 普通自回归一个 token 的耗时 —— 盈亏平衡点,τ < τ* 就是负收益
  加速比  = τ / τ*
DSpark 的“按置信度动态选验证长度”在静态芯片上的实现方式:对每档长度(如 4/8/16/32)各预编译一段程序,
host 根据置信度头的输出选择执行哪一段(分支只发生在程序段之间,段内完全静态)。
"""
from dataclasses import dataclass, field

from .perfmodel import DecoderConfig, decoder_decode
from .target import Target


@dataclass
class DraftMethod:
    name: str
    kind: str                  # "ar" 自回归 drafter | "block" 一次出一块 | "heads" 多头挂在目标模型上
    n_verify: int              # 一次验证的候选 token 数(链长或树节点数)
    passes: int = 1            # drafter 前向次数(自回归方法 = 草稿深度)
    batch_per_pass: int = 1    # 每次 drafter 前向处理的 token 数(块大小 / 树每层宽度)
    draft_layers: int = 1      # drafter 的 decoder 层数(与目标模型同宽)
    n_heads: int = 0           # Medusa 头数
    note: str = ""


def presets(block: int = 16, tree: int = 32, block_layers: int = 3) -> list[DraftMethod]:
    """各方法的典型配置。block_layers(块扩散 drafter 的层数)等结构参数是[假设],请按实际 drafter 修改。"""
    return [
        DraftMethod("EAGLE-3 链", "ar", n_verify=7, passes=6, note="1 层 decoder + lm_head,逐 token 生成 6 个"),
        DraftMethod("EAGLE-3 树", "ar", n_verify=tree, passes=6, batch_per_pass=8,
                    note=f"树深 6、每层扩 8 个节点,验证 {tree} 个节点"),
        DraftMethod("DFlash", "block", n_verify=block, batch_per_pass=block, draft_layers=block_layers,
                    note=f"块扩散 drafter 一次出 {block} 个位置,验证一条链"),
        DraftMethod("DDTree", "block", n_verify=tree, batch_per_pass=block, draft_layers=block_layers,
                    note=f"同一个 drafter 一次前向,按预算建最优树,一次验证 {tree} 个节点"),
        DraftMethod("DSpark(验 8)", "block", n_verify=8, batch_per_pass=block, draft_layers=block_layers,
                    note="置信度低时只验前 8 个"),
        DraftMethod("DSpark(验 16)", "block", n_verify=16, batch_per_pass=block, draft_layers=block_layers,
                    note="置信度高时验满 16 个"),
        DraftMethod("Medusa-4", "heads", n_verify=tree, n_heads=4,
                    note="4 个头各带一个 lm_head,头之间放在不同芯片上并行"),
    ]


@dataclass
class SpecResult:
    method: DraftMethod
    draft_us: float
    verify_us: float
    host_us: float
    ar_us: float
    drafter_chips: int
    extra: dict = field(default_factory=dict)

    @property
    def step_us(self) -> float:
        return self.draft_us + self.verify_us + self.host_us

    @property
    def tau_breakeven(self) -> float:
        return self.step_us / self.ar_us

    def speedup(self, tau: float) -> float:
        return tau / self.tau_breakeven

    def tok_per_s(self, tau: float) -> float:
        return tau / self.step_us * 1e6


def verify_us(cfg: DecoderConfig, t: Target, tp: int, lps: int, n: int, ctx: int) -> float:
    return decoder_decode(cfg, t, tp, lps, ctx, batch=n)["us_per_token"]


def drafter_us(m: DraftMethod, cfg: DecoderConfig, t: Target, ctx: int, tp_d: int) -> tuple[float, int]:
    """drafter 一步的耗时(us)和所需芯片数。drafter 放在独立的芯片上(和目标模型串行执行,不抢 plane)。"""
    if m.kind == "heads":
        # 每个头:1 个 d×d 残差块 + 自己的 lm_head;头之间互相独立,各占一组芯片并行
        r = decoder_decode(cfg, t, tp_d, 1, ctx, batch=1, n_layers=0)          # 只有 lm_head
        blk = (cfg.d * cfg.d) / (cfg.vocab * cfg.d) * r["us_per_token"]        # 残差块按权重量折算
        return r["us_per_token"] + blk, tp_d * m.n_heads
    r = decoder_decode(cfg, t, tp_d, m.draft_layers, ctx, batch=m.batch_per_pass, n_layers=m.draft_layers)
    return r["us_per_token"] * m.passes, r["chips"]


def evaluate(cfg: DecoderConfig, methods=None, t: Target = Target(), tp: int = 8, lps: int = 2,
             ctx: int = 2048, tp_d: int = 8, host_us: float = 2.0) -> list[SpecResult]:
    """host_us:每步 host 读回验证结果、决定接受几个、启动下一段程序的开销 [假设]。"""
    methods = methods or presets()
    ar = verify_us(cfg, t, tp, lps, 1, ctx)
    link = t.c2c_latency_ns / 1000 * 2                  # 目标模型隐层 -> drafter、草稿 -> 目标模型各一跳
    out = []
    for m in methods:
        d_us, d_chips = drafter_us(m, cfg, t, ctx, tp_d)
        v_us = verify_us(cfg, t, tp, lps, m.n_verify, ctx)
        out.append(SpecResult(m, d_us + link, v_us, host_us, ar, d_chips))
    return out


def verify_curve(cfg: DecoderConfig, t: Target = Target(), tp: int = 8, lps: int = 2, ctx: int = 2048,
                 ns=(1, 2, 4, 8, 16, 32, 64, 128, 256)):
    """[(N, 耗时 us, 相对 N=1 的倍数, 分解 dict)]"""
    base = verify_us(cfg, t, tp, lps, 1, ctx)
    out = []
    for n in ns:
        r = decoder_decode(cfg, t, tp, lps, ctx, batch=n)
        out.append((n, r["us_per_token"], r["us_per_token"] / base, r["breakdown_us"]))
    return out


def best_bucket(costs: dict, tau_by_n: dict) -> int:
    """DSpark 式调度:给定每档验证长度的一步耗时和(由置信度估计的)期望接受数,选 τ/耗时 最大的那档。"""
    return max(costs, key=lambda n: tau_by_n[n] / costs[n])
