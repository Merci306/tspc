"""在模拟芯片上真跑完整的推理循环:普通贪心 decode、链式投机解码、树式投机解码(DDTree 风格)。

  * 每种“新 token 数 N”只编译一次程序,反复执行(静态芯片的做法:按 N 分档预编译,host 选择执行哪段)
  * KV cache 容量固定为 lmax 行,没用到的行用 mask 屏蔽;每步的新 k/v 由程序返回,host 决定是否追加进 cache
    (真实芯片上 cache 常驻 SRAM、由片上写入;这里由 host 每步重新预置,只影响模拟方式,不影响周期数)
  * drafter = 目标模型的前几层 + 共享的末层 norm 和 lm_head(早退式 / self-speculative)
  * 正确性要求:贪心验证下,投机解码的输出必须与目标模型逐 token 贪心解码完全相同 —— 这是端到端的强校验
"""
from dataclasses import dataclass, field

import numpy as np

from .driver import compile_mlir, reference_all, run
from .models import LMConfig, lm_text
from .target import Target


def argmax(v) -> int:
    return int(np.argmax(np.asarray(v, np.int16)))          # 并列取下标小的


class LM:
    """一个(可能截断层数的)语言模型实例 + 它自己的 KV cache。"""

    def __init__(self, cfg: LMConfig, weights: dict, n_layers: int | None = None,
                 target: Target = Target(), check: bool = False, cache=None):
        self.cfg, self.w, self.t = cfg, weights, target
        self.L = cfg.n_layers if n_layers is None else n_layers
        self.check = check
        self.cache = cache if cache is not None else {}          # N -> (text, Compiled),可在实例之间共享
        self.reset()

    def reset(self):
        self.kc = [np.zeros((self.cfg.lmax, self.cfg.kvd), np.int8) for _ in range(self.L)]
        self.vc = [np.zeros((self.cfg.lmax, self.cfg.kvd), np.int8) for _ in range(self.L)]
        self.length = 0
        self.cycles = 0
        self.calls = 0

    def program(self, N):
        key = (self.L, N)
        if key not in self.cache:
            text = lm_text(self.cfg, N, self.L)
            self.cache[key] = (text, compile_mlir(text, self.t))
        return self.cache[key]

    def forward(self, tokens, anc, visible=None, count=True):
        """tokens:N 个新 token;anc[i]:token i 能看到的新 token 下标(含自己);
        visible[i]:token i 能看到的 cache 行(布尔数组),默认是前 length 行。"""
        cfg, N = self.cfg, len(tokens)
        text, c = self.program(N)
        mask = np.zeros((N, cfg.lmax + N), np.int8)
        for i in range(N):
            mask[i, :cfg.lmax] = (np.arange(cfg.lmax) < self.length) if visible is None else visible[i]
            for a in anc[i]:
                mask[i, cfg.lmax + a] = 1
        inputs = {k: v for k, v in self.w.items() if k != "emb"}
        inputs.update({"x": self.w["emb"][list(tokens)], "mask": mask})
        for l in range(self.L):
            inputs[f"kcL{l}"], inputs[f"vcL{l}"] = self.kc[l], self.vc[l]
        out, st = run(c, inputs)
        if self.check:
            ref = reference_all(text, inputs)
            assert all(np.array_equal(out[k], ref[k]) for k in ref), "模拟芯片与参考实现不一致"
        if count:
            self.cycles += st.cycles
            self.calls += 1
        ks = [out[f"out{1 + 2 * l}"] for l in range(self.L)]
        vs = [out[f"out{2 + 2 * l}"] for l in range(self.L)]
        return out["out"], ks, vs

    def append(self, ks, vs, rows):
        for i in rows:
            if self.length >= self.cfg.lmax:
                raise RuntimeError("KV cache 容量不够:增大 LMConfig.lmax")
            for l in range(self.L):
                self.kc[l][self.length], self.vc[l][self.length] = ks[l][i], vs[l][i]
            self.length += 1

    def append_rows(self, rows_kv):
        """rows_kv:[(每层 k 行列表, 每层 v 行列表)] 按顺序追加。"""
        for k_rows, v_rows in rows_kv:
            for l in range(self.L):
                self.kc[l][self.length], self.vc[l][self.length] = k_rows[l], v_rows[l]
            self.length += 1

    def prefill(self, prompt):
        """整段 prompt 一次前向(因果 mask),返回第一个生成的 token。不计入 decode 周期。"""
        n = len(prompt)
        logits, ks, vs = self.forward(prompt, [list(range(i + 1)) for i in range(n)], count=False)
        self.append(ks, vs, range(n))
        return argmax(logits[-1])


@dataclass
class RunResult:
    tokens: list
    target_cycles: int
    draft_cycles: int
    rounds: int
    accepted: list = field(default_factory=list)       # 每轮生成的 token 数(含 bonus)

    @property
    def cycles(self):
        return self.target_cycles + self.draft_cycles

    @property
    def tau(self):
        return float(np.mean(self.accepted)) if self.accepted else 1.0


def greedy(target: LM, prompt, n_new) -> RunResult:
    target.reset()
    nxt = target.prefill(prompt)
    out = []
    while len(out) < n_new:
        out.append(nxt)
        logits, ks, vs = target.forward([nxt], [[0]])
        target.append(ks, vs, [0])
        nxt = argmax(logits[0])
    return RunResult(out, target.cycles, 0, len(out), [1] * len(out))


def spec_chain(target: LM, drafter: LM, prompt, n_new, k=4) -> RunResult:
    """链式:drafter 自回归起草 k 个,目标模型一次验证 k+1 个(上一轮的最后一个 token + k 个草稿)。"""
    target.reset()
    drafter.reset()
    last = target.prefill(prompt)
    drafter.prefill(prompt)
    out, acc = [last], []
    while len(out) < n_new:
        base = drafter.length
        d, tok = [], last
        for _ in range(k):
            lg, ks, vs = drafter.forward([tok], [[0]])
            drafter.append(ks, vs, [0])
            tok = argmax(lg[0])
            d.append(tok)
        lg, ks, vs = target.forward([last] + d, [list(range(i + 1)) for i in range(k + 1)])
        preds = [argmax(r) for r in lg]
        n = 0
        while n < k and preds[n] == d[n]:
            n += 1
        new = d[:n] + [preds[n]]
        target.append(ks, vs, range(n + 1))               # 输入 last, d[0..n-1] 的 k/v 有效
        drafter.length = base + min(n + 1, k)             # drafter 回滚到已接受的部分
        if n == k:                                        # 全部接受:补算最后一个草稿 token 的 drafter k/v
            _, ks2, vs2 = drafter.forward([d[-1]], [[0]])
            drafter.append(ks2, vs2, [0])
        out += new
        acc.append(len(new))
        last = new[-1]
    return RunResult(out[:n_new], target.cycles, drafter.cycles, len(acc), acc)


def spec_tree(target: LM, drafter: LM, prompt, n_new, depth=4, width=2) -> RunResult:
    """树式(DDTree 风格的简化版):根节点取 drafter 的 top-width 个候选,每条分支再贪心延伸到 depth;
    各分支在 drafter 上批量起草(树注意力 mask),目标模型一次验证整棵树(1 + width·depth 个节点)。"""
    target.reset()
    drafter.reset()
    last = target.prefill(prompt)
    drafter.prefill(prompt)
    out, acc = [last], []
    while len(out) < n_new:
        base = drafter.length
        lg, ks, vs = drafter.forward([last], [[0]])
        drafter.append(ks, vs, [0])                        # 第 base 行 = last
        top = list(np.argsort(-np.asarray(lg[0], np.int16), kind="stable")[:width])
        branches = [[int(c)] for c in top]
        rows = [[] for _ in range(width)]                  # 各分支临时追加的 drafter cache 行
        node_kv = {}
        for dpt in range(1, depth):
            vis = []
            for b in range(width):
                v = np.arange(drafter.cfg.lmax) <= base
                v[rows[b]] = True
                vis.append(v)
            lg, ks, vs = drafter.forward([br[-1] for br in branches], [[b] for b in range(width)], visible=vis)
            for b in range(width):
                node_kv[(b, dpt - 1)] = ([k_[b] for k_ in ks], [v_[b] for v_ in vs])
                rows[b].append(drafter.length)
                drafter.append(ks, vs, [b])
                branches[b].append(argmax(lg[b]))
        # 验证整棵树:节点 0 = last;分支 b 的第 i 个节点下标 = 1 + b·depth + i
        toks, anc = [last], [[0]]
        for b in range(width):
            for i in range(depth):
                toks.append(branches[b][i])
                anc.append([0] + [1 + b * depth + j for j in range(i + 1)])
        lg, ks, vs = target.forward(toks, anc)
        preds = [argmax(r) for r in lg]
        best_b, best_n = 0, -1
        for b in range(width):
            n, prev = 0, 0
            while n < depth and preds[prev] == branches[b][n]:
                prev = 1 + b * depth + n
                n += 1
            if n > best_n:
                best_b, best_n = b, n
        b, n = best_b, best_n
        prev = 0 if n == 0 else 1 + b * depth + n - 1
        new = branches[b][:n] + [preds[prev]]
        target.append(ks, vs, [0] + [1 + b * depth + j for j in range(n)])
        # drafter cache 重建:保留 last,再按顺序放回被接受节点的 k/v(最后一个节点若被接受需补算)
        drafter.length = base + 1
        drafter.append_rows([node_kv[(b, j)] for j in range(min(n, depth - 1))])
        if n == depth:
            _, ks2, vs2 = drafter.forward([branches[b][-1]], [[0]])
            drafter.append(ks2, vs2, [0])
        out += new
        acc.append(len(new))
        last = new[-1]
    return RunResult(out[:n_new], target.cycles, drafter.cycles, len(acc), acc)
