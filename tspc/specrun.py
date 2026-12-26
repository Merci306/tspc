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
from .numerics import decode
from .specdec import draft_confidence, select_verify_bucket
from .target import Target


def argmax(v) -> int:
    return int(np.argmax(np.asarray(v, np.float64)))        # 并列取下标小的(v 是解码后的实数)


class ToyModel:
    """models.lm_text 的小模型(随机权重,无位置编码)。"""

    def __init__(self, cfg: LMConfig, weights: dict):
        self.cfg, self.w = cfg, weights
        self.n_layers, self.lmax, self.kvd = cfg.n_layers, cfg.lmax, cfg.kvd

    def mlir(self, N, n_layers=None):
        return lm_text(self.cfg, N, n_layers)

    def step_inputs(self, tokens, positions):
        return {"x": self.w["emb"][list(tokens)]}

    def weights_for(self, n_layers):
        return {k: v for k, v in self.w.items() if k != "emb"}


class LM:
    """一个(可能截断层数的)语言模型实例 + 它自己的 KV cache。
    model 需要提供:mlir(N, n_layers)、step_inputs(tokens, positions)、weights_for(n_layers)、n_layers、lmax、kvd。
    backend = "sim" 在模拟芯片上执行;"ref" 只用 numpy 参考实现(不编译,用于快速评估量化精度)。"""

    def __init__(self, model, n_layers: int | None = None, target: Target = Target(), check: bool = False,
                 cache=None, backend: str = "sim", buckets=None):
        self.m, self.t = model, target
        self.buckets = sorted(buckets) if buckets else None     # 按 N 分桶:N 个 token 补到不小于 N 的最小一档
        self.L = model.n_layers if n_layers is None else n_layers
        self.check, self.backend = check, backend
        self.cache = cache if cache is not None else {}          # (模型, 层数, N) -> (text, Compiled)
        self.static = model.weights_for(self.L)
        self.reset()

    def io(self):
        """程序在 logits 之后依次返回的各个 cache 更新,以及它们作为输入时的参数名:[(参数名, 种类, 形状, dtype)]。
        种类:append = KV cache(追加被接受 token 的行);state = 线性注意力的定长状态(整体替换);
              conv = 短卷积的历史(保留最近 K-1 行)。
        模型可以自己给 io(n_layers);否则按 caches(默认 kc、vc;MLA 只有一个潜向量 cache)每层生成。"""
        if hasattr(self.m, "io"):
            return self.m.io(self.L)
        names = tuple(getattr(self.m, "caches", ("kc", "vc")))
        return [(f"{n}L{l}", "append", (self.m.lmax, self.m.kvd), np.int8) for l in range(self.L) for n in names]

    def reset(self):
        self.spec = self.io()
        self.stateful = any(kind != "append" for _, kind, _, _ in self.spec)
        self.buf = {nm: np.zeros(shape, dt) for nm, _, shape, dt in self.spec}
        self.length = 0
        self.cycles = 0
        self.calls = 0
        self._lastN = 0

    def precompile(self, workers=None):
        """按 N 分桶时:把各档(链式)程序一次并行编译好(多进程)。"""
        from .driver import compile_many
        if self.backend != "sim" or not self.buckets:
            return
        todo = [b_ for b_ in self.buckets if (id(self.m), self.L, b_, None) not in self.cache]
        texts = [self.m.mlir(b_, self.L) for b_ in todo]
        for b_, text, c in zip(todo, texts, compile_many(texts, self.t, workers=workers)):
            self.cache[(id(self.m), self.L, b_, None)] = (text, c)

    def program(self, N, parents=None):
        key = (id(self.m), self.L, N, tuple(parents) if parents is not None else None)
        if key not in self.cache:
            text = self.m.mlir(N, self.L) if parents is None else self.m.mlir(N, self.L, parents=parents)
            self.cache[key] = (text, compile_mlir(text, self.t) if self.backend == "sim" else None)
        return self.cache[key]

    def forward(self, tokens, anc, visible=None, positions=None, count=True):
        """tokens:N 个新 token;anc[i]:token i 能看到的新 token 下标(含自己);
        visible[i]:token i 能看到的 cache 行(布尔数组),默认是前 length 行;
        positions:各 token 的位置(RoPE 用),默认 length, length+1, ……"""
        N0 = len(tokens)
        if positions is None:
            positions = [self.length + i for i in range(N0)]
        if self.buckets:                               # 补到档位:补的行接在后面,真实的行看不到它们,结果只取前 N0 行
            Nb = next((b_ for b_ in self.buckets if b_ >= N0), N0)
            chain = all(list(a_) == list(range(i + 1)) for i, a_ in enumerate(anc))
            anc = list(anc) + [list(range(i + 1)) if chain else [i] for i in range(N0, Nb)]
            tokens = list(tokens) + [tokens[-1]] * (Nb - N0)
            positions = list(positions) + [positions[-1]] * (Nb - N0)
            if visible is not None:
                visible = list(visible) + [visible[-1]] * (Nb - N0)
        N, Lm = len(tokens), self.m.lmax
        # 带定长状态的模型做树式验证:GDN 的状态、短卷积的窗口要沿父节点走,程序按树的形状编译
        parents = [a_[-2] if len(a_) > 1 else -1 for a_ in anc]
        self._parents = parents
        tree = self.stateful and parents != list(range(-1, N - 1))
        text, c = self.program(N, parents if tree else None)
        mask = np.zeros((N, Lm + N), np.int8)
        for i in range(N):
            mask[i, :Lm] = (np.arange(Lm) < self.length) if visible is None else visible[i]
            for a in anc[i]:
                mask[i, Lm + a] = 1
        inputs = dict(self.static)
        inputs.update(self.m.step_inputs(tokens, positions))
        inputs["mask"] = mask
        inputs.update(self.buf)
        self._lastN = N
        if self.backend == "ref":
            out, cyc = reference_all(text, inputs), 0
        else:
            out, st = run(c, inputs)
            cyc = st.cycles
            if self.check:
                ref = reference_all(text, inputs)
                assert all(np.array_equal(out[k], ref[k]) for k in ref), "模拟芯片与参考实现不一致"
        if count:
            self.cycles += cyc
            self.calls += 1
        new = {nm: out[f"out{1 + j}"] for j, (nm, *_) in enumerate(self.spec)}
        j = 1 + len(self.spec)                         # cache 更新之后的额外输出(如 DFlash 的上下文特征)
        self.extra = []
        while f"out{j}" in out:
            self.extra.append(out[f"out{j}"][:N0])
            j += 1
        logits = decode(out["out"], getattr(self.m, "logits_fmt", "i8"))   # 码字 -> 实数,再取 argmax
        return logits[:N0], new

    def use(self, model):
        """换一个模型变体(同一份 cache,例如 attention sink 那一行用自己的激活 scale),返回原来的。"""
        old = self.m
        self.m, self.static = model, model.weights_for(self.L)
        return old

    def append(self, new, rows):
        """接受本步第 rows 个 token:KV cache 追加这些行;定长状态整体替换;短卷积历史保留最近 K-1 行。"""
        rows = list(rows)
        if self.length + len(rows) > self.m.lmax:
            raise RuntimeError("KV cache 容量不够:增大 lmax")
        for nm, kind, shape, _ in self.spec:
            if kind == "append":
                for j, i in enumerate(rows):
                    self.buf[nm][self.length + j] = new[nm][i]
            elif kind == "state":
                st = np.asarray(new[nm]).reshape(-1, *shape)
                if len(st) == 1:                       # 程序只返回最后的状态:只能整段接受
                    if rows != list(range(self._lastN)):
                        raise NotImplementedError("程序只返回了最后的状态,不能部分回滚")
                    self.buf[nm] = st[0]
                else:                                  # 程序返回每个节点之后的状态:取被接受路径末端节点那份
                    par = getattr(self, "_parents", list(range(-1, len(st) - 1)))
                    if any(par[r] != (rows[j - 1] if j else -1) for j, r in enumerate(rows)):
                        raise ValueError(f"接受的行 {rows} 不是树里从根出发的一条路径")
                    self.buf[nm] = st[rows[-1]]
            else:
                self.buf[nm] = np.concatenate([self.buf[nm], new[nm][rows]])[-shape[0]:]
        self.length += len(rows)

    def save(self, full=False):
        """drafter 回滚用的快照:长度 + 定长状态 / 短卷积历史(KV cache 只靠长度回滚,多出的行由 mask 屏蔽)。
        full:连 KV cache 一起存(树式逐分支起草时,后一个分支会覆盖前一个分支写过的行)。"""
        return self.length, {nm: self.buf[nm].copy() for nm, kind, *_ in self.spec if full or kind != "append"}

    def restore(self, snap):
        self.length, bufs = snap
        for nm, b in bufs.items():
            self.buf[nm] = b.copy()

    def rows_of(self, new, i):
        """取出本步第 i 个 token 的 cache 行(供之后 append_rows 使用;只适用于纯 KV cache 的模型)。"""
        if any(kind != "append" for _, kind, _, _ in self.spec):
            raise NotImplementedError("带定长状态的模型不支持树式回滚")
        return {nm: new[nm][i] for nm, *_ in self.spec}

    def append_rows(self, rows):
        """rows:[rows_of(...) 的结果] 按顺序追加。"""
        for r in rows:
            for nm in r:
                self.buf[nm][self.length] = r[nm]
            self.length += 1

    def prefill(self, prompt):
        """整段 prompt 一次前向(因果 mask),返回第一个生成的 token。不计入 decode 周期。"""
        n = len(prompt)
        logits, kv = self.forward(prompt, [list(range(i + 1)) for i in range(n)], positions=list(range(n)),
                                  count=False)
        self.append(kv, range(n))
        return argmax(logits[-1])


@dataclass
class RunResult:
    tokens: list
    target_cycles: int
    draft_cycles: int
    rounds: int
    accepted: list = field(default_factory=list)       # 每轮生成的 token 数(含 bonus)
    buckets_used: list = field(default_factory=list)   # 每轮选用的验证长度档位(动态分桶时记录)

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
        logits, kv = target.forward([nxt], [[0]])
        target.append(kv, [0])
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
        d, tok, snaps = [], last, []
        for _ in range(k):
            lg, kv = drafter.forward([tok], [[0]])
            drafter.append(kv, [0])
            snaps.append(drafter.save())                  # 处理完第 j 个 token 之后的 drafter(含 GDN 状态)
            tok = argmax(lg[0])
            d.append(tok)
        lg, kv = target.forward([last] + d, [list(range(i + 1)) for i in range(k + 1)])
        preds = [argmax(r) for r in lg]
        n = 0
        while n < k and preds[n] == d[n]:
            n += 1
        new = d[:n] + [preds[n]]
        target.append(kv, range(n + 1))               # 输入 last, d[0..n-1] 的 k/v 有效
        drafter.restore(snaps[min(n + 1, k) - 1])         # drafter 回滚到已接受的部分(KV 靠长度,GDN 状态靠快照)
        if n == k:                                        # 全部接受:补算最后一个草稿 token 的 drafter k/v
            _, kv2 = drafter.forward([d[-1]], [[0]])
            drafter.append(kv2, [0])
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
        lg, kv = drafter.forward([last], [[0]])
        drafter.append(kv, [0])                        # 第 base 行 = last
        top = list(np.argsort(-np.asarray(lg[0], np.float64), kind="stable")[:width])     # logits 已解码成实数
        branches = [[int(c)] for c in top]
        rows = [[] for _ in range(width)]                  # 各分支临时追加的 drafter cache 行
        node_kv = {}
        s1, snaps = drafter.save(full=drafter.stateful), []
        if drafter.stateful:                               # drafter 带定长状态(GDN):各分支从同一个快照出发,逐个分支起草
            for b in range(width):
                drafter.restore(s1)
                sn = []
                for dpt in range(1, depth):
                    lg, kv = drafter.forward([branches[b][-1]], [[0]])
                    drafter.append(kv, [0])
                    sn.append(drafter.save(full=True))     # 处理完本分支第 dpt-1 个 token 之后(连 KV cache)
                    branches[b].append(argmax(lg[0]))
                snaps.append(sn)
        for dpt in range(1, depth if not drafter.stateful else 1):
            vis = []
            for b in range(width):
                v = np.arange(drafter.m.lmax) <= base
                v[rows[b]] = True
                vis.append(v)
            lg, kv = drafter.forward([br[-1] for br in branches], [[b] for b in range(width)], visible=vis,
                                         positions=[base + dpt] * width)
            for b in range(width):
                node_kv[(b, dpt - 1)] = drafter.rows_of(kv, b)
                rows[b].append(drafter.length)
                drafter.append(kv, [b])
                branches[b].append(argmax(lg[b]))
        # 验证整棵树:节点 0 = last;分支 b 的第 i 个节点下标 = 1 + b·depth + i
        toks, anc, pos = [last], [[0]], [target.length]
        for b in range(width):
            for i in range(depth):
                toks.append(branches[b][i])
                anc.append([0] + [1 + b * depth + j for j in range(i + 1)])
                pos.append(target.length + 1 + i)
        lg, kv = target.forward(toks, anc, positions=pos)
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
        target.append(kv, [0] + [1 + b * depth + j for j in range(n)])
        if drafter.stateful:                               # 回到“处理完 last 与被接受的 n 个节点”之后的快照
            m_ = min(n, depth - 1)                         # n == depth 时最后一个节点没处理过,下面补算
            drafter.restore(s1 if m_ == 0 else snaps[b][m_ - 1])
        else:
            # drafter cache 重建:保留 last,再按顺序放回被接受节点的 k/v(最后一个节点若被接受需补算)
            drafter.length = base + 1
            drafter.append_rows([node_kv[(b, j)] for j in range(min(n, depth - 1))])
        if n == depth:
            _, kv2 = drafter.forward([branches[b][-1]], [[0]])
            drafter.append(kv2, [0])
        out += new
        acc.append(len(new))
        last = new[-1]
    return RunResult(out[:n_new], target.cycles, drafter.cycles, len(acc), acc)


class DFlashDrafter:
    """DFlash 块扩散 drafter 的运行时(frontend_dflash.QuantDFlash):
    ctx 程序把新上下文特征算成每层的 K / V,追加进块程序的 cache;块程序一次前向出整块的草稿。"""

    def __init__(self, qd, target: Target = Target(), backend: str = "ref", cache=None):
        self.qd = qd
        self.blk = LM(qd.blk, target=target, backend=backend, cache=cache)
        self.t, self.backend = target, backend
        self.progs = {}
        self.ctx_w = qd.ctx_weights()
        self.reset()

    def reset(self):
        self.blk.reset()
        self.cycles = 0
        self.log = []                                  # [(程序, N)]:按程序统计调用次数(周期数另算)
        self.last_probs = []                           # 最近一轮草稿各位置的置信度 p_i = max softmax(logits_i)

    @property
    def length(self):
        return self.blk.length

    def ctx(self, feat, positions, var=""):
        """feat:[n, 5·d] 特征码字(目标程序按 act["feat"] 写出的 FP8);positions:这些行的位置。"""
        n = len(feat)
        key = (n, var)
        if key not in self.progs:
            text = self.qd.ctx_mlir(n, var)
            self.progs[key] = (text, compile_mlir(text, self.t) if self.backend == "sim" else None)
        text, c = self.progs[key]
        inputs = dict(self.ctx_w)
        inputs.update(self.qd.ctx_inputs(feat, list(positions)))
        if self.backend == "ref":
            out = reference_all(text, inputs)
        else:
            out, st = run(c, inputs)
            self.cycles += st.cycles
        L0 = self.blk.length
        if L0 + n > self.qd.blk.lmax:
            raise RuntimeError("drafter 的上下文 cache 容量不够:增大 lmax")
        for l in range(self.qd.S.n_layers):
            for j, nm in ((2 * l, f"kcL{l}"), (2 * l + 1, f"vcL{l}")):
                self.blk.buf[nm][L0:L0 + n] = out["out" if j == 0 else f"out{j}"]
        self.blk.length += n
        self.log.append(("ctx" + var, n))

    def draft(self, anchor, start, return_probs: bool = False, temp: float = 1.0):
        """锚点 token(位置 start)+ mask 组成一块,块内双向注意力;返回 block-1 个草稿 token。
        return_probs=True 时额外返回每个草稿位置的置信度 p_i(用于按置信度动态选择验证档位)。"""
        B, mk = self.qd.cfg.block, self.qd.cfg.mask_id
        lg, _ = self.blk.forward([anchor] + [mk] * (B - 1), [list(range(B))] * B,
                                 positions=list(range(start, start + B)))
        self.cycles += self.blk.cycles
        self.blk.cycles = 0
        self.log.append(("blk", B))
        scale = float(self.qd.blk.act.get("logits", 1.0)) if isinstance(getattr(self.qd.blk, "act", None), dict) else 1.0
        probs = draft_confidence(lg[1:] * scale, temp=temp)
        self.last_probs = probs
        toks = [argmax(r) for r in lg[1:]]
        return (toks, probs) if return_probs else toks


def spec_dflash(target: LM, drafter: DFlashDrafter, prompt, n_new, sink=None, eos=None,
                bucket_costs: dict | None = None, min_conf: float | None = None, temp: float = 1.0) -> RunResult:
    """DFlash:drafter 一次前向起草 block-1 个 token,目标模型一次验证整块(锚点 + 草稿,因果),按前缀接受。
    目标模型的程序要带 hidden_out(返回各特征层的输出);被接受的行的特征交给 drafter 的 ctx 程序。
    sink:首 token(attention sink,激活比其余 token 大两三个数量级)单独用的目标模型变体,与 drafter 的 "s" 档配对。
    动态验证分桶:当 target.buckets 非空或显式给出 bucket_costs 时,每轮按 drafter 置信度结合
    specdec.select_verify_bucket / best_bucket 选择验证档位 n_ver(如 N=4/8/16),只验证前 n_ver 个 token
    ([last] + d[:n_ver-1]),输出仍与逐 token 贪心完全一致。"""
    target.reset()
    drafter.reset()
    B = drafter.qd.cfg.block
    feats = lambda: np.concatenate(target.extra, axis=1)          # noqa: E731
    costs = None
    if bucket_costs is not None:
        costs = {int(k): float(v) for k, v in bucket_costs.items() if 1 <= int(k) <= B}
    elif target.buckets:
        bks = [b for b in target.buckets if 1 <= b <= B]
        if bks:
            if target.backend == "sim":
                d_cyc = drafter.blk.program(B)[1].sched.makespan
                costs = {b: float(d_cyc + target.program(b)[1].sched.makespan) for b in bks}
            else:
                costs = {b: 1.0 + 0.08 * b for b in bks}
    rest = list(prompt)
    if sink is not None:
        main = target.use(sink)
        _, kv = target.forward(rest[:1], [[0]], count=False)
        target.append(kv, [0])
        drafter.ctx(feats(), [0], var="s")
        target.use(main)
        rest = rest[1:]
    base, n = target.length, len(rest)
    lg, kv = target.forward(rest, [list(range(i + 1)) for i in range(n)], count=False)
    target.append(kv, range(n))
    drafter.ctx(feats(), range(base, base + n))
    drafter.cycles, drafter.log = 0, []                           # prefill 不计
    last, start = argmax(lg[-1]), len(prompt)
    out, acc, used_buckets = [last], [], []
    while len(out) < n_new and not (eos is not None and eos in out):
        d, probs = drafter.draft(last, start, return_probs=True, temp=temp)
        n_ver = select_verify_bucket(probs, costs, min_conf=min_conf) if costs else B
        d_ver = d[:n_ver - 1]
        lg, kv = target.forward([last] + d_ver, [list(range(i + 1)) for i in range(n_ver)])
        preds = [argmax(r) for r in lg]
        n = 0
        while n < n_ver - 1 and preds[n] == d_ver[n]:
            n += 1
        new = d_ver[:n] + [preds[n]]
        target.append(kv, range(n + 1))
        drafter.ctx(feats()[:n + 1], range(start, start + n + 1))
        start += n + 1
        out += new
        acc.append(len(new))
        used_buckets.append(n_ver)
        last = new[-1]
    if eos is not None and eos in out:
        out = out[:out.index(eos) + 1]
    return RunResult(out[:n_new], target.cycles, drafter.cycles, len(acc), acc, buckets_used=used_buckets)
