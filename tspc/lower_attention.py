"""tsp.attention 的降级(decode / 投机解码验证:B 个新 token 对 L = Lc + B 个位置做注意力)。

数据布局
  * KV cache 按自然布局存:每个位置一行(lane = kv 维度)。新 token 的 k/v 就是 K/V 投影的输出向量,
    直接当作第 Lc+b 行使用 —— “追加”不需要任何搬运
  * 分数用转置布局:每个位置 n 一个向量,lane j = b·H + h(所有 query 并排)

四步
  A. 构造 q 权重:对每个 kv 维度分块 kt,用 SXM 置换把每个 query 的 q 放到它所属 kv head 的 lane 上
     (GQA:不匹配的 head 为 0,即块对角),写进转置器,读出的列就是权重行,装进 MXM plane kt
  B. softmax 三遍(每遍重算 QKᵀ:K 的第 n 行流过各 plane,一拍得到位置 n 对全部 query 的分数):
     smax 求最大值 -> ssum 求指数和 -> sprob 得到 int8 概率(写回 SRAM,每个位置一行)
     全部是 VXM 上逐 lane 的 float32 运算,不需要跨 lane 规约
  C. AV:概率按 320 个位置一块经 SXM 转置成“每个 query 一个向量”,V 的行装进 MXM,累加得到输出
  D. 拼回自然布局:各 head 的输出经 SXM 置换移到 [B, H·hd] 中自己的位置,VXM 把互不重叠的部分相加
限制:B·H ≤ 320;KV·hd ≤ 4×320(每个 kv 分块占一个 MXM plane);整层放在一颗芯片上。
"""
from xdsl.dialects.builtin import DenseArrayBase, i32

from dataclasses import dataclass

from .numerics import shard_ranges

from .dialect import (
    ActivateOp, InstallOp, MatvecOp, MatvecOutOp, PermOp, ReadIndOp, ReadOp, SparseAttentionOp, TEmitOp, TLoadOp,
    WriteOp,
)


@dataclass(frozen=True)
class Ind:
    """间接地址:base + idx[reg]·stride(索引寄存器由 tsp.route 写入)。"""
    base: int
    stride: int
    reg: int


class AttentionLoweringError(Exception):
    pass


def cdiv(a, b):
    return -(-a // b)


def _perm(lst):
    return DenseArrayBase.from_list(i32, [int(x) for x in lst])


def kv_ops(op):
    """(k_cache, v_cache, k_new, v_new, kv_heads):稀疏注意力是 MQA,K、V 取同一张量。"""
    if isinstance(op, SparseAttentionOp):
        return op.k_cache, op.k_cache, op.k_new, op.k_new, 1
    return op.k_cache, op.v_cache, op.k_new, op.v_new, op.kv_heads.value.data


def attn_dims(op, q_act):
    H, hd = op.heads.value.data, op.head_dim.value.data
    KVH = kv_ops(op)[4]
    Lc = list(op.k_cache.type.get_shape())[0]
    return H, KVH, hd, Lc, q_act.B


def n_shards(op) -> int:
    s = getattr(op, "seq_shards", None)
    return s.value.data if s is not None else 1


def head_shards(op) -> int:
    """按 head 切的组数(省略 = 1)。"""
    s = getattr(op, "head_shards", None)
    return s.value.data if s is not None else 1


def head_chips(n, G):
    if G > len(n.chips):
        raise AttentionLoweringError(f"按 head 切成 {G} 组,但这一层只有 {len(n.chips)} 颗芯片")
    return n.chips[:G]


def head_group_cols(op, g, G):
    """第 g 组 head 用到的列:(q 列区间, kv 列区间)。"""
    H, hd = op.heads.value.data, op.head_dim.value.data
    KVH = kv_ops(op)[4]
    Hg, grp = H // G, H // KVH
    h0 = g * Hg
    return (h0 * hd, (h0 + Hg) * hd), ((h0 // grp) * hd, ((h0 + Hg - 1) // grp + 1) * hd)


def attn_prefix(op) -> int:
    """稀疏注意力:排在最前面、经索引寄存器间接取的压缩行数 k。"""
    return list(op.sel.type.get_shape())[1] if isinstance(op, SparseAttentionOp) else 0


def shard_chips(n, S):
    if S > len(n.chips):
        raise AttentionLoweringError(f"序列并行要分 {S} 段,但这一层只有 {len(n.chips)} 颗芯片")
    return n.chips[:S]


def attn_needs(L, n, t):
    """需求分析:q 要在每颗参与的芯片上、用到的各侧都有一份;新 token 的 k/v 第 kt 块放在
    持有该位置的芯片、plane kt 那一侧。"""
    op = n.op
    _, _, kn_v, vn_v, _ = kv_ops(op)
    q, kn, vn = L.acts[op.q], L.acts[kn_v], L.acts[vn_v]
    H, KVH, hd, Lc, B = attn_dims(op, q)
    KT = cdiv(KVH * hd, t.vl)
    G = head_shards(op)
    if G > 1:                                         # 按 head 切:第 g 组只要自己那几个 head 的 q 列、kv 列
        V, S = t.vl, n_shards(op)                     # 每组再按位置切 S 段:q 在组内每颗芯片上都要,新 k/v 只在持有新位置的那段
        ranges = shard_ranges(attn_prefix(op) + Lc + B, S)
        for g in range(G):
            cg = n.chips[g * S:(g + 1) * S]
            (q0, q1), (k0, k1) = head_group_cols(op, g, G)
            kts = [kt for kt in range(KT) if kt * V < k1 and (kt + 1) * V > k0]
            sides = {t.plane_side(kt) for kt in kts}
            for b in range(B):
                for c in cg:
                    for qt in range(q.T):
                        if qt * V < q1 and (qt + 1) * V > q0:
                            for s in sides:
                                q.needs[(b, qt)].add((c, s))
                p = attn_prefix(op) + Lc + b
                c = cg[next(i for i, (lo, hi) in enumerate(ranges) if lo <= p < hi)]
                for kt in kts:
                    kn.needs[(b, kt)].add((c, t.plane_side(kt)))
                    vn.needs[(b, kt)].add((c, t.plane_side(kt)))
        return
    S = n_shards(op)
    chips = shard_chips(n, S)
    pre = attn_prefix(op)
    ranges = shard_ranges(pre + Lc + B, S)
    sides = {t.plane_side(kt) for kt in range(KT)}
    for b in range(B):
        for c in chips:
            for qt in range(q.T):
                for s in sides:
                    q.needs[(b, qt)].add((c, s))
        p = pre + Lc + b
        c = chips[next(i for i, (lo, hi) in enumerate(ranges) if lo <= p < hi)]
        for kt in range(KT):
            kn.needs[(b, kt)].add((c, t.plane_side(kt)))
            vn.needs[(b, kt)].add((c, t.plane_side(kt)))


def lower_attention(L, n):
    t, V = L.t, L.V
    op = n.op
    kc_v, vc_v, kn_v, vn_v, _ = kv_ops(op)
    q, kn, vn, out = (L.acts[v] for v in (op.q, kn_v, vn_v, n.res))
    H, KVH, hd, Lc, B = attn_dims(op, q)
    grp = H // KVH
    kvd = KVH * hd
    sparse = isinstance(op, SparseAttentionOp)
    pre, reg0 = 0, 0                    # 稀疏注意力:排在最前面、经索引寄存器间接取的 k 行
    if sparse:
        reg0, pre = L.idx_regs[op.sel]
    NL = pre + Lc + B                   # 总位置数
    J = B * H
    QG = [(j0, min(J, j0 + V)) for j0 in range(0, J, V)]     # query(lane j = b·H + h)按 320 个一组
    if sparse:                          # 稀疏注意力:每个 token 选的行不同,每个 token 一组
        if H > V:
            raise AttentionLoweringError("稀疏注意力:head 数超过 320")
        QG = [(b * H, (b + 1) * H) for b in range(B)]
    KT = cdiv(kvd, V)
    S = n_shards(op)
    if H % KVH:
        raise AttentionLoweringError("heads 必须是 kv_heads 的整数倍")
    if KT > t.n_planes:
        raise AttentionLoweringError(f"kv 维度 {kvd} 超过 {t.n_planes}×{V}")
    if S > NL:
        raise AttentionLoweringError(f"序列并行分 {S} 段,但只有 {NL} 个位置")
    kc_name, vc_name, mask_name = (L.names[v] for v in (kc_v, vc_v, op.mask))
    sqk, sout = op.scale_qk.value.data, op.scale_out.value.data
    from .lowering import Act, fmt_of, _f
    from .numerics import UNIT_SHIFT
    fq, fk, fv, fo = fmt_of(op.q), fmt_of(kc_v), fmt_of(vc_v), fmt_of(n.res)
    ush_qk, ush_v = UNIT_SHIFT[fq] + UNIT_SHIFT[fk], UNIT_SHIFT[fv]
    side = t.plane_side
    sxm = lambda p: "SXM_W" if side(p) == "W" else "SXM_E"        # noqa: E731
    emit, alloc = L.emit, L.alloc
    # K 与 V 是同一个张量(MLA 吸收形式:KV cache 每个位置只存一份潜向量,所有 head 共享)时只存一份
    alias = kc_v is vc_v and kn_v is vn_v

    def core(c, plist, dest, lse_dest, hs=None, only=None):
        """在芯片 c 上对位置 plist(全局位置号)做两遍 softmax 注意力,结果投递到 dest。
        lse_dest 不为 None 时,再把每个 query 的 lse = m + ln(Σe/127) 按 4 个字节平面投递出去(序列并行合并用)。
        hs = (h0, Hg):只算第 h0 ~ h0+Hg-1 个 head(按 head 切;须是整组 kv head),输出 tile 只含这些 head 的列,
        只投递到 only 里的芯片。"""
        h0, Hg = hs if hs is not None else (0, H)
        J = B * Hg
        QG = [(j0, min(J, j0 + V)) for j0 in range(0, J, V)]
        if sparse:
            QG = [(b * Hg, (b + 1) * Hg) for b in range(B)]
        # 这组 head 用到的 kv 列(整组 kv head)落在哪几个 kv 分块里;每个分块占一个 MXM plane
        kc0, kc1 = (h0 // grp) * hd, ((h0 + Hg - 1) // grp + 1) * hd
        kts = [kt for kt in range(KT) if kt * V < kc1 and (kt + 1) * V > kc0]
        NLc = len(plist)
        NB = cdiv(NLc, V)

        def read(loc):
            s_, a_ = loc
            if isinstance(a_, Ind):
                return emit(ReadIndOp(s_, a_.base, a_.stride, a_.reg, V, chip=c)).res
            return emit(ReadOp(s_, a_, V, chip=c)).res

        def distinct(locs, sides):
            """同一刚性组里多个读如果落在同一个 slice(读口冲突且必须同拍发出),先把冲突的搬到别的 slice。"""
            used, out_ = set(), []
            for loc, sd in zip(locs, sides):
                if loc[0] in used:
                    s2, a2 = alloc.alloc(c, sd, avoid=used)
                    emit(WriteOp(L.vxm([read(loc)], "copy", c), s2, a2, chip=c))
                    loc = (s2, a2)
                used.add(loc[0])
                out_.append(loc)
            return out_

        # ---------- 数据摆放(行号 li 是本段内的局部位置) ----------
        mask_loc, krow, vrow = {}, {}, {}
        zero = {}
        for sd in "WE":
            zero[sd] = alloc.alloc(c, sd)
            L.preload(c, *zero[sd], "__zero__", (0, 0), xform="zero")
        cbase = {}
        if sparse and any(p < pre for p in plist):    # 压缩 cache:每个 kv 分块的所有行放在同一 slice 的连续地址上
            Sc = list(op.ck.type.get_shape())[0]
            for kt in kts:
                cbase[kt] = alloc.alloc(c, side(kt), n=Sc)
                for r in range(Sc):
                    L.preload(c, cbase[kt][0], cbase[kt][1] + r, L.names[op.ck], (r, kt))
        avoid = {cbase[kt][0] for kt in cbase}
        for li, p in enumerate(plist):
            s, a = alloc.alloc(c, "W", avoid=avoid)
            mask_loc[(0, li)] = (s, a)
            L.preload(c, s, a, mask_name, (p, 0), xform=f"maskT:{Hg}")
            used = {s}
            for g in range(1, len(QG)):              # query 超过 320 个时,每组一份 mask 的转置布局
                mask_loc[(g, li)] = alloc.alloc(c, "W", avoid=avoid)
                L.preload(c, *mask_loc[(g, li)], mask_name, (p, 0), xform=f"maskT:{Hg}:{QG[g][0]}")
            for kt in kts:
                if p < pre:
                    krow[(li, kt)] = vrow[(li, kt)] = (cbase[kt][0], Ind(cbase[kt][1], 1, (reg0 + p) % t.n_idx_regs))
                elif p < pre + Lc:
                    s2, a2 = alloc.alloc(c, side(kt), avoid=used)
                    used.add(s2)
                    krow[(li, kt)] = (s2, a2)
                    L.preload(c, s2, a2, kc_name, (p - pre, kt))
                    if alias:
                        vrow[(li, kt)] = (s2, a2)
                        continue
                    s3, a3 = alloc.alloc(c, side(kt))
                    vrow[(li, kt)] = (s3, a3)
                    L.preload(c, s3, a3, vc_name, (p - pre, kt))
                else:
                    krow[(li, kt)] = kn.loc[(c, side(kt), p - pre - Lc, kt)]
                    vrow[(li, kt)] = vn.loc[(c, side(kt), p - pre - Lc, kt)]

        def chunks_of(j):
            g = (h0 + j % Hg) // grp
            return [vt for vt in kts if g * hd < (vt + 1) * V and (g + 1) * hd > vt * V]

        free = [p_ for p_ in range(t.n_planes) if p_ not in kts]
        P1 = free[0] if free else 0                 # 全 1 矩阵用空闲的 plane;kv 占满 4 个 plane 时借用 plane 0
        lbase = L.vslot
        L.vslot += J
        oj_loc = {}
        for gi, (j0, j1) in enumerate(QG):          # query 按 320 个一组:每组各自构造 q 权重、走两遍 softmax、做 AV
            # ---------- A. 构造 q 权重并装进 MXM ----------
            for kt in kts:
                u, first = sxm(kt), True
                for j in range(j0, j1):
                    b, hh = divmod(j, Hg)
                    h = h0 + hh
                    g = h // grp
                    d0, d1 = max(0, kt * V - g * hd), min(hd, (kt + 1) * V - g * hd)
                    if d0 >= d1:
                        continue                             # 这个 query 的 kv head 不在本分块里:整行为 0
                    tiles = sorted({(h * hd + d) // V for d in range(d0, d1)})
                    perm = [-1] * V
                    for d in range(d0, d1):
                        ql = h * hd + d
                        perm[g * hd + d - kt * V] = tiles.index(ql // V) * V + ql % V
                    locs = distinct([q.loc[(c, side(kt), b, qt)] for qt in tiles], [side(kt)] * len(tiles))
                    emit(TLoadOp([read(lc) for lc in locs], u, j - j0, _perm(perm), first, chip=c))
                    first = False
                for r in range(V):                           # 转置器的第 r 列 = 权重第 r 行
                    col = emit(TEmitOp(u, r, V, chip=c))
                    emit(InstallOp(col.res, kt, r, chip=c, fmt=fq))
                emit(ActivateOp(kt, chip=c))

            if sparse:                               # 这组(第 gi 个 token)经自己那段索引寄存器取压缩行
                for li, p in enumerate(plist):
                    if p < pre:
                        for kt in kts:
                            krow[(li, kt)] = vrow[(li, kt)] = (cbase[kt][0], Ind(cbase[kt][1], 1,
                                                                               (reg0 + gi * pre + p) % t.n_idx_regs))
            # ---------- B. softmax 两遍:smax 求最大值;sexp 产出未归一化的权重 e = rint(127·exp(z - m)) ----------
            slot = L.vslot
            L.vslot += 1
            pt_loc = {}
            blocs = {li: distinct([krow[(li, kt)] for kt in kts] + [mask_loc[(gi, li)]],
                                  [side(kt) for kt in kts] + ["W"]) for li in range(NLc)}
            for fn in ("smax", "sexp"):
                for li in range(NLc):
                    locs = blocs[li]
                    parts = [emit(MatvecOutOp(read(locs[i]), kt, 0, True, V, chip=c, fmt=fk)).res for i, kt in enumerate(kts)]
                    ins = parts + [read(locs[-1])]
                    kw = dict(scale=sqk, slot=slot, nparts=len(kts), masked=True, ush=ush_qk or None, first=(li == 0))
                    if fn == "sexp":
                        v = L.vxm(ins, "sexp", c, **kw)
                        pt_loc[li] = alloc.alloc(c, "W")
                        emit(WriteOp(v, *pt_loc[li], chip=c))
                    else:
                        L.vxm(ins, fn, c, result=False, **kw)

            # ---------- C. 转置权重 + AV;l = Σe 由全 1 矩阵求和,AV 之后归一化 ----------
            pj_loc = {}
            for nb in range(NB):
                for li in range(nb * V, min(NLc, (nb + 1) * V)):
                    emit(TLoadOp([read(pt_loc[li])], "SXM_W", li - nb * V, None, li == nb * V, chip=c))
                for j in range(j0, j1):
                    col = emit(TEmitOp("SXM_W", j - j0, V, chip=c))
                    for sd in sorted({side(vt) for vt in chunks_of(j)} | {side(P1)}):
                        pj_loc[(j, nb, sd)] = alloc.alloc(c, sd)
                        emit(WriteOp(col.res, *pj_loc[(j, nb, sd)], chip=c))
            # l_j = Σ_p e_j[p]:每个 query 的权重向量乘全 1 矩阵,每个 lane 都得到这个和(精确整数),存进 VXM slot
            ones, used1 = [], set()
            for _ in range(min(8, t.install_rows_per_cycle)):
                s1, a1 = alloc.alloc(c, side(P1), avoid=used1)
                used1.add(s1)
                ones.append((s1, a1))
                L.preload(c, s1, a1, "__ones__", (0, 0), xform="ones")
            for r in range(V):
                emit(InstallOp(read(ones[r % len(ones)]), P1, r, chip=c))
            emit(ActivateOp(P1, chip=c))
            for j in range(j0, j1):
                for nb in range(NB):
                    x = read(pj_loc[(j, nb, side(P1))])
                    if nb < NB - 1:
                        emit(MatvecOp(x, P1, j - j0, nb == 0, chip=c))
                        continue
                    ls = emit(MatvecOutOp(x, P1, j - j0, nb == 0, V, chip=c)).res
                    L.vxm([ls], "lsum", c, result=False, slot=lbase + j)
            for vt in kts:
                js = [j for j in range(j0, j1) if vt in chunks_of(j)]
                for nb in range(NB):
                    for r in range(V):
                        li = nb * V + r
                        rd = read(vrow[(li, vt)] if li < NLc else zero[side(vt)])
                        emit(InstallOp(rd, vt, r, chip=c, fmt=fv))
                    emit(ActivateOp(vt, chip=c))
                    for j in js:
                        x = read(pj_loc[(j, nb, side(vt))])
                        if nb < NB - 1:
                            emit(MatvecOp(x, vt, j - j0, nb == 0, chip=c))
                            continue
                        mv = emit(MatvecOutOp(x, vt, j - j0, nb == 0, V, chip=c))
                        oj_loc[(j, vt)] = alloc.alloc(c, "W")
                        emit(WriteOp(L.vxm([mv.res], "anorm", c, slot=lbase + j, scale=sout, fo=_f(fo),
                                           ush=ush_v or None), *oj_loc[(j, vt)], chip=c))
            if lse_dest is not None:                 # 本段这组 query 的 lse(float32)拆成 4 个字节平面送去合并
                for byte in range(4):
                    L.deliver(lambda byte=byte, slot=slot: L.vxm([], "lsep", c, slot=slot, dim=byte),
                              lse_dest, byte, gi, c)


        # ---------- D. 拼回自然布局 [B, H·hd] ----------
        for b in range(B):
            for ot in range(out.T):
                srcs = {}
                for i in range(V):
                    gl = ot * V + i
                    if gl >= H * hd:
                        break
                    h, d = divmod(gl, hd)
                    if not h0 <= h < h0 + Hg:                # 按 head 切:别的 head 的列留 0
                        continue
                    kl = (h // grp) * hd + d
                    srcs.setdefault((b * Hg + h - h0, kl // V), {})[i] = kl % V
                if not srcs:
                    continue
                keys = sorted(srcs)
                cap = t.sxm_perms_per_cycle
                partial = None                       # 来源多于每拍置换数时分几轮:前几轮的部分和先写回 SRAM
                while keys:
                    chunk, keys = keys[:cap], keys[cap:]
                    locs = distinct([oj_loc[k] for k in chunk] + ([partial] if partial else []),
                                    ["W"] * (len(chunk) + (1 if partial else 0)))
                    perms = []
                    for k, lc in zip(chunk, locs):
                        pm = [-1] * V
                        for i, o in srcs[k].items():
                            pm[i] = o
                        perms.append(emit(PermOp([read(lc)], "SXM_W", _perm(pm), V, chip=c)).res)
                    if partial:
                        perms.append(read(locs[-1]))
                    if keys:
                        partial = alloc.alloc(c, "W")
                        emit(WriteOp(L.vxm(perms, "sum", c), *partial, chip=c))
                        continue
                    L.deliver(lambda perms=perms: L.vxm(perms, "sum", c), dest, b, ot, c, only)

    def sp_group(chips_s, hs, reps, extern, lane_ok):
        _sp_group_impl(L, n, core, out, B, H, hd, NL, V, t, fo, chips_s, hs, reps, extern, lane_ok, sparse)

    G = head_shards(op)
    if G > 1 and sparse:
        raise AttentionLoweringError("按 head 切暂不能与稀疏注意力同时用")
    Hg = H // G
    if G > 1 and (H % G or Hg % grp):
        raise AttentionLoweringError(f"按 head 切成 {G} 组:每组必须是整组 kv head(heads={H}, kv_heads={KVH})")
    if G > 1 and S == 1:                              # 只按 head 切:第 g 组 head 在 chips[g] 上对全部位置做注意力
        hchips = head_chips(n, G)
        for g in range(G):
            core(hchips[g], list(range(NL)), out, None, hs=(g * Hg, Hg), only={hchips[g]})
        return
    if S == 1:
        core(n.chips[0], list(range(NL)), out, None)
        return
    if S > t.sxm_perms_per_cycle:
        raise AttentionLoweringError(f"序列并行 {S} 段超过 SXM 每拍置换数")
    if G * S > len(n.chips):
        raise AttentionLoweringError(f"按 head 切 {G} 组 × 序列并行 {S} 段需要 {G * S} 颗芯片,这一层只有 {len(n.chips)} 颗")
    users = {c for need in out.needs.values() for c, _ in need}
    if G == 1:                                        # 纯序列并行:合并在每颗要用输出的芯片上各做一遍,投递全部列
        chips = shard_chips(n, S)
        reps = [c for c in n.chips if c in users] or [chips[0]]
        sp_group(chips, (0, H), reps, users - set(reps), lambda c0, gl: True)
        return
    # 按 head 切 G 组 × 每组序列并行 S 段:第 g 组在 chips[g·S .. g·S+S-1] 上;组内合并,每颗芯片只投递本组列的 1/S
    # (o_proj 按 k_block = 本组列数 / S 行切分,正好用到这一段;其余列为 0,部分和精确)
    sub = Hg * hd // S
    if Hg * hd % S:
        raise AttentionLoweringError(f"按 head 切 × 序列并行:每组的 {Hg * hd} 列分不成 {S} 段")
    for g in range(G):
        cg = n.chips[g * S:(g + 1) * S]
        lo0 = g * Hg * hd
        sp_group(cg, (g * Hg, Hg), list(cg), set(),
                 lambda c0, gl, cg=cg, lo0=lo0: lo0 + cg.index(c0) * sub <= gl < lo0 + (cg.index(c0) + 1) * sub)


def _sp_group_impl(L, n, core, out, B, H, hd, NL, V, t, fo, chips_s, hs, reps, extern, lane_ok, sparse=False):
    """序列并行(可只算一组 head):位置均分到 chips_s,第 i 段在 chips_s[i] 上算;各段输出与 lse 送到 reps,
    每个 rep 合并一份,只投递 lane_ok(rep, 列号) 为真的列(其余列的合并权重为 0,输出 0)。"""
    from .lowering import Act, _f
    emit, alloc = L.emit, L.alloc
    h0, Hg = hs
    Sx = len(chips_s)
    Jg = B * Hg
    QGg = [(j0, min(Jg, j0 + V)) for j0 in range(0, Jg, V)]       # 与 core 里的分组一致
    if sparse:
        QGg = [(b * Hg, (b + 1) * Hg) for b in range(B)]
    otiles = [ot for ot in range(out.T) if ot * V < (h0 + Hg) * hd and (ot + 1) * V > h0 * hd]
    parts, lses = [], []
    for i, (lo, hi) in enumerate(shard_ranges(NL, Sx)):
        ci = chips_s[i]
        part = Act(f"{out.name}_sp{h0}_{i}", B, out.N)
        part.prod = (lambda ci: lambda tt: ci)(ci)
        for b in range(B):
            for ot in otiles:
                part.needs[(b, ot)] = {(r, "W") for r in reps}
                for r in reps:
                    part.loc[(r, "W", b, ot)] = alloc.alloc(r, "W")
        lse = Act(f"{out.name}_lse{h0}_{i}", 4, Jg)
        lse.prod = part.prod
        for byte in range(4):
            for gi in range(len(QGg)):               # 每组 query 一个 tile
                lse.needs[(byte, gi)] = {(r, "W") for r in reps}
                for r in reps:
                    lse.loc[(r, "W", byte, gi)] = alloc.alloc(r, "W")
        core(ci, list(range(lo, hi)), part, lse, hs=hs)
        parts.append(part)
        lses.append(lse)

    for ri, c0 in enumerate(reps):
        only = ({c0} | extern) if ri == 0 else {c0}

        def read0(loc, c0=c0):
            return emit(ReadOp(*loc, V, chip=c0)).res

        def dist0(locs, c0=c0):
            return L.distinct(c0, locs, ["W"] * len(locs))

        # 合并权重:M = max_i lse_i,s = Σ exp(lse_i - M),w_i = rint(127·exp(lse_i - M)/s)(每个 query 一个 lane,每组一个 tile)
        wloc = {}
        for gi in range(len(QGg)):
            slot = L.vslot
            L.vslot += 1
            locs = dist0([ls.loc[(c0, "W", byte, gi)] for ls in lses for byte in range(4)])
            L.vxm([read0(l) for l in locs], "spm", c0, result=False, slot=slot, alus=min(3 * Sx, t.vxm_alus))
            for i, ls in enumerate(lses):
                locs = dist0([ls.loc[(c0, "W", byte, gi)] for byte in range(4)])
                w = L.vxm([read0(l) for l in locs], "spw", c0, slot=slot, alus=3)
                wloc[(i, gi)] = alloc.alloc(c0, "W")
                emit(WriteOp(w, *wloc[(i, gi)], chip=c0))
        for b in range(B):
            for ot in otiles:
                if not any(c in only for c, _ in out.needs[(b, ot)]):
                    continue
                # 输出 lane (h, d) 用 query j = b·Hg + (h - h0) 的权重:SXM 把权重从 lane j 广播过去;
                # 不属于本组 head、或这个 rep 不投递的列,权重置 0(输出 0)
                js = []
                for i in range(V):
                    gl = ot * V + i
                    h = gl // hd
                    js.append(b * Hg + h - h0 if gl < H * hd and h0 <= h < h0 + Hg and lane_ok(c0, gl) else -1)
                if all(j < 0 for j in js):
                    continue
                gs = sorted({j // V for j in js if j >= 0})          # 这个输出 tile 用到哪几组 query 的权重
                perm = [gs.index(j // V) * V + j % V if j >= 0 else -1 for j in js]
                locs = dist0([parts[i].loc[(c0, "W", b, ot)] for i in range(Sx)] + [wloc[(i, g)] for i in range(Sx) for g in gs])
                ys = [read0(l) for l in locs[:Sx]]
                wl = locs[Sx:]
                ws = [emit(PermOp([read0(l) for l in wl[i * len(gs):(i + 1) * len(gs)]], "SXM_W", _perm(perm), V,
                                   chip=c0)).res for i in range(Sx)]
                # 合并只算一次、先写进 SRAM,再用廉价的 copy 投递(投递往东西两侧各要一条 VXM 指令,
                # 合并本身占满 16 个 ALU,两份同拍会超过容量)
                tmp = alloc.alloc(c0, "W")
                emit(WriteOp(L.vxm(ys + ws, "spcomb", c0, fa=_f(fo), fo=_f(fo), alus=min(2 * Sx, t.vxm_alus)), *tmp, chip=c0))
                L.deliver(lambda tmp=tmp, c0=c0: L.vxm([read0(tmp, c0)], "copy", c0), out, b, ot, c0, only)
