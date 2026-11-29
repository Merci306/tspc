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


def attn_needs(L, n, t):
    """需求分析:q 要在用到的各侧都有一份;新 token 的 k/v 第 kt 块放在 plane kt 那一侧。"""
    op = n.op
    _, _, kn_v, vn_v, _ = kv_ops(op)
    q, kn, vn = L.acts[op.q], L.acts[kn_v], L.acts[vn_v]
    H, KVH, hd, Lc, B = attn_dims(op, q)
    KT = cdiv(KVH * hd, t.vl)
    c = n.chips[0]
    sides = {t.plane_side(kt) for kt in range(KT)}
    for b in range(B):
        for qt in range(q.T):
            for s in sides:
                q.needs[(b, qt)].add((c, s))
        for kt in range(KT):
            kn.needs[(b, kt)].add((c, t.plane_side(kt)))
            vn.needs[(b, kt)].add((c, t.plane_side(kt)))


def lower_attention(L, n):
    t, V = L.t, L.V
    op, c = n.op, n.chips[0]
    kc_v, vc_v, kn_v, vn_v, _ = kv_ops(op)
    q, kn, vn, out = (L.acts[v] for v in (op.q, kn_v, vn_v, n.res))
    H, KVH, hd, Lc, B = attn_dims(op, q)
    grp = H // KVH
    kvd = KVH * hd
    sparse = isinstance(op, SparseAttentionOp)
    pre = 0                             # 稀疏注意力:排在最前面、经索引寄存器间接取的 k 行
    if sparse:
        reg0, pre = L.idx_regs[op.sel]
        if B != 1:
            raise AttentionLoweringError("稀疏注意力目前要求 B = 1(每个 query 各自选行)")
    NL = pre + Lc + B                   # 总位置数
    J = B * H
    KT = cdiv(kvd, V)
    NB = cdiv(NL, V)
    if H % KVH:
        raise AttentionLoweringError("heads 必须是 kv_heads 的整数倍")
    if J > V:
        raise AttentionLoweringError(f"B·H = {J} 超过 {V}(需要按 query 分块,尚未实现)")
    if KT > t.n_planes:
        raise AttentionLoweringError(f"kv 维度 {kvd} 超过 {t.n_planes}×{V}")
    kc_name, vc_name, mask_name = (L.names[v] for v in (kc_v, vc_v, op.mask))
    sqk, sout = op.scale_qk.value.data, op.scale_out.value.data
    from .lowering import fmt_of, _f
    from .numerics import UNIT_SHIFT
    fq, fk, fv, fo = fmt_of(op.q), fmt_of(kc_v), fmt_of(vc_v), fmt_of(n.res)
    ush_qk, ush_v = UNIT_SHIFT[fq] + UNIT_SHIFT[fk], UNIT_SHIFT[fv]
    side = t.plane_side
    sxm = lambda p: "SXM_W" if side(p) == "W" else "SXM_E"        # noqa: E731
    emit, alloc = L.emit, L.alloc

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

    # ---------- 数据摆放 ----------
    mask_loc, krow, vrow = {}, {}, {}
    zero = {}
    for sd in "WE":
        zero[sd] = alloc.alloc(c, sd)
        L.preload(c, *zero[sd], "__zero__", (0, 0), xform="zero")
    # K 与 V 是同一个张量(MLA 吸收形式:KV cache 每个位置只存一份潜向量,所有 head 共享)时只存一份
    alias = kc_v is vc_v and kn_v is vn_v
    cbase = {}
    if sparse:                          # 压缩 cache:每个 kv 分块的所有行放在同一 slice 的连续地址上(便于间接寻址)
        S = list(op.ck.type.get_shape())[0]
        for kt in range(KT):
            cbase[kt] = alloc.alloc(c, side(kt), n=S)
            for r in range(S):
                L.preload(c, cbase[kt][0], cbase[kt][1] + r, L.names[op.ck], (r, kt))
    avoid = {cbase[kt][0] for kt in cbase}
    for p in range(NL):
        s, a = alloc.alloc(c, "W", avoid=avoid)
        mask_loc[p] = (s, a)
        L.preload(c, s, a, mask_name, (p, 0), xform=f"maskT:{H}")
        used = {s}
        for kt in range(KT):
            if p < pre:
                krow[(p, kt)] = vrow[(p, kt)] = (cbase[kt][0], Ind(cbase[kt][1], 1, (reg0 + p) % t.n_idx_regs))
            elif p < pre + Lc:
                s2, a2 = alloc.alloc(c, side(kt), avoid=used)
                used.add(s2)
                krow[(p, kt)] = (s2, a2)
                L.preload(c, s2, a2, kc_name, (p - pre, kt))
                if alias:
                    vrow[(p, kt)] = (s2, a2)
                    continue
                s3, a3 = alloc.alloc(c, side(kt))
                vrow[(p, kt)] = (s3, a3)
                L.preload(c, s3, a3, vc_name, (p - pre, kt))
            else:
                krow[(p, kt)] = kn.loc[(c, side(kt), p - pre - Lc, kt)]
                vrow[(p, kt)] = vn.loc[(c, side(kt), p - pre - Lc, kt)]

    # ---------- A. 构造 q 权重并装进 MXM ----------
    for kt in range(KT):
        u, first = sxm(kt), True
        for j in range(J):
            b, h = divmod(j, H)
            g = h // grp
            d0, d1 = max(0, kt * V - g * hd), min(hd, (kt + 1) * V - g * hd)
            if d0 >= d1:
                continue                                 # 这个 query 的 kv head 不在本分块里:整行为 0
            tiles = sorted({(h * hd + d) // V for d in range(d0, d1)})
            perm = [-1] * V
            for d in range(d0, d1):
                ql = h * hd + d
                perm[g * hd + d - kt * V] = tiles.index(ql // V) * V + ql % V
            locs = distinct([q.loc[(c, side(kt), b, qt)] for qt in tiles], [side(kt)] * len(tiles))
            emit(TLoadOp([read(lc) for lc in locs], u, j, _perm(perm), first, chip=c))
            first = False
        for r in range(V):                               # 转置器的第 r 列 = 权重第 r 行
            col = emit(TEmitOp(u, r, V, chip=c))
            emit(InstallOp(col.res, kt, r, chip=c, fmt=fq))
        emit(ActivateOp(kt, chip=c))

    # ---------- B. softmax 两遍:smax 求最大值;sexp 产出未归一化的权重 e = rint(127·exp(z - m)) ----------
    slot = L.vslot
    L.vslot += 1
    pt_loc = {}
    blocs = {p: distinct([krow[(p, kt)] for kt in range(KT)] + [mask_loc[p]],
                         [side(kt) for kt in range(KT)] + ["W"]) for p in range(NL)}
    for fn in ("smax", "sexp"):
        for p in range(NL):
            locs = blocs[p]
            parts = [emit(MatvecOutOp(read(locs[kt]), kt, 0, True, V, chip=c, fmt=fk)).res for kt in range(KT)]
            ins = parts + [read(locs[-1])]
            kw = dict(scale=sqk, slot=slot, nparts=KT, masked=True, ush=ush_qk or None)
            if fn == "sexp":
                v = L.vxm(ins, "sexp", c, **kw)
                pt_loc[p] = alloc.alloc(c, "W")
                emit(WriteOp(v, *pt_loc[p], chip=c))
            else:
                L.vxm(ins, fn, c, result=False, first=(p == 0), **kw)

    # ---------- C. 转置权重 + AV;l = Σe 由全 1 矩阵求和,AV 之后归一化 ----------
    def chunks_of(j):
        g = (j % H) // grp
        return [vt for vt in range(KT) if g * hd < (vt + 1) * V and (g + 1) * hd > vt * V]

    P1 = KT if KT < t.n_planes else 0           # 全 1 矩阵用空闲的 plane;kv 占满 4 个 plane 时先借用 plane 0
    pj_loc = {}
    for nb in range(NB):
        for p in range(nb * V, min(NL, (nb + 1) * V)):
            emit(TLoadOp([read(pt_loc[p])], "SXM_W", p - nb * V, None, p == nb * V, chip=c))
        for j in range(J):
            col = emit(TEmitOp("SXM_W", j, V, chip=c))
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
    lbase = L.vslot
    L.vslot += J
    for j in range(J):
        for nb in range(NB):
            x = read(pj_loc[(j, nb, side(P1))])
            if nb < NB - 1:
                emit(MatvecOp(x, P1, j, nb == 0, chip=c))
                continue
            ls = emit(MatvecOutOp(x, P1, j, nb == 0, V, chip=c)).res
            L.vxm([ls], "lsum", c, result=False, slot=lbase + j)
    oj_loc = {}
    for vt in range(KT):
        js = [j for j in range(J) if vt in chunks_of(j)]
        for nb in range(NB):
            for r in range(V):
                p = nb * V + r
                rd = read(vrow[(p, vt)] if p < NL else zero[side(vt)])
                emit(InstallOp(rd, vt, r, chip=c, fmt=fv))
            emit(ActivateOp(vt, chip=c))
            for j in js:
                x = read(pj_loc[(j, nb, side(vt))])
                if nb < NB - 1:
                    emit(MatvecOp(x, vt, j, nb == 0, chip=c))
                    continue
                mv = emit(MatvecOutOp(x, vt, j, nb == 0, V, chip=c))
                oj_loc[(j, vt)] = alloc.alloc(c, "W")
                emit(WriteOp(L.vxm([mv.res], "anorm", c, slot=lbase + j, scale=sout, fo=_f(fo), ush=ush_v or None),
                             *oj_loc[(j, vt)], chip=c))

    # ---------- D. 拼回自然布局 [B, H·hd] ----------
    for b in range(B):
        for ot in range(out.T):
            srcs = {}
            for i in range(V):
                gl = ot * V + i
                if gl >= H * hd:
                    break
                h, d = divmod(gl, hd)
                kl = (h // grp) * hd + d
                srcs.setdefault((b * H + h, kl // V), {})[i] = kl % V
            if len(srcs) > t.sxm_perms_per_cycle:
                raise AttentionLoweringError("一个输出块的来源超过 SXM 每拍置换数")
            keys = sorted(srcs)
            locs = distinct([oj_loc[k] for k in keys], ["W"] * len(keys))
            perms = []
            for k, lc in zip(keys, locs):
                pm = [-1] * V
                for i, o in srcs[k].items():
                    pm[i] = o
                perms.append(emit(PermOp([read(lc)], "SXM_W", _perm(pm), V, chip=c)).res)
            L.deliver(lambda perms=perms: L.vxm(perms, "sum", c), out, b, ot, c)
