"""编译流水线 + 运行 + 参考实现。

    MLIR 文本 (func + linalg.matmul + tsp.requant/add/lut/moe_ffn)
      --tsp-lower-->     tsp.program(未定时 ISA,可跨多颗芯片)
      --tsp-schedule-->  tsp.program(每条指令带 cycle / dir / streams)
      --emit-->          扁平指令表(Binary)
      --Simulator-->     结果 + 周期数
"""
import os
from dataclasses import dataclass, replace

import numpy as np
from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, linalg, tensor
from xdsl.dialects.linalg.ops import FillOp, MatmulOp
from xdsl.parser import Parser

from . import numerics as nm
from .dialect import (TSP, AddOp, AttentionOp, LutOp, MoeFfnOp, MulOp, ProgramOp, RequantOp, RequantPcOp,
                      RmsNormOp, RopeOp, ShuffleOp, Conv1dOp, GdnOp, SparseAttentionOp, TopkIndexOp, MatmulNvfp4Op,
                      LayerNormOp, RmsROp, RequantROp, RmsNormHeadOp, EngramGateOp)
from xdsl.dialects.builtin import Float32Type

from .fast_ir import emit_fast, materialize_program
from .lowering import LowerToISA, LoweringError, _Lowerer, fmt_of
from .scheduler import ScheduleStats, schedule_fast, schedule_program
from .sim import Binary, Hazard, Simulator, SimStats, emit
from .target import Target


def make_context() -> Context:
    ctx = Context()
    for d in (builtin.Builtin, func.Func, linalg.Linalg, arith.Arith, tensor.Tensor, TSP):
        ctx.load_dialect(d)
    return ctx


_PARSED = {}


def parse(text: str) -> builtin.ModuleOp:
    return Parser(make_context(), text).parse_module()


def _parse_cached(text: str):
    """参考实现反复跑同一段程序(投机解码的每一轮):解析结果按文本缓存。"""
    m = _PARSED.get(text)
    if m is None:
        if len(_PARSED) > 16:
            _PARSED.clear()
        m = _PARSED[text] = parse(text)
    return m


@dataclass
class Compiled:
    target: Target
    module: builtin.ModuleOp      # 调度后的 IR(可打印;从缓存加载时为 None)
    program: ProgramOp
    sched: ScheduleStats
    binary: Binary
    n_chips: int
    sram_bytes: int = 0
    from_cache: bool = False
    info: dict | None = None      # 层模板复用时的统计(层数、各层起始周期、模板编译耗时等)

    def isa_text(self, limit: int | None = 40) -> str:
        """调度后的 IR;preload 只显示条数,其余按程序顺序显示前 limit 行。"""
        if self.module is None:
            raise ValueError("ISA IR 未物化:请用 compile_mlir(..., emit_ir=True) 或 --print-isa 编译")
        lines = str(self.module).splitlines()
        pre = [l for l in lines if '"tsp.preload"' in l]
        body = [l for l in lines if '"tsp.preload"' not in l]
        head = [f"    // ... 省略 {len(pre)} 条 tsp.preload(运行前由 host 写入 SRAM 的权重/输入)"]
        if limit is not None and len(body) > limit:
            body = body[:limit] + [f"    // ... (共 {len(body)} 行,省略)"]
        return "\n".join(body[:2] + head + body[2:])


def _compiler_fingerprint() -> str:
    """编译器自身源码的哈希:编译器一改,旧缓存自动作废(借鉴 torch_tpu 按二进制版本给缓存分目录)。"""
    import hashlib
    h = hashlib.sha256()
    here = os.path.dirname(__file__)
    for fn in sorted(os.listdir(here)):
        if fn.endswith(".py"):
            with open(os.path.join(here, fn), "rb") as f:
                h.update(fn.encode() + f.read())
    return h.hexdigest()[:16]


def _cache_path(text, target, n_chips, tp, reuse):
    import dataclasses
    import hashlib
    root = os.environ.get("TSPC_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "tspc"))
    key = hashlib.sha256(repr((text, dataclasses.astuple(target), n_chips, tp, reuse)).encode()).hexdigest()[:32]
    return os.path.join(root, _compiler_fingerprint(), key + ".pkl")


def compile_mlir(text: str, target: Target = Target(), n_chips: int = 1, tp: int = 1, cache: bool | None = None,
                 reuse_layers: bool | None = None, emit_ir: bool = False) -> Compiled:
    """编译。
    reuse_layers:层模板复用(重复的层只编译一次,见 stack.py),不适用时自动回退到整体编译;
                  默认开,环境变量 TSPC_REUSE_LAYERS=0 关闭。复用时不含 IR 对象(module / program 为 None)。
    emit_ir:默认 False,直接走轻量 FastOp -> 调度 -> Binary 路径(不物化百万条 xDSL ISA IR);
            设为 True(如 --print-isa)时物化完整的 xDSL ModuleOp / ProgramOp 以便打印检查。
    cache=True 时使用持久化编译缓存(键 = 程序文本 + 硬件参数 + 芯片划分 + 是否复用 + 编译器源码哈希);
    默认由环境变量 TSPC_CACHE=1 打开。缓存命中时不含 IR 对象。"""
    import pickle
    if cache is None:
        cache = os.environ.get("TSPC_CACHE", "0") == "1"
    if reuse_layers is None:
        reuse_layers = os.environ.get("TSPC_REUSE_LAYERS", "1") == "1"
    if emit_ir:
        reuse_layers = False
    path = _cache_path(text, target, n_chips, tp, reuse_layers) if (cache and not emit_ir) else None
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return Compiled(target, None, None, d["sched"], d["binary"], n_chips, d["sram_bytes"], from_cache=True,
                        info=d.get("info"))
    c = None
    if reuse_layers:
        from .stack import NotStackable, compile_stacked
        try:
            c = compile_stacked(text, target, n_chips, tp)
        except NotStackable:
            c = None
    if c is None:
        ctx = make_context()
        module = Parser(ctx, text).parse_module()
        funcs = [o for o in module.ops if isinstance(o, func.FuncOp)]
        if len(funcs) != 1:
            raise LoweringError("目前只支持模块里恰好一个 func.func")
        fp = _Lowerer(target, n_chips, tp).run(funcs[0])
        stats = schedule_fast(fp, target)
        binary = emit_fast(fp)
        if emit_ir:
            prog = materialize_program(fp)
            module.body.block.erase_op(funcs[0])
            module.body.block.add_op(prog)
            c = Compiled(target, module, prog, stats, binary, n_chips, fp.sram_bytes)
        else:
            c = Compiled(target, None, None, stats, binary, n_chips, fp.sram_bytes)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:                               # 先写临时文件再原子改名,并发编译也安全
            pickle.dump({"sched": c.sched, "binary": c.binary, "sram_bytes": c.sram_bytes, "info": c.info},
                        f, protocol=5)
        os.replace(tmp, path)
    return c


def _row(arr, index, V, byte=None):
    """取 arr[index[:-1]] 这一行的第 index[-1] 个 320 宽 tile,越界部分补 0(自动 padding)。
    byte 不为 None 时,arr 是 int32,取该 tile 的第 byte 个字节平面。"""
    *lead, tile = index
    if arr.dtype == np.float32:                 # float32(逐通道 scale)按位当作 int32 存
        arr = arr.view(np.int32)
    out = np.zeros(V, np.int32 if byte is not None else np.int8)
    if not any(i >= s for i, s in zip(lead, arr.shape)):
        seg = arr[tuple(lead)][tile * V:(tile + 1) * V]
        out[:len(seg)] = seg
    return nm.int32_byte_plane(out, byte) if byte is not None else out


def _mask_row(mask, n, H, V, j0=0):
    """注意力 mask 的转置布局:位置 n 一行,lane j - j0 的值为 mask[b, n](j = b·H + h;query 超过 320 个时按组从 j0 起)。"""
    out = np.zeros(V, np.int8)
    if n < mask.shape[1]:
        full = np.repeat(mask[:, n], H)[j0:j0 + V]
        out[:len(full)] = full
    return out


def run(c: Compiled, inputs: dict, hw: Target | None = None) -> tuple[dict, SimStats]:
    """在模拟芯片上执行。hw 默认与编译目标相同;传入不同的 hw 可以演示“为 A 编译、在 B 上跑”会出错。"""
    t = hw or c.target
    V = t.vl
    sim = Simulator(t)
    for chip, s, a, name, index, byte, xform in c.binary.preloads:
        if xform == "zero":
            row = np.zeros(V, np.int8)
        elif xform == "ones":
            row = np.ones(V, np.int8)
        elif xform is not None and xform.startswith("maskT:"):
            parts = xform.split(":")
            row = _mask_row(np.asarray(inputs[name]), index[0], int(parts[1]), V, int(parts[2]) if len(parts) > 2 else 0)
        elif xform is not None and xform.startswith("blk:"):      # 块对角全 1 矩阵的第 r 行(每 dv 个 lane 一块)
            dv, r = int(xform.split(":")[1]), index[0]
            row = (np.arange(V) // dv == r // dv).astype(np.int8)
        elif xform is not None and xform.startswith("grp:"):      # 逐 head 求和矩阵 G(kt, nt) 的第 r 行
            hd_, kt_, nt_, D_ = (int(v) for v in xform.split(":")[1:])
            gi = kt_ * V + index[0]
            gj = nt_ * V + np.arange(V)
            row = ((gj // hd_ == gi // hd_) & (gj < D_) & (gi < D_)).astype(np.int8)
        elif xform is not None and xform.startswith("hb:"):       # 每个 head 一个值,广播到该 head 的 dv 个 lane
            row = _row(np.repeat(np.asarray(inputs[name]), int(xform.split(":")[1])), index, V, byte)
        elif xform is not None and xform.startswith("tile:"):     # 同一个向量在每个 head 上重复
            row = _row(np.tile(np.asarray(inputs[name]), int(xform.split(":")[1])), index, V, byte)
        else:
            row = _row(np.asarray(inputs[name]), index, V, byte)
        sim.preload(chip, s, a, row)
    stats = sim.run(c.binary)
    result, planes = {}, {}
    for chip, s, a, name, (b, tt), shape, byte in c.binary.outputs:
        B, N = shape
        if byte is not None:                                       # 32 位(float32)结果:4 个字节平面拼回
            planes.setdefault(name, (shape, {}))[1][(b, tt, byte)] = sim.peek(chip, s, a)
            continue
        if name not in result:
            result[name] = np.zeros((B, -(-N // V) * V), np.int8)
        result[name][b, tt * V:(tt + 1) * V] = sim.peek(chip, s, a)
    for name, arr in list(result.items()):
        result[name] = arr[:, :next(o[5][1] for o in c.binary.outputs if o[3] == name)]
    for name, ((B, N), pl) in planes.items():
        nb = 1 + max(k[2] for k in pl)                        # 2 个平面 = 16 位码字;4 个 = float32
        out = np.zeros((B, -(-N // V) * V), np.int16 if nb == 2 else np.float32)
        for (b, tt, byte) in pl:
            if byte == 0:
                seg = ([pl[(b, tt, j)] for j in range(nb)])
                out[b, tt * V:(tt + 1) * V] = nm.pair16(*seg) if nb == 2 else nm.float32_from_planes(seg)
        result[name] = out[:, :N]
    return result, stats


def reference(text: str, inputs: dict) -> np.ndarray:
    """直接在 tensor 层 IR 上用 numpy 解释执行,作为对拍基准。返回第一个返回值。"""
    return reference_all(text, inputs)["out"]


def verify(c: Compiled, hw: Target | None = None) -> SimStats:
    """静态校验:按指令表重放时序(值编号、stream 时空点、端口容量、链路收发、SRAM 读前已写、影子缓冲、
    累加器清零),不做数值运算。比完整模拟快得多,能校验展开后上千万条指令的大程序。"""
    t = hw or c.target
    sim = Simulator(t, dry=True)
    for pr in c.binary.preloads:
        sim.sram[(pr[0], pr[1], pr[2])] = None
    st = sim.run(c.binary)
    if st.cycles != c.sched.makespan:
        raise Hazard(f"校验得到 {st.cycles} 拍,编译器算的是 {c.sched.makespan} 拍")
    return st


def _compile_worker(args):
    text, target, n_chips, tp, reuse_layers = args
    c = compile_mlir(text, target, n_chips, tp, cache=False, reuse_layers=reuse_layers)
    return replace(c, module=None, program=None)          # IR 对象不能跨进程传,只带回调度结果与指令表


def compile_many(texts, target: Target = Target(), n_chips: int = 1, tp: int = 1, reuse_layers: bool | None = None,
                 workers: int | None = None) -> list:
    """并行编译多段程序(多进程;降级与调度是纯 Python,只有进程才能真正并行)。
    显式使用 spawn 上下文,避免 Python 3.13 在多线程进程里默认 fork 触发 DeprecationWarning。
    用于按 N 分桶时一次把各档程序都编译好。"""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    texts = list(texts)
    workers = min(len(texts), workers or (os.cpu_count() or 1))
    if workers <= 1:
        return [compile_mlir(t, target, n_chips, tp, cache=False, reuse_layers=reuse_layers) for t in texts]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_compile_worker, [(t, target, n_chips, tp, reuse_layers) for t in texts]))


def _kshard_mm(mm, env, F):
    """提取行切分矩阵乘的 (x, fx, w_or_pair, fw),同时支持普通 MatmulOp 与 NVFP4 MatmulNvfp4Op。"""
    if isinstance(mm, MatmulNvfp4Op):
        return env[mm.x], F(mm.x), (env[mm.wq], env[mm.ws]), "nvfp4"
    if isinstance(mm, MatmulOp):
        x, w = mm.inputs
        return env[x], F(x), env[w], F(w)
    raise ValueError("k_shards 只能用在矩阵乘的输出上")


def _kshard_acc(o, env, F):
    """带 k_shards 的重量化:累加值按行切分的语义重算(各段 float32 部分和按段的顺序相加)。"""
    x, fx, w, fw = _kshard_mm(o.inp.owner, env, F)
    return nm.matmul_kshards(x, fx, w, fw, o.k_shards.value.data, block=_kblock(o))


def _parents(o):
    """树式投机解码:conv1d / gdn 上的父节点数组(省略 = 链式)。"""
    p = getattr(o, "parents", None)
    return [int(v) for v in p.get_values()] if p is not None else None


def _kblock(o):
    return o.k_block.value.data if o.k_block is not None else 0


def reference_all(text: str, inputs: dict, env_out: dict | None = None) -> dict:
    """同上,返回所有返回值:{"out": ..., "out1": ..., ...}(与模拟器输出的命名一致)。
    env_out 不为 None 时,把每个中间值按 SSA 名(去掉 %)存进去,便于逐个中间量排查。"""
    m = _parse_cached(text)
    f = next(o for o in m.ops if isinstance(o, func.FuncOp))
    env = {a: np.asarray(inputs[a.name_hint]) for a in f.body.block.args}
    F = fmt_of
    for o in f.body.block.ops:
        if isinstance(o, MatmulOp):
            x, w = o.inputs
            env[o.results[0]] = nm.matmul_real(env[x], F(x), env[w], F(w))      # 实数累加值(精确)
        elif isinstance(o, (RequantOp, RequantPcOp, RequantROp)) and o.k_fmt is not None:
            x, fx, w, fw = _kshard_mm(o.inp.owner, env, F)
            sc = env[o.scales] if getattr(o, "scales", None) is not None else o.scale.value.data
            rv = env[o.r] if isinstance(o, RequantROp) else None
            env[o.res] = nm.kshard_out(x, fx, w, fw, o.k_shards.value.data, sc, o.relu is not None,
                                       F(o.res), o.k_fmt.data, block=_kblock(o), r=rv)
        elif isinstance(o, RequantOp):
            acc = _kshard_acc(o, env, F) if o.k_shards is not None else env[o.inp]
            if o.bias is not None:
                if o.k_shards is not None:
                    raise ValueError("行切分(k_shards)暂不支持 bias")
                acc = acc + env[o.bias].astype(np.int64)
            env[o.res] = nm.requant(acc, o.scale.value.data, o.relu is not None, F(o.res))
        elif isinstance(o, AddOp):
            env[o.res] = nm.add2(env[o.a], env[o.b], o.scale_a.value.data, o.scale_b.value.data,
                                 F(o.a), F(o.b), F(o.res))
        elif isinstance(o, LutOp):
            env[o.res] = nm.lut(env[o.inp], list(o.table.get_values()))
        elif isinstance(o, MulOp):
            env[o.res] = nm.mul2(env[o.a], env[o.b], o.scale.value.data, F(o.a), F(o.b), F(o.res))
        elif isinstance(o, RequantPcOp):
            acc = _kshard_acc(o, env, F) if o.k_shards is not None else env[o.inp]
            env[o.res] = nm.requant_pc(acc, env[o.scales], o.relu is not None, F(o.res))
        elif isinstance(o, RopeOp):
            env[o.res] = nm.rope(env[o.x], env[o.cos], env[o.sin], o.head_dim.value.data, F(o.x), F(o.res))
        elif isinstance(o, RmsNormOp):
            env[o.res] = nm.rmsnorm(env[o.x], env[o.w], o.scale_in.value.data, o.scale_out.value.data,
                                    o.eps.value.data, F(o.x), F(o.res))
        elif isinstance(o, RmsNormHeadOp):
            env[o.res] = nm.rmsnorm_head(env[o.x], env[o.w], o.head_dim.value.data, o.scale_in.value.data,
                                         o.scale_out.value.data, o.eps.value.data, F(o.x), F(o.res))
        elif isinstance(o, RmsROp):
            env[o.res] = nm.rms_rvec(env[o.x], o.scale_in.value.data, o.eps.value.data, F(o.x))
        elif isinstance(o, RequantROp):
            acc = _kshard_acc(o, env, F) if o.k_shards is not None else env[o.inp]
            acc = np.asarray(acc, np.float64) * np.asarray(env[o.r], np.float32).astype(np.float64)[:, None]
            if o.scales is not None:
                env[o.res] = nm.requant_pc(acc, env[o.scales], o.relu is not None, F(o.res))
            else:
                env[o.res] = nm.requant(acc, o.scale.value.data, o.relu is not None, F(o.res))
        elif isinstance(o, LayerNormOp):
            env[o.res] = nm.layernorm(env[o.x], env[o.w], env[o.b], o.scale_in.value.data, o.scale_out.value.data,
                                      o.scale_b.value.data, o.eps.value.data, F(o.x), F(o.res))
        elif isinstance(o, AttentionOp):
            env[o.res] = nm.attention(env[o.q], env[o.k_cache], env[o.v_cache], env[o.k_new], env[o.v_new],
                                      env[o.mask], o.heads.value.data, o.kv_heads.value.data,
                                      o.head_dim.value.data, o.scale_qk.value.data, o.scale_out.value.data,
                                      F(o.q), F(o.k_cache), F(o.v_cache), F(o.res),
                                      o.seq_shards.value.data if o.seq_shards is not None else 1)
        elif isinstance(o, ShuffleOp):
            env[o.res] = nm.shuffle([env[v] for v in o.ins], list(o.perm.get_values()))
        elif isinstance(o, MatmulNvfp4Op):
            env[o.res] = nm.matmul_nvfp4(env[o.x], F(o.x), env[o.wq], env[o.ws])
        elif isinstance(o, TopkIndexOp):
            env[o.res] = nm.index_topk(env[o.qi], env[o.kit], env[o.valid], o.heads.value.data, o.dim.value.data,
                                       o.k.value.data, o.scale.value.data, [float(x) for x in o.head_w.get_values()],
                                       F(o.qi), F(o.kit))
        elif isinstance(o, SparseAttentionOp):
            rows = []
            for b in range(env[o.q].shape[0]):          # 每个 token 用自己选中的压缩行
                kc = np.concatenate([np.asarray(env[o.ck])[env[o.sel][b]], np.asarray(env[o.k_cache])])
                rows.append(nm.attention(env[o.q][b:b + 1], kc, kc, env[o.k_new], env[o.k_new], env[o.mask][b:b + 1],
                                         o.heads.value.data, 1, o.head_dim.value.data, o.scale_qk.value.data,
                                         o.scale_out.value.data, F(o.q), F(o.k_cache), F(o.k_cache), F(o.res))[0])
            env[o.res] = np.stack(rows)
        elif isinstance(o, Conv1dOp):
            env[o.res] = nm.conv1d(env[o.x], env[o.hist], env[o.w], o.scale_x.value.data, o.scale_w.value.data,
                                   o.scale_out.value.data, o.silu is not None, F(o.x), F(o.res), parents=_parents(o),
                                   dil=o.dilation.value.data if o.dilation is not None else 1)
        elif isinstance(o, EngramGateOp):
            env[o.res] = nm.engram_gate(env[o.k], env[o.h], env[o.v], o.scale.value.data, o.scale_out.value.data,
                                        F(o.k), F(o.h), F(o.v), F(o.res))
        elif isinstance(o, GdnOp):
            g = lambda x: getattr(o, x).value.data          # noqa: E731
            env[o.res], env[o.state_out] = nm.gdn(
                *(env[getattr(o, x)] for x in ("q", "k", "v", "a", "b", "z", "state", "a_log", "dt_bias", "w")),
                g("heads"), g("kv_heads"), g("dk"), g("dv"), [float(x) for x in o.scales.get_values()],
                *(F(getattr(o, x)) for x in ("q", "k", "v", "a", "b", "z")), F(o.res),
                all_states=list(o.state_out.type.get_shape())[0] != g("dk"), parents=_parents(o))
        elif isinstance(o, MoeFfnOp):
            env[o.res] = nm.moe_ffn(env[o.x], env[o.wg], env[o.w1], env[o.w2], o.k.value.data,
                                    o.scale_gate.value.data, o.scale1.value.data, o.scale2.value.data,
                                    o.relu is not None, o.shards.value.data if o.shards is not None else 1)
        elif isinstance(o, func.ReturnOp):
            if env_out is not None:
                env_out.update({v.name_hint: x for v, x in env.items() if getattr(v, "name_hint", None)})
            out = {}
            for i, v in enumerate(o.arguments):
                out.setdefault("out" if i == 0 else f"out{i}", env[v])
            return out
        elif isinstance(o, (tensor.EmptyOp, FillOp, arith.ConstantOp)):
            continue
        else:
            raise NotImplementedError(o.name)
    raise ValueError("func 没有 return")


def random_inputs(text: str, seed: int = 0) -> dict:
    m = parse(text)
    f = next(o for o in m.ops if isinstance(o, func.FuncOp))
    rng = np.random.default_rng(seed)
    out = {}
    for a in f.body.block.args:
        shape = list(a.type.get_shape())
        el = a.type.element_type
        if isinstance(el, Float32Type):                   # float32:逐通道 scale
            out[a.name_hint] = rng.uniform(2e-4, 1e-3, size=shape).astype(np.float32)
        elif fmt_of(a) != "i8":                           # FP8:随机实数编码成码字
            out[a.name_hint] = nm.encode(rng.normal(0, 40, size=shape), fmt_of(a))
        elif el.width.data == 32:                         # bias
            out[a.name_hint] = rng.integers(-2 ** 18, 2 ** 18, size=shape, dtype=np.int32)
        else:
            out[a.name_hint] = rng.integers(-128, 128, size=shape, dtype=np.int8)
    return out
