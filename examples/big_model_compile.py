"""70B 级模型在周期级编译器上编译:层模板 + 段级调度给出精确的总周期,不展开整张指令表
(展开后有上亿条指令,模拟不动;拼接的正确性由小模型的逐字节对拍保证,见 tests/test_pipeline_stack.py)。
同时与解析性能模型的估算对比。权重是随机的 int8(周期数与权重取值无关),上下文 2048,注意力 8 段序列并行。
用法:python examples/big_model_compile.py [8b|70b ...]
"""
import os
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tspc import Target  # noqa: E402
from tspc.models import LMConfig, lm_text  # noqa: E402
from tspc.perfmodel import LLAMA2_70B, LLAMA3_8B, decoder_decode  # noqa: E402
from tspc.stack import compile_stacked  # noqa: E402

MODELS = {
    "8b": (LMConfig(n_layers=32, d=4096, heads=32, kv_heads=8, head_dim=128, ffn=14336, vocab=128256, lmax=2048,
                    attn_shards=8), 256, 8, LLAMA3_8B, 1, False),
    "70b": (LMConfig(n_layers=80, d=8192, heads=64, kv_heads=8, head_dim=128, ffn=28672, vocab=32000, lmax=2048,
                     attn_shards=8), 640, 8, LLAMA2_70B, 1, False),
    "70b_328": (LMConfig(n_layers=80, d=8192, heads=64, kv_heads=8, head_dim=128, ffn=28672, vocab=32000, lmax=2048,
                         attn_shards=8), 328, 8, LLAMA2_70B, 2, True),   # 均衡 slice 分配后可每 stage 放 2 层(217 MB/片) + head 单独 1 stage
}


def main():
    t = Target()
    for key in sys.argv[1:] or ["8b"]:
        cfg, chips, tp, dcfg, lps, head_alone = MODELS[key]
        t0 = time.time()
        c = compile_stacked(lm_text(cfg, 1), t, n_chips=chips, tp=tp, materialize=False, head_alone=head_alone)
        dt = time.time() - t0
        est = decoder_decode(dcfg, t, tp=tp, layers_per_stage=lps, ctx=2048)
        us = t.cycles_to_us(c.sched.makespan)
        i = c.info
        ls_ = i['stages'] - (1 if head_alone else 0)
        print(f"[{dcfg.name}] {chips} 片(tp={tp},{i['stages']} 个 stage,每 stage {cfg.n_layers // ls_} 层"
              + (",head 单独一个 stage)" if head_alone else ")"))
        print(f"  周期级编译:{c.sched.makespan} 拍 = {us:.0f} us/token({1e6 / us:.0f} tok/s);"
              f"展开后共 {c.sched.n_instr / 1e6:.0f}M 条指令,只编译了内部模板 {i['template_instr'] / 1e6:.2f}M、"
              f"边界模板 {i['boundary_instr'] / 1e6:.2f}M、head {i['head_instr'] / 1e6:.2f}M 条")
        print(f"  编译 {dt:.0f}s,内存峰值 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB;"
              f"SRAM 平均每片 {c.sram_bytes / chips / 1e6:.0f} MB")
        print(f"  解析模型估算:{est['us_per_token']:.0f} us/token,误差 {(est['us_per_token'] - us) / us * 100:+.1f}%", flush=True)


if __name__ == "__main__":
    main()
