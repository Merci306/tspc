"""大模型(不展开指令表)的一层时间拆解,与解析性能模型的分项对照。用法:python examples/big_model_breakdown.py 8b"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from big_model_compile import MODELS  # noqa: E402
from tspc import Target  # noqa: E402
from tspc.breakdown import format_breakdown  # noqa: E402
from tspc.models import lm_text  # noqa: E402
from tspc.perfmodel import decoder_decode  # noqa: E402
from tspc.stack import compile_stacked  # noqa: E402

t = Target()
for key in sys.argv[1:] or ["8b"]:
    cfg, chips, tp, dcfg, lps, head_alone = MODELS[key]
    c = compile_stacked(lm_text(cfg, 1), t, n_chips=chips, tp=tp, materialize=False, head_alone=head_alone)
    i = c.info
    offs = i["offsets"]
    per = (offs[-1] - offs[0]) / max(1, len(offs) - 1)
    print(f"[{dcfg.name}] 总 {c.sched.makespan} 拍;层与层起点间隔平均 {per:.0f} 拍(一层模板 {i['layer_cycles']} 拍);"
          f"head {c.sched.makespan - i['head_offset']} 拍")
    print(format_breakdown(i["template_breakdown"], title="  一层:"))
    print(format_breakdown(i["head_breakdown"], title="  head:"))
    est = decoder_decode(dcfg, t, tp=tp, layers_per_stage=lps, ctx=2048)
    print("  解析模型分项(us):", {k: round(v) for k, v in est["breakdown_us"].items()},
          f"合计 {est['us_per_token']:.0f} us;周期级 {t.cycles_to_us(c.sched.makespan):.0f} us", flush=True)
