"""命令行:python -m tspc model.mlir [--print-isa 60] [--trace out.json] [--set install_rows_per_cycle=16]"""
import argparse
import dataclasses
import sys
import time

import numpy as np

from . import Target, compile_mlir, random_inputs, reference, run
from .sim import write_chrome_trace


def parse_overrides(items):
    fields = {f.name: f.type for f in dataclasses.fields(Target)}
    kw = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in fields:
            sys.exit(f"未知硬件参数 {k};可选:{', '.join(fields)}")
        kw[k] = float(v) if fields[k] in (float, "float") else int(v)
    return Target().with_(**kw)


def main():
    ap = argparse.ArgumentParser(description="把 MLIR 模型编译到模拟的 TSP 芯片上运行,并与 numpy 参考结果对拍")
    ap.add_argument("mlir")
    ap.add_argument("--print-isa", type=int, default=0, metavar="N", help="打印调度后 IR 的前 N 行")
    ap.add_argument("--trace", help="导出 Chrome/Perfetto 时间线 JSON")
    ap.add_argument("--set", action="append", default=[], metavar="参数=值", help="覆盖硬件参数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chips", type=int, default=1, help="芯片数")
    ap.add_argument("--tp", type=int, default=1, help="每个流水线 stage 内做张量并行的芯片数")
    a = ap.parse_args()

    text = open(a.mlir, encoding="utf-8").read()
    t = parse_overrides(a.set)
    t0 = time.time()
    c = compile_mlir(text, t, a.chips, a.tp, emit_ir=bool(a.print_isa))
    t1 = time.time()
    print(f"[编译] {c.sched.summary(t)}  (编译耗时 {t1 - t0:.2f}s)")
    print(f"[SRAM] 占用 {c.sram_bytes / 1e6:.2f} MB / {t.sram_bytes / 1e6:.1f} MB")
    if a.print_isa and c.module is not None:
        print(c.isa_text(a.print_isa))
    inputs = random_inputs(text, a.seed)
    outs, st = run(c, inputs)
    print(f"[运行] {st.summary(t)}  (模拟耗时 {time.time() - t1:.2f}s)")
    ref = reference(text, inputs)
    got = outs["out"]
    ok = np.array_equal(got, ref)
    print(f"[对拍] 与 numpy 参考 {'逐字节一致' if ok else '不一致!'}  shape={got.shape}")
    if a.trace:
        write_chrome_trace(c.binary, a.trace)
        print(f"[trace] 已写入 {a.trace}(用 https://ui.perfetto.dev 打开)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
