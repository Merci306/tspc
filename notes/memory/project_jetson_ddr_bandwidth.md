---
name: project-jetson-ddr-bandwidth
description: "Jetson Thor/Orin DRAM bandwidth measurement results, calibration factors and tool pitfalls (2026-11-13)"
type: project
---

Measured 2026-11-13 (after reboot, jetson_clocks locked) for <内部模型 A> / <内部模型 B> (ORT CUDA EP + TRT <内部模型 A>). Full write-up: section 十 of the 测评报告 doc, see [ref-jetson-hosts-and-report](ref_jetson_hosts_and_report.md).

**Peaks (1 GiB SM kernels, random-filled):** Thor copy 197 / read 247 / write 143 GB/s (spec 273, LPDDR5X 256-bit); Orin copy 186 / read 180 / write 177 GB/s (spec 204.8). cudaMemcpy D2D on Thor is only 77 GB/s (copy-engine path, not an SM peak).

**Model results (steady state, ≥8 s tegrastats):** <内部模型 B> Thor 102 / Orin 81 GB/s whole-SoC (52% / 43% of copy peak; Orin 1 ms p95 176 GB/s) → memory-heavy, traffic = 59× weights (activations, nchw↔nhwc, elementwise). <内部模型 A> ORT 35–42 GB/s, TRT 39–60 GB/s → not DRAM-bound (ScatterND single-block + thousands of tiny kernels). Thor's 33.6 MB L2 (Orin 4.2 MB) cuts DRAM reads to 25–40% of Orin's for the same model.

**Tool pitfalls (verified):**
- tegrastats EMC% is exponentially smoothed (~1–2 s time constant): copy kernel at constant 188 GB/s ramps 4%→68% over ~4 s on Thor. At steady state EMC% = bytes / theoretical peak exactly (Thor 68%×273=186≈188; Orin 86%×204.8=176=176), so the doc formula is right — but runs must last ≥8 s and you take the plateau (last 40% samples). Short runs (<3 s) under-read several×; do NOT derive a "calibration k" from a short run (an earlier k=3.8/2.9 was an artifact of the ramp).
- nsys `--soc-metrics` DRAM Read/Write % on Orin (t234) is exact (100% = 204.8 GB/s, <1% error vs copy kernel). On Thor (nsys 2025.6.3, t264) the mcc__dram_* metrics are silently dropped (only PVA/VIC recorded); custom metric file also empty; gpu-metrics gb10x has no DRAM counter → Thor timeline-level = tegrastats only.
- ncu on ORT: default kernel replay hangs for hours (save/restore of multi-GB arena) — use `--replay-mode application --cache-control none --clock-control none --nvtx --nvtx-include "infer_0/"` with 4 raw counters (1–2 min). Default cache flush inflates Thor DRAM reads 2.7–4.3×. DRAM read = lts__d_sectors_fill_sysmem×32 B (exact); write ≈ lts__t_sectors_op_write×32 B (upper bound). No dram__ metrics on Tegra.
- nsys on Thor runs the target app as the invoking (non-root) user even under sudo → make output dirs world-writable.
- nsys CUDA tracing slows <内部模型 A> ORT 1.6× (tiny kernels); bytes/inference stay valid, divide by un-profiled latency.

**Why:** these calibration factors and tool failures cost hours to discover; previous sessions reported invalid Thor numbers (1.9/13.6 GB/s) because leftover ncu processes hogged the GPU.
**How to apply:** check `pgrep -af ncu` on both devices before any bandwidth run; reuse scripts in ~/bw_profile/ddr/ (ddr_run.sh, run_model.py with NVTX shim, analyze_nsys.py, parse_ncu.py, collect.sh).
