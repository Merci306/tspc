---
name: ollama-gpu-profile
description: Capture NVIDIA Nsight Systems (nsys) and/or Nsight Compute (ncu) GPU profiling data around an LLM inference run on a remote Linux host. Use this whenever the user asks to "profile", "抓 nsys/ncu", "跑 nsight", "GPU profiling", or "性能分析" a model run — especially right after a benchmark/推理测试 has completed and the user wants kernel-level or timeline data to go with the throughput numbers. Default target is vLLM/SGLang (single-process, profiles cleanly); only fall back to profiling Ollama directly if the user explicitly needs Ollama itself profiled, since that path has known limitations documented below.
---

# LLM GPU Profiling (nsys + ncu)

## Serving stack choice: vLLM/SGLang over Ollama, by default

**Prefer vLLM or SGLang as the thing being profiled, not Ollama serve.**
This isn't a style preference — it's because Ollama's `serve` process forks an
independent `ollama runner` child process to actually do the CUDA work. `nsys`
and `ncu` can only cleanly capture a process that exits normally on its own;
manually `kill`-ing a wrapped `ollama serve` leaves the runner child orphaned,
and ncu in particular then fails to flush its report (`==ERROR== The
application returned an error code (9)`, no `.ncu-rep` written — confirmed
2026-07-21 on the 5090). Digging into Ollama's `--ollama-engine` runner
protocol to call it standalone is also a dead end: it doesn't speak the
standard llama.cpp `/completion` API, so a bare curl request just hangs with
0% GPU utilization.

vLLM/SGLang serving processes exit cleanly (no fork-and-orphan-on-kill
problem like Ollama), so wrapping `nsys profile` / `ncu` around their startup
command captures the process lifecycle cleanly. Verified end-to-end on Thor
(`nsys profile docker run ... nvcr.io/nvidia/vllm:26.01-py3 ...`) on
2026-07-21 — the wrapped container ran an inference request and exited
normally, nsys picked up the exit and flushed a report.

**However — "exits cleanly" is not the same as "captures kernel data."**
vLLM's V1 engine (0.25.x, and likely other V1-era versions) by default forks
an independent `EngineCore` subprocess to actually run the model — this is
the process that issues all the CUDA calls. `nsys profile` wrapping the
parent Python process picked up the full run (correct exit, valid
`.nsys-rep` file, non-trivial file size) but **the report contained zero
CUDA kernels** (`nsys stats` reports `SKIPPED: ... does not contain CUDA
kernel data`) — nsys's default process-tree tracing did not follow into the
`EngineCore` child. Confirmed on the 5090, 2026-07-21, with
`microsoft/Phi-4-mini-instruct`.

**Fix: set `export VLLM_ENABLE_V1_MULTIPROCESSING=0`** before launching the
profiled process. This forces vLLM to run the engine core in-process instead
of forking a subprocess, so nsys's default single-process trace scope
actually contains the GPU work.

**This applies inside Docker too, and the env var must be passed into the
container explicitly** — `export`-ing it on the host before running `docker
run` does nothing, since the container has its own environment. Use
`docker run -e VLLM_ENABLE_V1_MULTIPROCESSING=0 ...`.

**But fixing the multiprocessing env var alone is NOT enough for a
containerized target — `nsys`/`ncu` wrapping `docker run <image> <cmd>` from
the HOST cannot see inside the container's process namespace at all.**
Confirmed 2026-07-22 on Thor: even after confirming
`VLLM_ENABLE_V1_MULTIPROCESSING=0` took effect (verified zero `EngineCore_DP0
pid=` occurrences in the log — the vLLM-side fix from above DID work), a
host-side `ncu --target-processes all -c 200 -o ... docker run -e
VLLM_ENABLE_V1_MULTIPROCESSING=0 ... image python -c '...'` still produced
`==WARNING== No kernels were profiled.` This is a *different* problem than
the multiprocessing one — it's the container boundary itself, not a vLLM
subprocess. `ncu`/`nsys` process-tree tracing launched on the host cannot
follow into the separate PID namespace Docker creates for the container's
process(es), regardless of how many or few processes are running inside.

**Fix: run the profiler INSIDE the container**, not wrapping `docker run`
from the host:
1. Start the container as a long-lived background process instead of a
   one-shot `docker run`: `docker run -d --runtime=nvidia ... --name
   my_profile_target <image> sleep 3600`
2. Bind-mount the host's Nsight Compute installation into it (the container
   image likely doesn't ship `ncu`):
   `-v /opt/nvidia/nsight-compute/<version>:/opt/ncu` (find the version with
   `find /opt/nvidia -maxdepth 3 -iname ncu` on the host — don't trust `which
   ncu` alone, it may resolve to an older version than what's actually
   installed, as it did on Thor: `/usr/bin/ncu` was 2022.4.1 while
   `/opt/nvidia/nsight-compute/2026.1.0/ncu` was also present and much newer)
3. Write the Python inference script into the container
   (`docker exec <name> bash -c 'cat > /tmp/script.py << EOF ... EOF'`)
4. Launch the profiler as a detached exec *inside* the container:
   `docker exec -d <name> bash -c '/opt/ncu/ncu --target-processes all -c
   <n> -o /tmp/out/report --force-overwrite python3 /tmp/script.py >
   /tmp/out/launch.log 2>&1'`
5. Poll for completion with `docker exec <name> pgrep -f 'ncu --target'`
   (exits when done), then `docker cp <name>:/tmp/out/report.ncu-rep .` to
   retrieve it, and `docker rm -f <name>` to clean up.

This produced a valid, kernel-populated `.ncu-rep` on the first attempt once
the profiler ran inside the container's own namespace — no separate
multiprocessing-related fix was even needed for this particular capture,
confirming the container boundary (not the vLLM subprocess) was the actual
blocker for Thor's Docker-based deployment. Confirmed this produces a real kernel
summary (`cutlass::Kernel2<...gemm...>`, `flash_fwd_splitkv_kernel`,
`triton_red_fused_fused_add_rms_norm_*`, etc.) — check for `EngineCore pid=`
in the launch log; zero occurrences confirms single-process mode took
effect. Always verify with `nsys stats --report cuda_gpu_kern_sum
<file>.nsys-rep` before treating a capture as usable — a clean exit and a
multi-MB `.nsys-rep` are NOT sufficient evidence that kernel data was
captured; only `cuda_gpu_kern_sum` returning real kernel names (not
`SKIPPED: ... does not contain CUDA kernel data`) confirms it.

Only use the Ollama-specific systemd stop/relaunch procedure (below) if the
user specifically needs Ollama's own serving path profiled — e.g. comparing
Ollama's overhead against vLLM's. Don't default to it out of habit.

**vLLM and SGLang differ in whether the multiprocessing fix above is
needed.** SGLang's `sgl.Engine(...)` Python API (confirmed 2026-07-21,
`sglang==0.5.15.post1`) ran as a genuinely single process — a plain
`nsys profile python -c 'import sglang as sgl; ...'` captured full kernel
data on the first attempt, no `VLLM_ENABLE_V1_MULTIPROCESSING`-equivalent
env var needed. Don't assume the vLLM workaround generalizes — always verify
each engine's capture with `nsys stats --report cuda_gpu_kern_sum` before
trusting it, since a clean-looking `.nsys-rep` can still be empty (as vLLM
was, before the fix).

## Serving stack setup, by host

This project standardizes on:
- **Jetson Thor (aarch64)**: use the official NVIDIA container,
  `nvcr.io/nvidia/vllm:26.01-py3` (already pulled — check `docker images`
  before re-pulling). Do NOT `pip install vllm` directly into the system
  Python on Thor: the PyPI wheel for this vLLM version links against
  `libcudart.so.12`, which conflicts with Thor's CUDA 13 driver/runtime and
  fails with `RuntimeError: CUDA driver initialization failed` even though
  `torch.cuda.is_available()` is True outside that broken import. The NGC
  container ships a matched CUDA 13.1 PyTorch build (`torch==2.10.0a0+...`)
  and Works out of the box with `--runtime=nvidia`. If SGLang is needed on
  Thor, it does not currently have a pulled image — pull one for the target
  JetPack/CUDA version before assuming it's available, and prefer a container
  here too rather than fighting pip on aarch64.
- **x86_64 hosts (e.g. the 5090)**: use a dedicated conda env per engine
  (`conda create -n vllm python=3.12`, `conda create -n sglang python=3.12`),
  then plain `pip install vllm` / `pip install 'sglang[all]'` inside that env.
  Don't install into `base` — these pull large, fast-moving dependency trees.
  A `docker images` check may surface an existing `lmsysorg/sglang:blackwell`
  image on an x86_64+Blackwell host; per this project's convention, ignore it
  and install via conda anyway for consistency with the rest of the fleet —
  don't silently switch stacks based on what's locally convenient.

  **SGLang JIT kernel compilation needs a host g++ with C++20 support
  (`<concepts>`).** Ubuntu 20.04's default `g++` (v9.4) lacks it, producing
  `RuntimeError: ninja exited with status 1` with `fatal error: concepts: No
  such file or directory` buried in the ninja stdout. `apt install g++-11`
  (or newer) fixes the missing header, but **setting `CC`/`CXX` env vars does
  NOT make `nvcc` use it** — `nvcc` resolves its host compiler via `PATH`
  lookup (or `-ccbin`), not the generic `CC`/`CXX` conventions. Confirmed
  2026-07-21: installing g++-11 and exporting `CC=/usr/bin/gcc-11
  CXX=/usr/bin/g++-11` still failed with the same "unsupported host
  compiler" warning from nvcc. Fix that worked: symlink `g++`/`gcc` to the
  newer versions inside a dedicated directory
  (`ln -sf /usr/bin/g++-11 ~/somewhere/gcc11_bin/g++`) and put *that
  directory first* on `PATH` so plain `which g++` resolves to it — this is
  what `nvcc`'s host-compiler lookup actually respects. Also clear any stale
  JIT cache from prior failed compiles before retrying
  (`rm -rf ~/.cache/tvm-ffi` for SGLang) — a half-built cache entry can mask
  whether the fix actually worked.

  **Check `which nvcc` before running anything, even though vLLM/SGLang don't
  need it to install.** A host can have a stale system `nvcc` (e.g. `/usr/bin/nvcc`
  at CUDA 10.1, left over from ancient tooling) shadowing a much newer
  `/usr/local/cuda-13.x/bin/nvcc` in PATH. FlashInfer's JIT kernel compiler
  (used by vLLM for sampling ops) picks up whichever `nvcc` is on PATH at
  runtime to compile arch-specific kernels — if it's the stale one, you get a
  **misleading** error: `RuntimeError: FlashInfer requires GPUs with sm75 or
  higher`, even on a GPU that's sm90/sm100/sm120 and clearly exceeds that bar.
  Confirmed 2026-07-21 on a Blackwell (sm120) 5090: fixed by exporting
  `PATH=/usr/local/cuda-13.2/bin:$PATH` and `CUDA_HOME=/usr/local/cuda-13.2`
  before launching the vLLM process. If you see this error, check `nvcc
  --version` for a suspiciously old release date before assuming the GPU is
  actually the problem.

  **After fixing that, you may then hit `FileNotFoundError: ... 'ninja'`** —
  this is a second, independent PATH issue. `pip show ninja` / `pip install
  ninja` inside the conda env can report "already satisfied" while the
  `ninja` *executable* still isn't found by a JIT-compile subprocess call.
  This happens because invoking the interpreter via its absolute path
  (`~/miniforge3/envs/vllm/bin/python -c '...'`) does NOT put that env's
  `bin/` on `PATH` for child processes it spawns — so `subprocess` calls to
  `ninja` fail even though `~/miniforge3/envs/vllm/bin/ninja` exists and
  works fine when invoked directly. Fix: explicitly prepend the env's `bin`
  dir to `PATH` too, not just the CUDA toolkit's:
  `export PATH=$HOME/miniforge3/envs/vllm/bin:/usr/local/cuda-13.2/bin:$PATH`.
  Confirmed 2026-07-21 — this combination (both PATH entries) got
  `microsoft/Phi-4-mini-instruct` to load and generate successfully via
  vLLM on the 5090.

## Model selection: check parameter count and quantization availability before downloading

Don't assume a model name implies its deployable size. Concretely hit while
scoping this skill (2026-07-21):
- "Llama 4 Scout 17B" is **109B total params, 17B active** (MoE) — the 17B is
  the active-parameter count, not total disk/VRAM footprint. Needs int4/AWQ
  quantization (~50-60GB) to fit a single GPU, not "it's a 17B, that's small."
- Frontier-scale open models (GLM-5.2, DeepSeek V4, Kimi K2.7, MiniMax M3) do
  NOT have single-GPU-friendly HF/vLLM quantizations even when GGUF/Ollama
  quantizations exist for llama.cpp-family runtimes — the vLLM-compatible
  quant releases for these models are typically calibrated for and validated
  only on multi-GPU (TP=2+) setups, sometimes requiring patched/experimental
  vLLM forks. Verify TP requirements and multi-GPU-only caveats on the specific
  quantized repo's model card before downloading — don't assume "quantized"
  means "single-GPU."
- If the user wants a comparably-capable *small* model instead, DeepSeek does
  publish genuinely small standalone distillations
  (`deepseek-ai/DeepSeek-R1-Distill-Qwen-32B`, `-14B`, `-8B`) that are real
  dense models runnable on one GPU — **but check the weight dtype before
  downloading, not just the parameter count.** The base
  `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` repo ships BF16 weights (~69GB on
  disk); loading it in vLLM on a 32GB-VRAM card (the 5090) OOMs
  (`torch.OutOfMemoryError`, model weights alone consumed ~30.9GB even with
  `gpu_memory_utilization=0.85`) — confirmed 2026-07-22. A 32B dense model at
  32GB VRAM needs an actual quantized checkpoint (AWQ/GPTQ int4, e.g.
  `Valdemardi/DeepSeek-R1-Distill-Qwen-32B-AWQ`), not the BF16 original. This
  wastes a full download+load cycle if you don't check first — the parameter
  count alone ("32B") doesn't tell you whether a specific repo's dtype fits
  your VRAM. As of this writing there is no equivalent small Kimi/Moonshot
  release — don't imply one exists.

## Why Ollama profiling is not a one-liner (only relevant if profiling Ollama itself)

Ollama normally runs as a long-lived `systemd` service (`User=ollama`). Both `nsys`
and `ncu` only know how to **wrap a process at launch** — neither can attach to an
already-running service. So capturing a profile always means:

1. stop the systemd unit
2. manually relaunch `ollama serve` wrapped in `nsys profile` / `ncu`, as the
   `ollama` user, with a writable `TMPDIR`
3. fire real inference requests at it (via `curl` to `/api/generate`, or reuse
   whatever benchmark script the user already has)
4. stop the profiler cleanly so it flushes the report
5. restore the systemd service to normal management

Skipping any of these steps produces silent failures: permission-denied on
`/tmp/nvidia/nsight_systems`, orphaned processes after SSH disconnects, or a
report file with zero captured kernels. **ncu in particular is unreliable
against Ollama for the fork/orphan reasons above — nsys is the practical
option if Ollama itself must be profiled; treat ncu-on-Ollama as unsupported
until someone finds a clean shutdown path.**

## Preconditions to verify first

Run these checks before touching the service — don't assume:

```bash
ssh $HOST "which nsys; nsys --version"
ssh $HOST "which ncu || ls /usr/local/cuda-*/bin/ncu 2>/dev/null"   # often not on PATH
ssh $HOST "echo <sudo_pw> | sudo -S -v && echo SUDO_OK"              # confirm sudo works
ssh $HOST "cat /etc/systemd/system/ollama.service"                  # get ExecStart, User, PATH env
```

If `ncu` isn't on `PATH`, check `dpkg -l | grep -i nsight` and
`/usr/local/cuda-*/bin/` — it's frequently installed but not linked into PATH.

Confirm GPU counter access isn't locked down before assuming ncu needs root:

```bash
ssh $HOST "/path/to/ncu --target-processes all -c 1 nvidia-smi 2>&1 | tail -5"
```
A clean run (even with "No kernels were profiled" for a non-CUDA target) means
counters are accessible without extra driver config. An `ERR_NVGPUCTRPERM`
error means you'll need to fix `NVreg_RestrictProfilingToAdminUsers` (needs a
driver reload / reboot — flag this to the user, don't just push through).

## Running it

Use `scripts/profile_ollama.sh`, which encodes the full stop → relaunch → test →
stop → restore cycle. It is deliberately NOT fully unattended — restarting a
production-ish service is disruptive, so confirm with the user first (see
"Before you run" below).

```bash
scripts/profile_ollama.sh \
  --host <user>@<host> \
  --sudo-pass "$SUDO_PASS" \
  --model gemma4:26b \
  --mode nsys \
  --outdir /tmp/nsys_out \
  --local-outdir "/path/to/save/results"
```

Key flags:
- `--mode nsys|ncu|both` — nsys captures a full CUDA/OS-runtime timeline (fast,
  low overhead, good for "where does the time go" questions). ncu captures
  per-kernel hardware counters (register usage, memory throughput, occupancy)
  but replays each kernel multiple times — **do not run ncu against a full
  multi-hundred-token generation**, it will take drastically longer than the
  un-profiled request (potentially many minutes to hours) or effectively hang.
  For `--mode ncu`, the script caps kernel capture with `-c <n>` / a short
  prompt by default — override only if the user explicitly wants exhaustive
  kernel coverage and accepts the runtime cost.
- `--prompts-file` — optional file of prompts to send during the capture
  window (defaults to a short/long/code triplet matching prior benchmark
  conventions in this project). Keep the ncu prompt short regardless.
- The script always restores the systemd service in a `trap ... EXIT`, even on
  failure, so a crash mid-script doesn't leave the host without Ollama.

## Before you run

This stops a running Ollama service, even if other sessions/users are relying
on it, for the duration of the capture (seconds to a few minutes for nsys;
potentially much longer for ncu on anything beyond a trivial prompt). Confirm
with the user before invoking this on a shared/production host — don't treat
a prior approval for one host or one run as blanket approval for future runs.

## After running gemma4:26b nsys on 5090 (2026-07-21) — what worked

- `TMPDIR` must point somewhere the `ollama` user can write — `/tmp/nvidia/...`
  is commonly owned by whichever user first created it (often not `ollama`),
  so `nsys`'s default temp location silently fails. Point `TMPDIR` at a
  freshly-created `chmod 777` scratch dir instead.
- Launch nsys with `sudo -u ollama bash -c '... nohup nsys profile ... &
  disown ...'` so it isn't tied to the SSH session and survives disconnects.
- To stop a `--duration=0` capture cleanly, use `nsys stop
  --session=<session-name>` (visible in `ps aux` as
  `--session-name profile-<pid>`), run as the same user (`sudo -u ollama`) —
  `nsys sessions list` from a different user context returns empty even
  though a session is active.
- Validate the result immediately with `nsys stats --report cuda_gpu_kern_sum
  <file>.nsys-rep` — a report with real kernel names (`mul_mat_q`,
  `flash_attn_ext_f16`, `rms_norm_f32`, ...) confirms the capture actually
  contains inference work, not just idle time.
- Restoring the service: `pkill -f 'nsys profile.*ollama serve'` can kill the
  SSH command itself (exit 255) if it matches too broadly — reconnect and
  re-check with `ps aux` before assuming failure; then `systemctl start
  ollama` and confirm `systemctl is-active ollama` + a live `/api/tags` call.

## Analyzing results

- `nsys stats --report cuda_gpu_kern_sum <file>.nsys-rep` — kernel time breakdown
- `nsys stats --report cuda_api_sum <file>.nsys-rep` — CUDA API call overhead
- `nsys stats --report gpu_gaps_sum <file>.nsys-rep` — GPU idle gaps (useful for
  spotting host-side bottlenecks, e.g. tokenization or HTTP overhead between
  kernel launches)
- For ncu: `ncu --import <file>.ncu-rep --page details` or open in the
  Nsight Compute UI for occupancy/memory-throughput/roofline analysis.

Pull `.nsys-rep` / `.ncu-rep` files back with `scp` — they're binary and must
be opened with the matching Nsight version (or newer) to render correctly.
