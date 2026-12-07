#!/usr/bin/env bash
# 分批实测候选模型:下载 -> 架构支持检查 -> 冒烟生成 -> decode 吞吐 -> 工具调用。
# 每个模型独立一轮,失败不影响后续;结果汇总成 TSV。
#
# 设计要点(都是踩出来的):
#   * 先查**引擎注册表**再下权重 —— 架构不被支持时下 50 GB 纯属浪费。
#   * 用**进程内**的 bench_one_batch 测吞吐,不起 HTTP 服务
#     (服务把 GPU 活儿放在 spawn 的 scheduler 子进程里)。
#   * 每轮结束**等显存真的降下来**再开下一轮 —— 卸载是异步的,
#     立刻启动下一个会撞 OOM。
#   * 所有缓存指向 $WORK,不落主机根盘。
#
# 环境变量:
#   PY       含 sglang 的 python        (必填)
#   WORK     工作目录(权重+缓存+日志)  默认 ./batch_work
#   PROXY    出网代理                   可选
#   MODELS   候选清单文件               默认 scripts/candidates.txt
#   TP       张量并行度(按体积自动降级) 默认 auto
#
# 用法:
#   PY=/env/bin/python WORK=/data/bt bash batch_test.sh
#   PY=... MODELS=my_list.txt bash batch_test.sh
set -u

PY="${PY:-}"
[ -z "$PY" ] && { echo "必须设 PY=<含 sglang 的 python>" >&2; exit 2; }
WORK="${WORK:-./batch_work}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS="${MODELS:-$HERE/candidates.txt}"
[ -f "$MODELS" ] || { echo "找不到清单 $MODELS" >&2; exit 2; }

mkdir -p "$WORK"/{models,logs,cache}
export HF_HOME="$WORK/cache/hf"
export MODELSCOPE_CACHE="$WORK/cache/ms"
export XDG_CACHE_HOME="$WORK/cache/xdg"
export TRITON_CACHE_DIR="$WORK/cache/triton"
export TVM_FFI_CACHE_DIR="$WORK/cache/tvm"        # 不认 XDG,要单独设
export FLASHINFER_WORKSPACE_BASE="$WORK/cache/fi"
export TMPDIR="$WORK/cache/tmp"
mkdir -p "$HF_HOME" "$MODELSCOPE_CACHE" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" \
         "$TVM_FFI_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TMPDIR"
[ -n "${PROXY:-}" ] && { export HTTPS_PROXY="$PROXY"; export HTTP_PROXY="$PROXY"; }

ENVBIN="$(dirname "$PY")"
export PATH="$ENVBIN:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE=1

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
VRAM_GB=$((VRAM_GB / 1024))
RESULT="$WORK/results.tsv"
printf "model\tsize_gb\tarch\tsupported\ttp\tload_s\tdecode_tok_s\ttool_calls\tverdict\n" > "$RESULT"

echo "GPU: $NGPU 张 x ${VRAM_GB}GB   工作目录: $WORK"
echo

wait_vram() {   # 卸载是异步的,必须等显存真的降下来
  for _ in $(seq 1 40); do
    local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
                 | paste -sd+ | bc)
    [ "$u" -lt 2000 ] && return 0
    sleep 3
  done
  echo "   [警告] 显存未完全释放,继续可能 OOM"
}

# ---- 只查架构,不下权重:架构不支持就没必要下 50 GB ----
check_arch() {  # check_arch <repo_id>  -> 打印 "<arch> <yes|no>"
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json, os, sys, urllib.request
rid = sys.argv[1]
def get(u):
    r = urllib.request.Request(u, headers={"User-Agent": "curl/8"})
    return urllib.request.urlopen(r, timeout=30).read().decode("utf-8", "replace")
arch = "?"
try:
    cfg = json.loads(get(f"https://huggingface.co/{rid}/raw/main/config.json"))
    a = cfg.get("architectures") or []
    arch = a[0] if a else cfg.get("model_type", "?")
except Exception:
    pass
sup = "no"
try:
    from sglang.srt.models.registry import ModelRegistry
    sup = "yes" if arch in ModelRegistry.models else "no"
except Exception:
    sup = "?"
print(arch, sup)
PYEOF
}

while read -r repo || [ -n "$repo" ]; do
  case "$repo" in ""|\#*) continue ;; esac
  name="${repo//\//_}"
  log="$WORK/logs/$name.log"
  echo "══════ $repo"

  read -r arch sup <<<"$(check_arch "$repo")"
  arch="${arch:-?}"; sup="${sup:-?}"
  echo "   架构: $arch   SGLang 支持: $sup"
  if [ "$sup" = "no" ]; then
    printf "%s\t-\t%s\tno\t-\t-\t-\t-\t架构不支持,跳过下载\n" "$repo" "$arch" >> "$RESULT"
    echo "   跳过(架构不支持,省下一次下载)"; echo; continue
  fi

  # ---- 下载 ----
  dest="$WORK/models/$name"
  if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
    echo "   已存在,跳过下载"
  else
    echo "   下载中…"
    "$PY" - "$repo" "$dest" >>"$log" 2>&1 <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], max_workers=8)
PYEOF
    if [ $? -ne 0 ]; then
      printf "%s\t-\t%s\t%s\t-\t-\t-\t-\t下载失败\n" "$repo" "$arch" "$sup" >> "$RESULT"
      echo "   下载失败,详见 $log"; echo; continue
    fi
  fi
  sz=$(du -sBG "$dest" 2>/dev/null | cut -f1 | tr -d 'G')

  # ---- TP 自动降级:权重占单卡 80% 以上就加卡 ----
  tp=1
  while [ $((sz * 100 / (tp * VRAM_GB))) -gt 75 ] && [ "$tp" -lt "$NGPU" ]; do
    tp=$((tp * 2))
  done
  echo "   体积 ${sz}GB  ->  TP=$tp"

  # ---- 冒烟 + 吞吐(进程内,避免 spawn 子进程抓不到/测不准)----
  devs=$(seq -s, 0 $((tp - 1)))
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="$devs" timeout 1800 "$PY" -m sglang.bench_one_batch \
      --model-path "$dest" --tp-size "$tp" \
      --batch-size 1 --input-len 512 --output-len 32 \
      --mem-fraction-static 0.85 --trust-remote-code >>"$log" 2>&1
  rc=$?
  t1=$(date +%s)
  dt=$(grep -oE "median throughput: *[0-9.]+" "$log" | tail -1 | awk '{print $NF}')

  if [ -z "${dt:-}" ]; then
    # 取**最后一条真正抛出的异常**,不是第一条像错误的行。
    # 踩过:第一条是 "Custom allreduce failed ... peer access is not supported"
    # —— 那只是**警告**(日志里明写 To silence this warning, specify
    # --disable-custom-all-reduce),真正致命的是末尾的
    # "NotImplementedError: No compressed-tensors compatible scheme was found."
    # 抓第一条会把量化方案不兼容误报成互联问题。
    err=$(grep -oE "^[A-Za-z_.]*(Error|Exception|NotImplementedError)[^ ].*" "$log" \
          | tail -1 | cut -c1-110)
    [ -z "$err" ] && err=$(grep -iE "out of memory|CUDA error" "$log" | tail -1 | cut -c1-110)
    printf "%s\t%s\t%s\t%s\t%s\t-\t-\t-\t失败: %s\n" \
           "$repo" "$sz" "$arch" "$sup" "$tp" "${err:-见日志}" >> "$RESULT"
    echo "   失败: ${err:-见日志}"
  else
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t-\t可用\n" \
           "$repo" "$sz" "$arch" "$sup" "$tp" "$((t1-t0))" "$dt" >> "$RESULT"
    echo "   OK  decode ${dt} tok/s  (整轮 $((t1-t0))s)"
  fi

  pkill -9 -f "sglang" 2>/dev/null
  wait_vram
  echo
done < "$MODELS"

echo "═══════════ 汇总 ═══════════"
column -t "$RESULT"
echo
echo "结果: $RESULT   日志: $WORK/logs/"
