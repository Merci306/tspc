#!/usr/bin/env bash
# 互联特性扫描:自动识别拓扑,按层级分组对照,并在传输中采样 PCIe link gen。
#
# 可移植:所有路径走环境变量,不写死任何机器。
#   PY        python 解释器(需含 torch + NCCL)。默认 python3
#   OUT       输出目录。默认 ./interconnect_out
#   ITERS     每档消息的计时次数。默认 30
#   NO_P2P    1 = 显式 NCCL_P2P_DISABLE=1(GeForce 上 P2P 本来就被禁,显式设避免
#             NCCL 卡在探测上)。默认 1;想对照可设 0
#
# 用法:
#   bash run_sweep.sh
#   PY=/path/to/env/bin/python OUT=/data/probe bash run_sweep.sh
set -u

PY="${PY:-python3}"
OUT="${OUT:-./interconnect_out}"
ITERS="${ITERS:-30}"
NO_P2P="${NO_P2P:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE="$HERE/nccl_probe.py"
LOG="$OUT/sweep.log"

mkdir -p "$OUT"
command -v nvidia-smi >/dev/null || { echo "没有 nvidia-smi,退出" >&2; exit 1; }
[ -f "$PROBE" ] || { echo "找不到 $PROBE" >&2; exit 1; }

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)

# ---------- 从 topo 矩阵里挑出"同层级"和"跨层级"两个 GPU 对 ----------
# nvidia-smi topo -m 的连接类型强弱:NV# > PIX > PXB > PHB > NODE > SYS
pick_pairs() {
  nvidia-smi topo -m 2>/dev/null | awk -v n="$NGPU" '
    /^GPU[0-9]+/ {
      row = $1; gsub(/GPU/, "", row); r = row + 0
      for (c = 0; c < n; c++) {
        v = $(c + 2)
        if (r < c && v != "X") print r "," c, v
      }
    }'
}

echo "=========== 互联特性扫描 ===========" | tee "$LOG"
{
  echo "GPU 数量: $NGPU   NCCL_P2P_DISABLE=$NO_P2P   iters=$ITERS"
  echo
  echo "=== 拓扑矩阵 ==="
  nvidia-smi topo -m 2>/dev/null | head -n $((NGPU + 3))
  echo
  echo "=== 各 GPU 对的连接类型 ==="
  pick_pairs
  echo
  echo "=== PCIe link:空闲时(注意会动态降频,这个读数不可当能力上限)==="
  nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current \
             --format=csv
} >> "$LOG" 2>&1

# ---------- 传输中采样 PCIe:空闲读数是假的 ----------
if [ "$NGPU" -ge 2 ]; then
  {
    echo
    echo "=== PCIe link:传输中(应能看到参与传输的卡升档)==="
  } >> "$LOG"
  ( CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=$NO_P2P NCCL_IB_DISABLE=1 \
    "$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=29650 \
      "$PROBE" --tag warm --iters 200 >/dev/null 2>&1 ) &
  BG=$!
  sleep 3
  for _ in $(seq 1 10); do
    nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current \
               --format=csv,noheader | paste -sd' | ' >> "$LOG"
    sleep 1
  done
  wait $BG 2>/dev/null
fi

# ---------- 逐组扫描 ----------
run_one() {   # run_one <tag> <devs> <nproc> <port>
  local tag="$1" devs="$2" np="$3" port="$4"
  { echo; echo "########## $tag  (GPU $devs, world=$np)"; } >> "$LOG"
  CUDA_VISIBLE_DEVICES="$devs" NCCL_P2P_DISABLE=$NO_P2P NCCL_IB_DISABLE=1 \
    "$PY" -m torch.distributed.run --nproc_per_node="$np" --master_port="$port" \
      "$PROBE" --tag "$tag" --iters "$ITERS" --json "$OUT/nccl_$tag.json" \
      2>&1 | grep -vE "^W[0-9]|site-packages|OMP_NUM_THREADS|^\*+$" >> "$LOG"
}

PORT=29511
declare -A SEEN_KIND
while read -r pair kind; do
  [ -z "${pair:-}" ] && continue
  # 每种连接类型只测一对,避免重复
  if [ -z "${SEEN_KIND[$kind]:-}" ]; then
    SEEN_KIND[$kind]=1
    run_one "${kind}-${pair//,/-}" "$pair" 2 "$PORT"
    PORT=$((PORT + 1))
  fi
done < <(pick_pairs)

# 全卡
if [ "$NGPU" -ge 2 ]; then
  ALL=$(seq -s, 0 $((NGPU - 1)))
  run_one "ALL${NGPU}" "$ALL" "$NGPU" "$PORT"
fi

echo "ALL_DONE" >> "$LOG"
echo "完成 -> $LOG   (JSON: $OUT/nccl_*.json)"
echo
echo "按这个顺序读结果:"
echo "  1. 延迟地板(最小两档中位)-> decode 的天花板"
echo "  2. 拐点(带宽开始上升的那一档)-> 低于它,加带宽无用"
echo "  3. 峰值总线带宽 -> prefill / 大 batch 的天花板"
echo "  4. 不同连接类型之间的差值 -> 延迟和带宽可能只有一个受影响"
