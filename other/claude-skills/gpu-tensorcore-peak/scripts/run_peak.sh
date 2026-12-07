#!/bin/bash
# Tensor Core 峰值实测 —— 自动扫 NACC 取饱和值，自动拒绝 DCE 结果。
#
# 用法:
#   ./run_peak.sh                    # 自动探测 arch，扫默认 NACC 集合
#   ./run_peak.sh --arch sm_110a     # 指定 arch
#   ./run_peak.sh --nacc "1 2 4 8"   # 指定要扫的 NACC
#   ./run_peak.sh --quick            # 只跑 NACC=4，快速看一眼
#
# 退出码: 0=成功 1=编译失败 2=GPU 被占用(数据不可信) 3=全部 DCE
set -u

# ⚠️ 必须锁 C locale。实测某台机器 LC_NUMERIC=id_ID.UTF-8，awk 的 printf
# 会把小数点输出成逗号（223.0 -> "223,0"），后续解析全部错位、数字被截断。
# 这类 bug 只在特定机器上出现，本地测不出来。
export LC_ALL=C LC_NUMERIC=C

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$SCRIPT_DIR/tc_peak.cu"
NACC_SET="1 2 4 8 12 16"
ARCH=""
QUICK=0

while [ $# -gt 0 ]; do
  case "$1" in
    --arch)  ARCH="$2"; shift 2 ;;
    --nacc)  NACC_SET="$2"; shift 2 ;;
    --quick) QUICK=1; NACC_SET="4"; shift ;;
    --src)   SRC="$2"; shift 2 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

[ -f "$SRC" ] || { echo "找不到 $SRC"; exit 1; }

# ---------------------------------------------------------------- 找 nvcc
NVCC=""
for c in /usr/local/cuda-13.2/bin/nvcc /usr/local/cuda-13.0/bin/nvcc \
         /usr/local/cuda-12.6/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null)"; do
  [ -x "$c" ] && { NVCC="$c"; break; }
done
[ -n "$NVCC" ] || { echo "找不到 nvcc"; exit 1; }

# ---------------------------------------------------------------- 探测 arch
if [ -z "$ARCH" ]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')
  case "$CC" in
    120) ARCH=sm_120a ;;
    110) ARCH=sm_110a ;;
    100) ARCH=sm_100a ;;
    87)  ARCH=sm_87 ;;
    89)  ARCH=sm_89 ;;
    90)  ARCH=sm_90a ;;
    "")  echo "无法探测 compute cap，请用 --arch 指定"; exit 1 ;;
    *)   ARCH="sm_${CC}" ;;
  esac
fi

# fp8 只有 sm_89+ 有（sm_87 没有）
FP8FLAG=""
case "$ARCH" in
  sm_87|sm_8[0-6]*) FP8FLAG="" ;;
  *) FP8FLAG="-DFP8_OK=1" ;;
esac

echo "=== nvcc: $NVCC"
echo "=== arch: $ARCH  ${FP8FLAG:+(fp8 已启用)}"

# ---------------------------------------------------------------- GPU 占用检查
# 这一步很重要：共用机器上别人的进程会让数字"稳定但错误"。
BUSY=$(nvidia-smi --query-compute-apps=pid,used_memory,process_name \
        --format=csv,noheader 2>/dev/null)
if [ -n "$BUSY" ]; then
  echo ""
  echo "⚠️  警告: GPU 上有其它进程在跑 —— 测出来的峰值会偏低且不可信"
  echo "$BUSY" | sed 's/^/      /'
  echo "      判据: 看下面 FFMA 对照是否 >= 90%。低于 90% 说明在跟别人抢 SM。"
  echo ""
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
BEST_FILE="$TMP/best"
: > "$BEST_FILE"

echo ""
echo "=== 扫 NACC: $NACC_SET （每种精度各自取饱和值）==="
echo ""

for NACC in $NACC_SET; do
  BIN="$TMP/tc_$NACC"
  if ! "$NVCC" -arch="$ARCH" -O3 $FP8FLAG -DNACC="$NACC" -o "$BIN" "$SRC" 2>"$TMP/err_$NACC"; then
    echo "  NACC=$NACC  编译失败:"
    head -3 "$TMP/err_$NACC" | sed 's/^/      /'
    continue
  fi
  OUT=$("$BIN" 2>/dev/null)
  [ -n "$OUT" ] || { echo "  NACC=$NACC  运行失败"; continue; }

  echo "$OUT" | grep -E "m16n8k|FFMA" | while IFS= read -r line; do
    printf "  NACC=%-3s %s\n" "$NACC" "$(echo "$line" | sed 's/^  //')"
  done
  # 记录每条有效结果（DCE 的行不含数字，天然被过滤）。
  # 字段: 名字 指令 值 单位 每SM每clk   -> 存成 名字\t值\tNACC\t每SM每clk
  echo "$OUT" | grep -E "m16n8k|FFMA" | grep -vi "DCE" \
    | awk -v n="$NACC" '{
        if ($1 == "fp32") { name="fp32 FFMA"; val=$3; persm=$5 }
        else              { name=$1" "$2;      val=$3; persm=$5 }
        if (val+0 > 0) print name"\t"val"\t"n"\t"persm
      }' >> "$BEST_FILE"
  echo ""
done

# ---------------------------------------------------------------- 汇总
echo "=== 峰值汇总（各精度取扫描中的最大有效值）==="
echo ""
if [ ! -s "$BEST_FILE" ]; then
  echo "  ❌ 没有任何有效结果 —— 全部被 DCE 或编译失败"
  echo "     试试更小的 NACC: ./run_peak.sh --nacc \"1 2\""
  exit 3
fi

printf "  %-18s %12s   %s\n" "精度" "峰值" "最优 NACC"
printf "  %s\n" "------------------------------------------------"
# 按名字分组、值降序 -> 每组第一条就是该精度的饱和峰值
sort -t"$(printf '\t')" -k1,1 -k2,2gr "$BEST_FILE" | awk -F'\t' '
  !seen[$1]++ { printf "  %-18s %12.1f   NACC=%s\n", $1, $2, $3 }
'

# ---------------------------------------------------------------- 可信度自检
# 取 FFMA 的最大 每SM每clk（第 4 列）
PERSM=$(awk -F'\t' '$1 ~ /FFMA/ {if ($4+0 > m) m=$4+0} END{if (m>0) printf "%.1f", m}' "$BEST_FILE")

echo ""
echo "=== 可信度自检 ==="
# GeForce 卡（sm_86/89/120 等消费级）把 fp32 累加吞吐砍半，FFMA 本来就只有
# ~60% 规格 —— 那是硬件设计，不是干扰。所以阈值要分档，否则每次都误报。
case "$ARCH" in
  sm_120*|sm_89*|sm_86*|sm_75*) FLOOR=55; TIER="GeForce（fp32 累加砍半，~60% 正常）" ;;
  *)                            FLOOR=90; TIER="数据中心/Jetson（应 >=90%）" ;;
esac
if [ -n "$PERSM" ]; then
  PCT=$(awk -v p="$PERSM" 'BEGIN{printf "%.0f", p/256*100}')
  echo "  fp32 FFMA 对照: $PERSM FLOP/SM/clk = ${PCT}% 规格(256)"
  echo "  档位: $TIER  -> 下限 ${FLOOR}%"
  if [ "$PCT" -lt "$FLOOR" ]; then
    echo "  ❌ 低于下限 —— **数据可能不可信**。先查 utilization："
    echo "       nvidia-smi --query-gpu=utilization.gpu --format=csv"
    echo "     util 高 = 真被占用，等空闲重跑；util=0 = 只占显存不占算力，"
    echo "     那就重跑三次看一致性，一致就可用（见 SKILL.md 陷阱 5）。"
    exit 2
  else
    echo "  ✅ 达到下限，测量框架正常，峰值数字可用"
  fi
else
  echo "  ⚠️  拿不到 FFMA 对照值，无法判断可信度"
fi
# GPU 利用率快照 —— 判断"低于下限"到底是干扰还是架构特性的关键一手
UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null | head -1)
[ -n "$UTIL" ] && echo "  GPU 利用率快照: $UTIL （测完后采样；0% 说明没在跟别人抢算力）"

echo ""
echo "=== ⚠️ 解读前必读 ==="
echo "  本基准只测 mma.sync（同步 warp 级管道）的峰值。"
echo "  在有 tcgen05 的设备（sm_100 B200 / sm_110 Thor）上，cuBLAS 走异步 TC，"
echo "  **实达吞吐会超过这里测出的\"峰值\"** —— 那不是测量错误，是测错了管道。"
echo "  判据: 拿 cuBLAS 实达跟上表比，若 实达 > 峰值，说明该设备主力管道不是 mma.sync。"
echo "  验证: ncu 查 sm__inst_executed_pipe_tensor.sum，反推每条指令的 FLOP 数；"
echo "        远大于 4096（一条 mma.sync.m16n8k16）就是 tcgen05。"
