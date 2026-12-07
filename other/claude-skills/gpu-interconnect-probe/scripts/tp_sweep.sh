#!/usr/bin/env bash
# TP × batch 扫描:测真实模型上 TP 的**边际**通信成本(而非孤立 all-reduce 延迟)。
#
# 为什么用 sglang.bench_one_batch 而不是起 HTTP 服务:
#   推理引擎通常把 GPU 活儿放在 spawn 出来的 scheduler 子进程里
#   (SGLang 的 engine.py 硬编码 mp.set_start_method("spawn", force=True))。
#   包住服务进程 -> profiler 抓不到 kernel;而 bench_one_batch 是**进程内**跑的。
#
# 为什么要扫 batch:
#   TP 的 all-reduce 消息 = batch × hidden × dtype_bytes。
#   batch 从 1 涨到 32,消息从 10 KB 涨到 320 KB —— 正好跨过"延迟主导 -> 带宽主导"
#   的拐点。所以 batch 扫描本身就是在真实负载上定位那个拐点。
#
# 环境变量:
#   PY        含 sglang 的 python。默认 python3
#   OUT       输出目录。默认 ./tp_sweep_out
#   TPS       要测的 TP 列表。默认 "1 2 4"
#   BATCHES   要测的 batch 列表。默认 "1 4 16 32"
#   INLEN     prefill 长度。默认 512
#   OUTLEN    decode 步数。默认 32
#   MEMFRAC   --mem-fraction-static。默认 0.85
#   MAXREQ    --max-running-requests。默认 64
#             ** 不设会在 batch>1 时报
#             "alloc_req_slots runs out of memory ... available_size()=1" **
#
# 用法:
#   bash tp_sweep.sh /path/to/model
#   PY=/env/bin/python TPS="1 2 4" BATCHES="1 8 32" bash tp_sweep.sh /path/to/model
set -u

MODEL="${1:-}"
[ -z "$MODEL" ] && { echo "用法: $0 <model_path>" >&2; exit 2; }

PY="${PY:-python3}"
OUT="${OUT:-./tp_sweep_out}"
TPS="${TPS:-1 2 4}"
BATCHES="${BATCHES:-1 4 16 32}"
INLEN="${INLEN:-512}"
OUTLEN="${OUTLEN:-32}"
MEMFRAC="${MEMFRAC:-0.85}"
MAXREQ="${MAXREQ:-64}"

mkdir -p "$OUT"
RESULT="$OUT/results.tsv"
: > "$RESULT"
printf "tp\tbatch\tprefill_lat_s\tprefill_tok_s\tdecode_med_lat_s\tdecode_tok_s\n" >> "$RESULT"

NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
echo "模型: $MODEL"
echo "GPU:  $NGPU 张   TP: $TPS   batch: $BATCHES"
echo "输出: $OUT"
echo

for tp in $TPS; do
  if [ "$tp" -gt "$NGPU" ]; then
    echo "跳过 TP=$tp(只有 $NGPU 张卡)"; continue
  fi
  # DEVS 可覆盖:用来做"同 switch vs 跨 bridge"的同 TP 对照
  # 例:DEVS=0,1 (PIX) 与 DEVS=0,2 (NODE),TP 相同、只换链路层级
  devs="${DEVS:-$(seq -s, 0 $((tp - 1)))}"
  for bs in $BATCHES; do
    tag="tp${tp}_bs${bs}"
    log="$OUT/$tag.log"
    echo "== TP=$tp batch=$bs =="
    # 每个 (tp,batch) 单独一次 launch:多 batch 一次跑的话输出难以准确归属
    CUDA_VISIBLE_DEVICES="$devs" \
    NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
      "$PY" -m sglang.bench_one_batch \
        --model-path "$MODEL" \
        --tp-size "$tp" \
        --batch-size "$bs" \
        --input-len "$INLEN" \
        --output-len "$OUTLEN" \
        --mem-fraction-static "$MEMFRAC" \
        --max-running-requests "$MAXREQ" \
        --trust-remote-code \
        > "$log" 2>&1
    rc=$?

    # 取**最后一组** Benchmark 的数(前面那组是 warmup)
    pl=$(grep -oE "Prefill\. latency: [0-9.]+" "$log" | tail -1 | awk '{print $3}')
    pt=$(grep -oE "Prefill\..*throughput: *[0-9.]+" "$log" | tail -1 | awk '{print $NF}')
    dl=$(grep -oE "Decode\.  median latency: [0-9.]+" "$log" | tail -1 | awk '{print $4}')
    dt=$(grep -oE "median throughput: *[0-9.]+" "$log" | tail -1 | awk '{print $NF}')

    if [ -z "${dt:-}" ]; then
      echo "   失败(rc=$rc)。关键报错:"
      grep -iE "out of memory|RuntimeError|assert|Error" "$log" | head -3 | sed 's/^/     /'
      printf "%s\t%s\tFAIL\tFAIL\tFAIL\tFAIL\n" "$tp" "$bs" >> "$RESULT"
    else
      echo "   prefill ${pt} tok/s   decode ${dt} tok/s (每步 ${dl}s)"
      printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$tp" "$bs" "$pl" "$pt" "$dl" "$dt" >> "$RESULT"
    fi
  done
done

echo
echo "================ 汇总 ================"
column -t "$RESULT"
echo
echo "怎么读:"
echo "  * TP 扩展效率 = TP=n 的 decode_tok_s / (n × TP=1 同 batch 的 decode_tok_s)"
echo "    远低于 1 说明通信吃掉了并行收益。"
echo "  * batch 增大时若 TP 效率明显改善,说明消息变大后越过了延迟主导区 ——"
echo "    这正是「decode 该压延迟、prefill 才轮到带宽」的直接证据。"
echo "  * decode_med_lat_s 是**每步**延迟,是交互体验的直接指标;"
echo "    decode_tok_s 是聚合吞吐(= batch / 每步延迟),两者不要混用。"
echo
echo "结果: $RESULT"
