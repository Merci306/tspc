#!/bin/bash
# 对远程主机上以 systemd 方式运行的 Ollama 服务做 nsys / ncu GPU profiling。
#
# 用法:
#   profile_ollama.sh --host <user>@<host> --sudo-pass "$SUDO_PASS" --model gemma4:26b \
#       --mode nsys --outdir /tmp/nsys_out --local-outdir ./results [--prompts-file prompts.txt]
#
# 前提(脚本不会自动处理,需先由调用者确认):
#   - 目标主机上装了 nsys(必须),ncu 视 --mode 而定
#   - 登录用户能 sudo(密码通过 --sudo-pass 传入,不会落盘,只在本次会话内使用)
#   - Ollama 是 systemd 服务,单元文件里有 User=ollama
#
# 这个脚本会真实停止/重启目标主机上的 Ollama 服务,请勿在未经用户确认的情况下对
# 共享/生产主机运行。

set -euo pipefail

MODE="nsys"
OUTDIR="/tmp/ollama_profile_out"
LOCAL_OUTDIR="."
PROMPTS_FILE=""
NCU_MAX_KERNELS=200   # ncu 模式下限制回放的 kernel 数量,避免长文本生成导致 ncu 跑到天荒地老

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --sudo-pass) SUDO_PASS="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --outdir) OUTDIR="$2"; shift 2 ;;
    --local-outdir) LOCAL_OUTDIR="$2"; shift 2 ;;
    --prompts-file) PROMPTS_FILE="$2"; shift 2 ;;
    --ncu-max-kernels) NCU_MAX_KERNELS="$2"; shift 2 ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

: "${HOST:?必须提供 --host}"
: "${SUDO_PASS:?必须提供 --sudo-pass}"
: "${MODEL:?必须提供 --model}"

SSH="ssh -o StrictHostKeyChecking=no $HOST"
TAG="$(echo "$MODEL" | tr ':/' '__')_$(date +%s)"

if [ -z "$PROMPTS_FILE" ]; then
  PROMPTS=(
    "用一句话介绍一下你自己。"
    "请详细解释一下 Transformer 架构中自注意力机制的工作原理,包括 Query/Key/Value 的计算过程,尽量讲清楚细节,至少写500字。"
    "用 Python 写一个快速排序算法,并附上时间复杂度分析和一个使用示例。"
  )
else
  mapfile -t PROMPTS < "$PROMPTS_FILE"
fi

echo "==> 检查 sudo / nsys / ncu 是否就绪"
$SSH "echo $SUDO_PASS | sudo -S -v" || { echo "sudo 密码验证失败,中止" >&2; exit 1; }
$SSH "which nsys" >/dev/null || { echo "远程主机上找不到 nsys,中止" >&2; exit 1; }
NCU_BIN=$($SSH "which ncu 2>/dev/null || ls /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1")
if [ "$MODE" != "nsys" ] && [ -z "$NCU_BIN" ]; then
  echo "远程主机上找不到 ncu(--mode $MODE 需要),中止" >&2
  exit 1
fi

echo "==> 读取 ollama.service 获取 PATH 环境变量"
SERVICE_PATH=$($SSH "grep -oP '(?<=PATH=)[^\"]+' /etc/systemd/system/ollama.service" || true)
[ -z "$SERVICE_PATH" ] && SERVICE_PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

echo "==> 停止 systemd 管理的 ollama 服务"
$SSH "echo $SUDO_PASS | sudo -S systemctl stop ollama"
sleep 2

# 无论后面成功与否,退出前都要恢复 systemd 服务管理,避免留下没有 Ollama 的主机
cleanup() {
  echo "==> 恢复 ollama systemd 服务"
  $SSH "sudo -n pkill -f 'nsys profile.*ollama serve' 2>/dev/null; sudo -n pkill -f 'ncu .*ollama serve' 2>/dev/null; true" 2>/dev/null || \
    $SSH "echo $SUDO_PASS | sudo -S bash -c \"pkill -f 'nsys profile.*ollama serve' 2>/dev/null; pkill -f 'ncu .*ollama serve' 2>/dev/null; true\""
  sleep 2
  $SSH "echo $SUDO_PASS | sudo -S systemctl start ollama" || true
  sleep 3
  $SSH "systemctl is-active ollama" || echo "警告: ollama 服务未能确认恢复为 active,请手动检查" >&2
}
trap cleanup EXIT

$SSH "mkdir -p $OUTDIR/tmp && chmod 777 $OUTDIR $OUTDIR/tmp"

case "$MODE" in
  nsys|both)
    echo "==> 用 nsys 包裹重新拉起 ollama serve"
    $SSH "echo $SUDO_PASS | sudo -S -u ollama bash -c '
      export PATH=$SERVICE_PATH
      export TMPDIR=$OUTDIR/tmp
      cd $OUTDIR
      nohup nsys profile --output=ollama_${TAG} --force-overwrite=true --trace=cuda,osrt --duration=0 /usr/local/bin/ollama serve > nsys_launch_${TAG}.log 2>&1 &
      disown
    '"
    sleep 5
    NSYS_PID=$($SSH "pgrep -f 'nsys profile.*ollama serve' | head -1")
    [ -z "$NSYS_PID" ] && { echo "nsys 未能成功启动,查看日志:"; $SSH "cat $OUTDIR/nsys_launch_${TAG}.log"; exit 1; }
    echo "    nsys 已启动,session 进程 PID=$NSYS_PID"
    ;;
esac

echo "==> 等待 Ollama HTTP 服务就绪"
for i in $(seq 1 30); do
  if $SSH "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:11434/api/tags" | grep -q 200; then
    break
  fi
  sleep 1
done

echo "==> warmup 请求(加载模型)"
$SSH "curl -s http://127.0.0.1:11434/api/generate -d '{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false}'" > /dev/null

if [ "$MODE" = "nsys" ] || [ "$MODE" = "both" ]; then
  echo "==> 在 nsys 采集窗口内发送测试 prompt"
  for p in "${PROMPTS[@]}"; do
    echo "    -> ${p:0:20}..."
    $SSH "curl -s http://127.0.0.1:11434/api/generate -d '{\"model\":\"$MODEL\",\"prompt\":$(python3 -c "import json,sys; print(json.dumps(sys.argv[1]))" "$p" 2>/dev/null || echo "\"$p\""),\"stream\":false}'" > /dev/null
  done

  echo "==> 停止 nsys 采集并导出报告"
  SESSION_NAME=$($SSH "ps aux | grep 'nsys --start-agent' | grep -v grep | grep -oP '(?<=--session-name )\S+'" | head -1)
  $SSH "echo $SUDO_PASS | sudo -S -u ollama bash -c 'export TMPDIR=$OUTDIR/tmp; nsys stop --session=$SESSION_NAME'"
  echo "    报告: $OUTDIR/ollama_${TAG}.nsys-rep"

  mkdir -p "$LOCAL_OUTDIR"
  scp -o StrictHostKeyChecking=no "$HOST:$OUTDIR/ollama_${TAG}.nsys-rep" "$LOCAL_OUTDIR/" 2>&1 || echo "警告: 报告拉取失败,请手动 scp"

  echo "==> kernel 摘要预览"
  $SSH "nsys stats --report cuda_gpu_kern_sum $OUTDIR/ollama_${TAG}.nsys-rep 2>&1 | head -20"
fi

if [ "$MODE" = "ncu" ] || [ "$MODE" = "both" ]; then
  echo "==> ncu 模式：ncu 必须像 nsys 一样包裹 ollama serve 本身的启动(curl 客户端不产生 CUDA 调用)"
  echo "    ncu 对每个 kernel 重放多次以采集计数器,开销远大于 nsys。用 -c $NCU_MAX_KERNELS 限制"
  echo "    只回放前 N 个 kernel launch,即便如此也只应对短 prompt 使用,长文本生成会导致运行"
  echo "    时间暴涨甚至实质挂起。ncu 通常需要被包裹进程退出才会落盘报告,所以会在采集完请求后"
  echo "    主动结束这次手动拉起的 ollama serve(随后由 cleanup 统一恢复 systemd 服务)。"

  if [ "$MODE" = "ncu" ]; then
    # 仅 ncu 模式时,前面没有跑过 nsys 分支来拉起服务,这里需要自己拉起一次
    $SSH "echo $SUDO_PASS | sudo -S -u ollama bash -c '
      export PATH=$SERVICE_PATH
      export TMPDIR=$OUTDIR/tmp
      cd $OUTDIR
      nohup $NCU_BIN --target-processes all -c $NCU_MAX_KERNELS -o ollama_${TAG}_ncu --force-overwrite \
        /usr/local/bin/ollama serve > ncu_launch_${TAG}.log 2>&1 &
      disown
    '"
    sleep 5
    NCU_PID=$($SSH "pgrep -f '$NCU_BIN.*ollama serve' | head -1")
    [ -z "$NCU_PID" ] && { echo "ncu 未能成功启动,查看日志:"; $SSH "cat $OUTDIR/ncu_launch_${TAG}.log"; exit 1; }

    echo "==> 等待 Ollama HTTP 服务就绪(ncu 包裹下启动会更慢)"
    for i in $(seq 1 60); do
      if $SSH "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:11434/api/tags" | grep -q 200; then
        break
      fi
      sleep 2
    done
  fi

  echo "==> 发送一个短 prompt 触发 kernel 采集(ncu 模式下不要用长文本 prompt)"
  $SSH "curl -s http://127.0.0.1:11434/api/generate -d '{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false}'" > /dev/null || \
    echo "警告: 请求可能因 ncu 重放开销而显著变慢或超时,这是预期行为,不代表失败"

  echo "==> 结束手动拉起的 ncu 包裹进程,使其落盘报告"
  $SSH "echo $SUDO_PASS | sudo -S -u ollama bash -c 'pkill -TERM -f \"$NCU_BIN.*ollama serve\" 2>/dev/null; true'"
  sleep 5

  scp -o StrictHostKeyChecking=no "$HOST:$OUTDIR/ollama_${TAG}_ncu.ncu-rep" "$LOCAL_OUTDIR/" 2>&1 || \
    echo "警告: ncu 报告拉取失败或未生成,请检查 $OUTDIR/ncu_launch_${TAG}.log"
fi

echo "==> 全部完成"
