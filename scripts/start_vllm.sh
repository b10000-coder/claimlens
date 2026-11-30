#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server in the background and wait until it answers.
# The server keeps running after this script returns; its PID goes to outputs/logs/vllm_$PORT.pid.
#
# Usage:
#   scripts/start_vllm.sh MODEL_ID [extra `vllm serve` args...]
# Env:
#   PORT (8000)  GPU (0)  MAX_LEN (4096)  MAX_SEQS (64)  GPU_UTIL (0.90)  WAIT_S (1200)
set -euo pipefail

MODEL="$1"
shift
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
MAX_LEN="${MAX_LEN:-4096}"
MAX_SEQS="${MAX_SEQS:-64}"
GPU_UTIL="${GPU_UTIL:-0.90}"
WAIT_S="${WAIT_S:-1200}"

for d in /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
  if [ -e "$d/libcuda.so" ]; then
    export LIBRARY_PATH="$d:${LIBRARY_PATH:-}"
    break
  fi
done

mkdir -p outputs/logs
LOG="outputs/logs/vllm_${PORT}.log"
CUDA_VISIBLE_DEVICES="$GPU" setsid nohup vllm serve "$MODEL" \
  --port "$PORT" \
  --dtype half \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization "$GPU_UTIL" \
  "$@" >"$LOG" 2>&1 &
PID=$!
echo "$PID" >"outputs/logs/vllm_${PORT}.pid"

echo "waiting for vLLM ($MODEL) on GPU $GPU, port $PORT, log: $LOG"
for ((i = 0; i < WAIT_S; i += 5)); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
    echo "server up after ${i}s"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "vLLM exited early. Last log lines:"
    tail -n 60 "$LOG"
    exit 1
  fi
  sleep 5
done
echo "timed out after ${WAIT_S}s. Last log lines:"
tail -n 60 "$LOG"
kill "$PID" 2>/dev/null || true
exit 1
