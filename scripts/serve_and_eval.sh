#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server, run the verifier eval against it, stop the server.
#
# Usage:
#   scripts/serve_and_eval.sh MODEL_ID CONFIG [extra `vllm serve` args...]
# Env:
#   PORT (8000)  GPU (0)  MAX_LEN (4096)  MAX_SEQS (64)  WAIT_S (1200)  PYTHON (python)
#   AFTER_EVAL: optional shell command run while the server is still up (e.g. a benchmark)
set -euo pipefail

MODEL="$1"
CONFIG="$2"
shift 2
PORT="${PORT:-8000}"
GPU="${GPU:-0}"
MAX_LEN="${MAX_LEN:-4096}"
MAX_SEQS="${MAX_SEQS:-64}"
WAIT_S="${WAIT_S:-1200}"
PYTHON="${PYTHON:-python}"

# Some images (e.g. Kaggle) ship an empty CUDA stubs dir, so JIT-compiled kernels
# (FlashInfer) fail to link with "cannot find -lcuda". Point the linker at the driver.
for d in /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
  if [ -e "$d/libcuda.so" ]; then
    export LIBRARY_PATH="$d:${LIBRARY_PATH:-}"
    break
  fi
done

mkdir -p outputs/logs
LOG="outputs/logs/vllm_${MODEL//\//_}.log"

# T4 (compute 7.5) has no bfloat16, so force float16.
# MAX_SEQS caps concurrent sequences; hybrid models (Gated DeltaNet / Mamba) need one
# state slot per sequence and fail to start on a 16 GB card with vLLM's default of 256.
CUDA_VISIBLE_DEVICES="$GPU" vllm serve "$MODEL" \
  --port "$PORT" \
  --dtype half \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --gpu-memory-utilization 0.90 \
  "$@" >"$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT

echo "waiting for vLLM ($MODEL) on port $PORT, log: $LOG"
up=0
for ((i = 0; i < WAIT_S; i += 5)); do
  if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
    echo "server up after ${i}s"
    up=1
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "vLLM exited early. Last log lines:"
    tail -n 60 "$LOG"
    exit 1
  fi
  sleep 5
done
if [ "$up" -ne 1 ]; then
  echo "timed out after ${WAIT_S}s. Last log lines:"
  tail -n 60 "$LOG"
  exit 1
fi

"$PYTHON" scripts/eval_verifier.py --config "$CONFIG"

if [ -n "${AFTER_EVAL:-}" ]; then
  echo "running while the server is up: $AFTER_EVAL"
  VLLM_LOG="$LOG" bash -c "$AFTER_EVAL"
fi
