#!/usr/bin/env bash
# Concurrency sweep against a running vLLM server.
#
# Usage:
#   scripts/bench_sweep.sh MODEL PREFIX [RESULT_DIR]
#   scripts/bench_sweep.sh Qwen/Qwen3-8B-AWQ t4-awq ~/results
#
# Runs one benchmark per concurrency level. Every request has the same
# input and output length, and --ignore-eos forces the full output length,
# so the runs are comparable. Each run writes a JSON result and a log.
#
# Optional environment variables:
#   BASE_URL            server address (default http://127.0.0.1:8000)
#   INPUT_LEN           random input tokens per request (default 512)
#   OUTPUT_LEN          output tokens per request (default 256)
#   CONCURRENCY_LEVELS  space-separated list (default "1 4 8 16 32")
#   BENCH_EXTRA_ARGS    extra flags for vllm bench serve,
#                       e.g. "--random-prefix-len 256" for a shared prompt prefix
set -euo pipefail

MODEL="${1:?model name, e.g. Qwen/Qwen3-8B-AWQ}"
PREFIX="${2:?file prefix, e.g. t4-awq}"
RESULT_DIR="${3:-$HOME/results}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-256}"
CONCURRENCY_LEVELS="${CONCURRENCY_LEVELS:-1 4 8 16 32}"
BENCH_EXTRA_ARGS="${BENCH_EXTRA_ARGS:-}"

mkdir -p "$RESULT_DIR"
# Record the exact vLLM version next to the results.
vllm --version > "$RESULT_DIR/${PREFIX}-vllm-version.txt" 2>&1 || true

for C in $CONCURRENCY_LEVELS; do
  # One request at a time is slow, so concurrency 1 uses fewer prompts.
  if [ "$C" -eq 1 ]; then N=10; else N=100; fi
  echo "=== concurrency $C, $N prompts ==="
  vllm bench serve \
    --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
    --model "$MODEL" \
    --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --ignore-eos \
    --num-prompts "$N" --max-concurrency "$C" \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$RESULT_DIR" --result-filename "${PREFIX}-c${C}.json" \
    $BENCH_EXTRA_ARGS \
    2>&1 | tee "$RESULT_DIR/${PREFIX}-c${C}.log"
done
