#!/usr/bin/env bash
# Open-loop benchmark: requests arrive at random times at a fixed average rate.
#
# Usage:
#   scripts/bench_rate.sh MODEL PREFIX [RESULT_DIR]
#   REQUEST_RATES="1.0 1.4 1.8" scripts/bench_rate.sh Qwen/Qwen3-8B-FP8 l4-mnbt512 ~/results/rate-512
#
# Why a second script: bench_sweep.sh keeps a fixed number of users busy, and
# each user sends a new request the moment the last one ends. With identical
# request lengths, everyone finishes together and the next batch arrives
# together, so requests move in waves. That hides or exaggerates effects that
# depend on when requests arrive. Here arrivals follow a Poisson process (like
# independent users) and lengths vary, so requests overlap the way real
# traffic does.
#
# Optional environment variables:
#   BASE_URL         server address (default http://127.0.0.1:8000)
#   REQUEST_RATES    space-separated average requests per second (default "1.0 1.4 1.8")
#   INPUT_LEN        average input tokens (default 512)
#   OUTPUT_LEN       average output tokens (default 256)
#   RANGE_RATIO      lengths vary by +/- this fraction (default 0.5: 256-768 in, 128-384 out)
#   NUM_PROMPTS      requests per rate (default 300)
#   MAX_CONCURRENCY  safety cap on requests in flight (default 96)
#   SEED_BASE        each rate uses SEED_BASE + 1000 + its position (default 0)
#   BENCH_EXTRA_ARGS extra flags for vllm bench serve
set -euo pipefail

MODEL="${1:?model name, e.g. Qwen/Qwen3-8B-FP8}"
PREFIX="${2:?file prefix, e.g. l4-mnbt512}"
RESULT_DIR="${3:-$HOME/results}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
REQUEST_RATES="${REQUEST_RATES:-1.0 1.4 1.8}"
INPUT_LEN="${INPUT_LEN:-512}"
OUTPUT_LEN="${OUTPUT_LEN:-256}"
RANGE_RATIO="${RANGE_RATIO:-0.5}"
NUM_PROMPTS="${NUM_PROMPTS:-300}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-96}"
SEED_BASE="${SEED_BASE:-0}"
BENCH_EXTRA_ARGS="${BENCH_EXTRA_ARGS:-}"

mkdir -p "$RESULT_DIR"
vllm --version > "$RESULT_DIR/${PREFIX}-vllm-version.txt" 2>&1 || true

i=0
for R in $REQUEST_RATES; do
  SEED=$((SEED_BASE + 1000 + i)); i=$((i + 1))
  echo "=== rate $R req/s, $NUM_PROMPTS prompts, seed $SEED ==="
  vllm bench serve \
    --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
    --model "$MODEL" \
    --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" \
    --random-range-ratio "$RANGE_RATIO" --ignore-eos \
    --num-prompts "$NUM_PROMPTS" --request-rate "$R" --burstiness 1.0 \
    --max-concurrency "$MAX_CONCURRENCY" --seed "$SEED" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$RESULT_DIR" --result-filename "${PREFIX}-r${R}.json" \
    $BENCH_EXTRA_ARGS \
    2>&1 | tee "$RESULT_DIR/${PREFIX}-r${R}.log"
done
