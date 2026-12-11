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
# Every round uses its own random seed (SEED_BASE + concurrency). With one
# fixed seed, later rounds resend prompts from earlier rounds, and vLLM's
# prefix cache serves them from memory, which flatters the results. Seeds
# only differ between rounds of one sweep: before running a second sweep
# against the same server, restart it or change SEED_BASE.
#
# Optional environment variables:
#   BASE_URL            server address (default http://127.0.0.1:8000)
#   INPUT_LEN           random input tokens per request (default 512)
#   OUTPUT_LEN          output tokens per request (default 256)
#   CONCURRENCY_LEVELS  space-separated list (default "1 4 8 16 32")
#   NUM_PROMPTS         prompts per round (default 100; concurrency 1 uses 10)
#   SEED_BASE           added to the concurrency to make each round's seed (default 0)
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
NUM_PROMPTS="${NUM_PROMPTS:-100}"
SEED_BASE="${SEED_BASE:-0}"
BENCH_EXTRA_ARGS="${BENCH_EXTRA_ARGS:-}"

mkdir -p "$RESULT_DIR"
# Record the exact vLLM version next to the results.
vllm --version > "$RESULT_DIR/${PREFIX}-vllm-version.txt" 2>&1 || true

for C in $CONCURRENCY_LEVELS; do
  # One request at a time is slow, so concurrency 1 uses fewer prompts.
  if [ "$C" -eq 1 ]; then N=10; else N="$NUM_PROMPTS"; fi
  SEED=$((SEED_BASE + C))
  echo "=== concurrency $C, $N prompts, seed $SEED ==="
  vllm bench serve \
    --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
    --model "$MODEL" \
    --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN" --ignore-eos \
    --num-prompts "$N" --max-concurrency "$C" --seed "$SEED" \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99 \
    --save-result --result-dir "$RESULT_DIR" --result-filename "${PREFIX}-c${C}.json" \
    $BENCH_EXTRA_ARGS \
    2>&1 | tee "$RESULT_DIR/${PREFIX}-c${C}.log"
done
