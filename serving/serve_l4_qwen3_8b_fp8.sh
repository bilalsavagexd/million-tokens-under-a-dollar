#!/usr/bin/env bash
# Start the L4 baseline vLLM server: Qwen3-8B-FP8 on an NVIDIA L4 (g6.xlarge).
#
# Usage:
#   serving/serve_l4_qwen3_8b_fp8.sh RESULT_DIR [extra vllm serve flags...]
#   serving/serve_l4_qwen3_8b_fp8.sh ~/results/l4-baseline
#   serving/serve_l4_qwen3_8b_fp8.sh ~/results/mnbt-512 --max-num-batched-tokens 512
#
# The full server log goes to RESULT_DIR/server.log, next to the benchmark
# results, so every run keeps its startup lines (KV cache size, sampler,
# memory breakdown) and the prefix cache hit rate during the run.
# Run it inside tmux so it survives a dropped SSH session.
set -euo pipefail

RESULT_DIR="${1:?result directory, e.g. ~/results/l4-baseline}"
shift
mkdir -p "$RESULT_DIR"

# shellcheck disable=SC1091
source "$HOME/vllm-env/bin/activate"

# No --dtype: the L4 supports BF16, vLLM's default.
# --max-model-len 16384: same as the T4 runs, so results compare directly.
vllm serve Qwen/Qwen3-8B-FP8 \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  "$@" \
  2>&1 | tee "$RESULT_DIR/server.log"
