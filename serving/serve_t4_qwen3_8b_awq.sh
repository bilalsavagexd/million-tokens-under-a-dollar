#!/usr/bin/env bash
# Start the baseline vLLM server: Qwen3-8B-AWQ on a Tesla T4.
#
# Usage:
#   serving/serve_t4_qwen3_8b_awq.sh LOG_NAME [extra vllm serve flags...]
#   serving/serve_t4_qwen3_8b_awq.sh baseline
#   serving/serve_t4_qwen3_8b_awq.sh prefix-off --no-enable-prefix-caching
#
# The full server log is written to ~/server-LOG_NAME.log, so the startup
# lines (KV cache size, max concurrency, effective config) are kept.
set -euo pipefail

LOG_NAME="${1:?log name, e.g. baseline}"
shift

# shellcheck disable=SC1091
source "$HOME/vllm-env/bin/activate"

# --dtype half: the T4 has no BF16.
# --max-model-len 16384: the KV cache holds ~39,000 tokens, so a 32k limit
#   would let two long requests take almost all of it.
vllm serve Qwen/Qwen3-8B-AWQ \
  --host 127.0.0.1 --port 8000 \
  --dtype half \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 \
  "$@" \
  2>&1 | tee "$HOME/server-${LOG_NAME}.log"
