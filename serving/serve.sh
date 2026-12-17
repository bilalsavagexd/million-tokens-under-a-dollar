#!/usr/bin/env bash
# Start vLLM with a model that fits whatever NVIDIA GPU this machine has.
#
# Usage:
#   serving/serve.sh RESULT_DIR [extra vllm serve flags...]
#   serving/serve.sh ~/results/session-1
#   MODEL=Qwen/Qwen3-8B-AWQ serving/serve.sh ~/results/session-1   # skip the choice
#   DRY_RUN=1 serving/serve.sh /tmp/x                               # print, don't start
#
# The choice follows the sizing rules from Phase 1:
#   - Only GPUs with compute capability 8.0 or newer (Ampere: A10G, A100;
#     Ada: L4, L40S; Hopper...). They run FP8 weights and BF16. Older GPUs,
#     such as the T4 (7.5), are deliberately not supported.
#   - Qwen3-8B in FP8 is about 9 GiB of weights; with KV cache and overhead it
#     wants a GPU of about 22 GiB or more. The 4-bit AWQ build is about 6 GiB
#     and fits a 16 GB card.
#
# Writes RESULT_DIR/gpu.txt (what was detected and chosen) and
# RESULT_DIR/server.log (the full vLLM log). Run it inside tmux.
set -euo pipefail

RESULT_DIR="${1:?result directory, e.g. ~/results/session-1}"
shift
NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

# ---------------------------------------------------------------- what GPU is this?
IFS=',' read -r GPU_NAME GPU_MIB GPU_CC < <(
  "$NVIDIA_SMI" --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits | head -1
)
GPU_NAME="$(echo "$GPU_NAME" | xargs)"
GPU_MIB="$(echo "$GPU_MIB" | xargs)"
GPU_CC="$(echo "$GPU_CC" | xargs)"
GPU_GIB=$(awk -v m="$GPU_MIB" 'BEGIN { printf "%.1f", m / 1024 }')
cc_at_least() { awk -v a="$GPU_CC" -v b="$1" 'BEGIN { exit !(a + 0 >= b + 0) }'; }

# ---------------------------------------------------------------- pick a model
EXTRA=()
if [ -n "${MODEL:-}" ]; then
  REASON="MODEL was set by hand"
elif ! cc_at_least 8.0; then
  echo "Not supported: $GPU_NAME (compute capability $GPU_CC). This project needs 8.0 or newer" >&2
  echo "(A10G, L4, L40S, A100...). Set MODEL=... to override at your own risk." >&2
  exit 1
elif [ "$GPU_MIB" -ge 22000 ]; then
  MODEL="Qwen/Qwen3-8B-FP8"
  REASON="compute capability $GPU_CC (8.0+ runs FP8 weights) and $GPU_GIB GiB (22+ fits FP8 with room for KV cache)"
elif [ "$GPU_MIB" -ge 15000 ]; then
  MODEL="Qwen/Qwen3-8B-AWQ"
  REASON="$GPU_GIB GiB is too small for FP8 with a useful KV cache, so 4-bit AWQ"
else
  echo "No rule for this GPU: $GPU_NAME, $GPU_GIB GiB, compute capability $GPU_CC." >&2
  echo "Qwen3-8B needs at least ~15 GiB even at 4 bits. Set MODEL=... to override." >&2
  exit 1
fi

mkdir -p "$RESULT_DIR"
{
  echo "gpu: $GPU_NAME"
  echo "memory: $GPU_MIB MiB ($GPU_GIB GiB)"
  echo "compute capability: $GPU_CC"
  echo "model: $MODEL"
  echo "why: $REASON"
  echo "extra flags: ${EXTRA[*]:-none} $*"
} | tee "$RESULT_DIR/gpu.txt"

CMD=(vllm serve "$MODEL" --host 127.0.0.1 --port 8000
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  "${EXTRA[@]}" "$@")

if [ -n "${DRY_RUN:-}" ]; then
  echo "would run: ${CMD[*]}"
  exit 0
fi

# shellcheck disable=SC1091
source "$HOME/vllm-env/bin/activate"
"${CMD[@]}" 2>&1 | tee "$RESULT_DIR/server.log"
