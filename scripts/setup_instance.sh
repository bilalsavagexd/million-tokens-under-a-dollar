#!/usr/bin/env bash
# Prepare a fresh GPU instance (Deep Learning Base AMI, Ubuntu 24.04) for this project.
#
# Usage, on the instance:
#   curl -fsSL https://raw.githubusercontent.com/bilalsavagexd/million-tokens-under-a-dollar/main/scripts/setup_instance.sh | bash
#
# By default it installs the exact package versions that worked on the L4
# (serving/l4-pip-versions.txt): vLLM 0.34.0, PyTorch 2.14.0 for CUDA 13.0,
# and CUDA compiler packages that match PyTorch's CUDA. Letting pip pick the
# newest compiler broke FlashInfer once (13.5 compiler, 13.0 headers).
#
# Optional:
#   PIN_FILE=none      install the latest vLLM instead of the pinned set
#   VLLM_VERSION=x.y.z with PIN_FILE=none, install that vLLM version
set -euo pipefail

REPO_URL="https://github.com/bilalsavagexd/million-tokens-under-a-dollar.git"
REPO_DIR="$HOME/million-tokens-under-a-dollar"
VENV="$HOME/vllm-env"
PIN_FILE="${PIN_FILE:-$REPO_DIR/serving/l4-pip-versions.txt}"

echo "== System packages =="
sudo apt-get update -y
sudo apt-get install -y python3-venv tmux git zip

echo "== Project repository =="
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$REPO_DIR"
fi
mkdir -p "$HOME/results"

echo "== Python environment and vLLM =="
[ -d "$VENV" ] || python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip
if [ "$PIN_FILE" != "none" ] && [ -f "$PIN_FILE" ]; then
  echo "Installing pinned versions from $PIN_FILE"
  pip install -r "$PIN_FILE"
else
  pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}"
fi

# FlashInfer compiles some kernels on first use, with the CUDA compiler from
# the pip packages. Point CUDA_HOME at them every time the environment is
# activated (added once).
CU13="$VENV/lib/python3.12/site-packages/nvidia/cu13"
if [ -d "$CU13" ] && ! grep -q "nvidia/cu13" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<ACT
export CUDA_HOME=$CU13
export PATH="\$CUDA_HOME/bin:\$PATH"
ACT
fi

echo "== Checks =="
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
echo "Instance type: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
df -h /
echo "vLLM: $(vllm --version 2>/dev/null | tail -1)"
command -v nvcc >/dev/null 2>&1 || source "$VENV/bin/activate"
echo "nvcc: $(nvcc --version 2>/dev/null | tail -1 || echo 'not found')"
pip check || echo "pip check reported conflicts, see above"
echo
echo "Done. Activate the environment with: source $VENV/bin/activate"
