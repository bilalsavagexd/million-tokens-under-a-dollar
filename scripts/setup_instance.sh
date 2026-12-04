#!/usr/bin/env bash
# Prepare a fresh GPU instance (Deep Learning Base AMI, Ubuntu 24.04) for this project.
#
# Usage, on the instance:
#   curl -fsSL https://raw.githubusercontent.com/bilalsavagexd/million-tokens-under-a-dollar/main/scripts/setup_instance.sh | bash
#
# Optional: pin a vLLM version for comparable results
#   curl -fsSL .../setup_instance.sh | VLLM_VERSION=0.28.0 bash
set -euo pipefail

REPO_URL="https://github.com/bilalsavagexd/million-tokens-under-a-dollar.git"
REPO_DIR="$HOME/million-tokens-under-a-dollar"
VENV="$HOME/vllm-env"

echo "== System packages =="
sudo apt-get update -y
sudo apt-get install -y python3-venv tmux git

echo "== Python environment and vLLM =="
[ -d "$VENV" ] || python3 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip
pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}"

echo "== Project repository =="
if [ -d "$REPO_DIR/.git" ]; then
  git -C "$REPO_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$REPO_DIR"
fi
mkdir -p "$HOME/results"

echo "== Checks =="
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
echo "Instance type: $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
df -h /
echo "vLLM: $(vllm --version 2>/dev/null | tail -1)"
echo
echo "Done. Activate the environment with: source $VENV/bin/activate"
