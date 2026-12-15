#!/usr/bin/env bash
# Measure the run-to-run noise floor of val_bpb on a Colab GPU (or any fresh Linux GPU box).
# 5 seeds + 2 repeats of seed 42 (same code, same seed: isolates the wall-clock noise).
#
#   bash ar/colab_noise.sh [branch]      # default branch: noise-aware
#
# Refuses GPUs older than Ampere (compute capability < 8.0, e.g. T4): train.py needs
# bf16 and FlashAttention 3, and Colab may silently substitute a T4 for an A100.
# Prints a heartbeat every 60 s, so tools that kill silent jobs keep it alive.
set -euo pipefail

BRANCH="${1:-noise-aware}"
REPO="${AR_REPO:-https://github.com/TheCause/autoresearch.git}"
WORK="${AR_WORK:-/content/autoresearch}"

CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "GPU: $NAME, compute capability $CAP, ${MEM} MiB"
if [ "${CAP%%.*}" -lt 8 ]; then
  echo "AR: refusing $NAME (compute capability $CAP < 8.0): stop this runtime to save compute units" >&2
  exit 3
fi
# platform name, e.g. "NVIDIA A100-SXM4-40GB" -> a100-sxm4-40gb
export AR_PLATFORM="${AR_PLATFORM:-$(echo "$NAME" | sed 's/^NVIDIA //' | tr '[:upper:] ' '[:lower:]-')}"
export AR_AGENT="${AR_AGENT:-none}"

( while true; do sleep 60; echo "heartbeat $(date +%H:%M:%S)"; done ) &
HEARTBEAT=$!
trap 'kill $HEARTBEAT 2>/dev/null || true' EXIT

command -v uv >/dev/null || pip install -q uv
[ -d "$WORK" ] || git clone -q -b "$BRANCH" "$REPO" "$WORK"
cd "$WORK"
git config user.email "ar@localhost"; git config user.name "ar"
uv sync -q
uv run prepare.py --num-shards 10

# Fit the default model in the card: 128 sequences per device needs ~45 GB;
# an RTX 3090 (24 GB) ran 32 sequences and 2**17 tokens per step in March; L4 untested.
if [ "$MEM" -lt 30000 ]; then
  sed -i 's/^DEVICE_BATCH_SIZE = 128 .*/DEVICE_BATCH_SIZE = 32  # fits a 24 GB card/' train.py
  sed -i 's/^TOTAL_BATCH_SIZE = 2\*\*19 .*/TOTAL_BATCH_SIZE = 2**17 # fits a 24 GB card/' train.py
  git commit -q -am "24 GB settings for $AR_PLATFORM"
elif [ "$MEM" -lt 70000 ]; then
  sed -i 's/^DEVICE_BATCH_SIZE = 128 .*/DEVICE_BATCH_SIZE = 64  # fits a 40 GB card/' train.py
  git commit -q -am "DEVICE_BATCH_SIZE 64 for $AR_PLATFORM"
fi

python ar/run.py --seeds 42,43,44,45,46,42,42 --desc "baseline noise floor" || true
echo "=== results.tsv"
cat results.tsv
python ar/decide.py --noise
