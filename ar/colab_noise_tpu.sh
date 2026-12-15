#!/usr/bin/env bash
# Measure the run-to-run noise floor of val_bpb on a Colab TPU (v5e-1, v6e-1) with train_tpu_jax.py.
# 5 seeds + 2 repeats of seed 42, same protocol as ar/colab_noise.sh.
#
#   bash ar/colab_noise_tpu.sh            # run from the repository root
#
# Uses the system python of the Colab TPU image (preinstalled jax/flax): a fresh uv
# environment would not have them. Refuses to run without a TPU.
# Prints a heartbeat every 60 s, so tools that kill silent jobs keep it alive.
set -euo pipefail

KIND=$(python3 -c "import jax; d=jax.devices()[0]; print(d.platform, d.device_kind)")
echo "Device: $KIND"
case "$KIND" in
  tpu*) ;;
  *) echo "AR: no TPU found ($KIND): stop this runtime" >&2; exit 3 ;;
esac
# platform name, e.g. "tpu TPU v5 lite" -> tpu-v5-lite
export AR_PLATFORM="${AR_PLATFORM:-$(echo "$KIND" | sed 's/^tpu //' | tr '[:upper:] ' '[:lower:]-')}"
export AR_AGENT="${AR_AGENT:-none}"
export AR_TRAIN_FILE=train_tpu_jax.py
export AR_RUN_CMD=python3

( while true; do sleep 60; echo "heartbeat $(date +%H:%M:%S)"; done ) &
HEARTBEAT=$!
trap 'kill $HEARTBEAT 2>/dev/null || true' EXIT

# The Colab TPU image of 2026-12-15 ships flax 0.11.2 with jax 0.11.2, which fails at
# model.init (flax calls jax.core.get_opaque_trace_state, removed in jax 0.11.0).
# flax 0.12.12 works with that jax.
python3 -m pip install -q rustbpe tiktoken pyarrow requests "flax>=0.12"
python3 -c "import torch, flax; print('torch', torch.__version__, 'flax', flax.__version__)"
python3 prepare.py --num-shards 10

# JAX compiles before the 5-minute budget starts: allow 25 min per run.
python3 ar/run.py --seeds 42,43,44,45,46,42,42 --desc "baseline noise floor" --timeout 1500 || true
echo "=== results.tsv"
cat results.tsv
python3 ar/decide.py --noise
