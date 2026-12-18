#!/usr/bin/env bash
set -euo pipefail

# Run from the UFO-RP0 repository root on the tested L40 cloud image.
if [[ $# -ne 2 ]]; then
  echo "Usage: bash scripts/train_rpo_balance_cloud.sh STEPS RUN_NAME" >&2
  exit 2
fi

steps="$1"
run_name="$2"
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || ! "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "STEPS must be positive and RUN_NAME may contain only letters, digits, _ and -." >&2
  exit 2
fi

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
python_bin="${UFO_PYTHON:-$repo_dir/.venv/bin/python}"
full_data="$repo_dir/ufo/data/rpo_23dof_lafan_grounded_10s-clipped.pkl"
balance_data="$repo_dir/ufo/data/rpo_balance_subset_unique.pkl"
work_dir="$repo_dir/runs/$run_name"
for required in "$python_bin" "$full_data" "$balance_data"; do
  [[ -e "$required" ]] || { echo "Missing $required" >&2; exit 1; }
done
if [[ -e "$work_dir" ]]; then
  [[ "${UFO_RESUME:-0}" == 1 && -f "$work_dir/checkpoint/train_status.json" ]] || {
    echo "Run directory already exists without a resumable checkpoint: $work_dir" >&2
    exit 1
  }
fi

# This image puts a CUDA stub library ahead of the real driver for Warp.
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export UFO_CACHE_DIR="$repo_dir/cache"
export WARP_CACHE_PATH="$UFO_CACHE_DIR/warp"
export WANDB_MODE=disabled
export UFO_KEEP_PREVIOUS_CHECKPOINT=0
mkdir -p "$UFO_CACHE_DIR" "$repo_dir/runs"

exec "$python_bin" -m ufo.train \
  --robot rpo --agent fb --gpu-ids single \
  --data-path "$full_data" "$balance_data" \
  --data-mix-weights 0.7 0.3 \
  --num-envs 256 --buffer-size 1000000 \
  --checkpoint-every-steps 2000000 --buffer-every-steps 2000000 \
  --num-env-steps "$steps" \
  --work-dir "$work_dir"
