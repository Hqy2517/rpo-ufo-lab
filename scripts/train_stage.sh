#!/usr/bin/env bash
# Run from the repository root. A single stage never changes the preceding run.
set -euo pipefail
export WANDB_MODE=disabled
export UFO_KEEP_PREVIOUS_CHECKPOINT=0
py="${UFO_PYTHON:-.venv/bin/python}"
all=ufo/data/rpo_23dof_lafan_grounded_10s-clipped.pkl
balance=ufo/data/rpo_balance_subset_unique.pkl
walk=ufo/data/rpo_walk_subset_unique.pkl
common=(--agent fb --gpu-ids single)
case "${1:-}" in
  pilot|recovery)
    src=runs/rpo_fb_balance_16m_v2
    dst=runs/rpo_recovery_120m
    steps=102048000
    envs=256
    fork=(--recovery)
    if [[ "$1" == recovery ]]; then
      src="$dst"
      dst=runs/rpo_recovery_512
      steps=120000000
      envs=512
      fork=()
    fi
    train=(--robot-config configs/robots/rpo_recovery.yaml --num-envs "$envs"
      --data-path "$all" "$balance" --data-mix-weights .5 .5
      --buffer-size 500000 --num-agent-updates 16 --seed 52
      --checkpoint-every-steps 2048000 --buffer-every-steps 2048000)
    ;;
  walk|direction)
    src=runs/rpo_recovery_512
    dst=runs/rpo_walk_finetune_124m
    steps=124095744
    weights=(.50 .35 .15)
    ck=2048000
    buf=2048000
    fork=()
    if [[ "$1" == direction ]]; then
      src="$dst"
      dst=runs/rpo_walk_direction_1h_20261211
      steps=128683264
      weights=(.25 .60 .15)
      ck=131072
      buf=524288
      fork=(--keep-replay)
    fi
    train=(--robot-config configs/robots/rpo_walk_finetune.yaml --num-envs 512
      --data-path "$all" "$walk" "$balance" --data-mix-weights "${weights[@]}"
      --buffer-size 250000 --checkpoint-every-steps "$ck" --buffer-every-steps "$buf")
    ;;
  *) echo "Usage: bash scripts/train_stage.sh pilot|recovery|walk|direction" >&2; exit 2 ;;
esac
test -f ufo/data/rpo_recovery_ground_poses.npz || { echo 'Generate reset poses first' >&2; exit 1; }
if [[ -e "$dst" ]]; then
  [[ "${UFO_RESUME:-0}" == 1 && -f "$dst/checkpoint/train_status.json" ]] || {
    echo "Existing run. Check the path before setting UFO_RESUME=1." >&2
    exit 1
  }
else
  "$py" scripts/fork_stage.py "$src" "$dst" "${fork[@]}"
fi
exec "$py" -m ufo.train "${common[@]}" "${train[@]}" --num-env-steps "$steps" --work-dir "$dst"
