"""Copy an agent into a new run. Keep a replay only when the environment layout matches."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import yaml

p = ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("destination", type=Path)
p.add_argument("--recovery", action="store_true", help="Adopt the two additional recovery rewards.")
p.add_argument("--keep-replay", action="store_true", help="For the last 512 to 512 stage only.")
args = p.parse_args()
src = args.source / "checkpoint"
dest = args.destination
if dest.exists() or (src / ".saving").exists():
    p.error("Use a complete source checkpoint and a fresh destination.")
cfg = json.loads((src / "config.json").read_text())
status = json.loads((src / "train_status.json").read_text())
if args.recovery:
    if args.keep_replay:
        p.error("Recovery changes the auxiliary rewards. Refill the replay.")
    aux = yaml.safe_load(Path("configs/robots/rpo_recovery.yaml").read_text())["training"]["fb_agent_overrides"]
    if set(aux["aux_rewards"]) - set(cfg["aux_rewards"]) != {"balance_stability", "recovery_progress"}:
        p.error("Expected the 13-term balance checkpoint.")
    for name in ["aux_rewards", "aux_rewards_scaling"]:
        cfg[name] = aux[name]
if args.keep_replay:
    snapshot = json.loads((src / "buffers/train_rank_0/snapshot.json").read_text())
    if not status.get("replay_id") or snapshot["id"] != status["replay_id"] or snapshot["global_time"] != status["global_time"]:
        p.error("Use a checkpoint with a matching replay snapshot.")
else:
    for name in ("replay_id", "buffer_global_time", "replay_update_after"):
        status.pop(name, None)
dest.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=dest.parent) as tmp:
    stage = Path(tmp) / "stage"
    d = stage / "checkpoint"
    d.mkdir(parents=True)
    shutil.copytree(src / "model", d / "model")
    for name in ("init_kwargs.json", "optimizers.pth"):
        shutil.copy2(src / name, d / name)
    if args.keep_replay:
        shutil.copytree(src / "buffers", d / "buffers")
    for name, data in [("config.json", cfg), ("train_status.json", status)]:
        (d / name).write_text(json.dumps(data, indent=2) + "\n")
    stage.rename(dest)
print("Next run", dest, "at", status["global_time"])
