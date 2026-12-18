"""Recompute recovery windows from the 50 Hz trace with NumPy only."""

import json
from pathlib import Path
from statistics import median

import numpy as np

folder = Path(__file__).resolve().parents[1] / "results"
report = json.loads((folder / "getup_128683264_results.json").read_text())
trace = np.load(folder / "getup_128683264_trace.npz", allow_pickle=False)
states, done = trace["states"], trace["done"]
dt = float(trace["dt"])
assert states.shape == (1101, 48, 3) and done.shape == (1100, 48)
assert len(report["trials"]) == 48 and dt == report["dt"] == 0.02
assert np.isfinite(states).all()
window = round(0.5 / dt)
for group in range(4):
    fixed = group < 2
    limit = bool(group % 2)
    start = 0 if fixed else round(2 / dt)
    end = start + round(20 / dt)
    hits = []
    count_ground = count_end = count_stable = 0
    for i in range(12 * group, 12 * (group + 1)):
        trial = report["trials"][i]
        assert (trial["test"], trial["limits"]) == ("fixed" if fixed else "push", limit)
        h, u, v = states[start : end + 1, i].T
        alive = np.r_[True, ~np.logical_or.accumulate(done[:end, i])][start:]
        ok = (h >= 0.55) & (u >= 0.80) & (v <= 0.30) & alive
        assert trial["start_valid"] and (fixed or (ok[0] and (states[start - window + 1 : start + 1, i, 0] >= 0.55).all()))
        count_stable += int(ok[-window:].all())
        floor = np.flatnonzero((h < 0.25) & alive)
        first = None
        ground = None
        if floor.size:
            count_ground += 1
            k = int(floor[0])
            ground = round(k * dt, 2)
            valid = np.lib.stride_tricks.sliding_window_view(ok[k + 1 :], window).all(axis=1)
            starts = np.flatnonzero(valid)
            if starts.size:
                first = round((int(starts[0]) + window) * dt, 2)
                hits.append(first)
        recovered = bool(floor.size and first is not None and ok[-window:].all())
        count_end += int(recovered)
        assert (ground, first, recovered) == (trial["ground_s"], trial["first_stable_after_ground_s"], trial["stable_at_20s"]), i
    print(
        "fixed" if fixed else "push",
        "limited",
        limit,
        "ground",
        count_ground,
        "ever recovered",
        len(hits),
        "median seconds",
        median(hits) if hits else None,
        "recovered at end",
        count_end,
        "all stable at end",
        count_stable,
    )

for file in sorted(folder.glob("push*100m.json")):
    d = json.loads(file.read_text())
    for block in d["summary"]:
        trials = [
            t
            for t in d["trials"]
            if t["direction"] == block["direction"] and t["delta_v_m_s"] == block["delta_v_m_s"] and t["baseline_stable"]
        ]
        assert len(trials) == block["valid_baseline"]
        assert sum(not t["fell"] for t in trials) == block["no_fall"]
        assert sum(t["recovered"] for t in trials) == block.get("recovered_at_end", block.get("recovered_at_4s"))
    print(file.name, len(d["trials"]), "cases checked")
