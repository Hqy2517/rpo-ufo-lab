"""Measure the archived stance experiment in the moving pelvis frame."""

import json
from pathlib import Path
import sys

import numpy as np

box = np.load(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("stance.npz"), allow_pickle=False)
frames = box["frames"]
assert frames.shape == (1100, 86, 24, 7) and np.isfinite(frames).all()
x, y, z, w = frames[:, :, 0, 3:].transpose(2, 0, 1)
yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
shoulder = (frames[:, :, 14, 2] - frames[:, :, 19, 2]) * 1000
dx, dy = (frames[:, :, 0, :2] - (frames[:, :, 6, :2] + frames[:, :, 12, :2]) / 2).transpose(2, 0, 1)
offset = (dy * np.cos(yaw) - dx * np.sin(yaw)) * 1000
h, u, v = box["metrics"].transpose(2, 0, 1)
stable = ((h >= 0.55) & (u >= 0.8) & (v <= 0.30))[-25:].all(axis=0) & ~box["failed"]
rows = []
for i, key in enumerate(["ground", "standing_push", "walking_push", "stop_before", "stop_after", "rest_before", "rest_after"]):
    cases = slice(i * 12, i * 12 + 12)
    row = {"group": key, "trials": 12, "stable_final_half_second": int(stable[cases].sum())}
    if i >= 3:
        start = 475 if i < 5 else 100
        row["start_s"] = start * float(box["dt"])
        for name, arr in [("abs_roll_deg", roll), ("abs_shoulder_mm", shoulder), ("abs_pelvis_mm", offset)]:
            row[name] = round(float(np.abs(arr[start:, cases]).mean()), 4)
    rows.append(row)
print(json.dumps(rows, indent=2))
