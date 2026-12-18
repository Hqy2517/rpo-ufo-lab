"""Recreate the walking source with disjoint names for per-clip metrics."""

from pathlib import Path
import hashlib
import joblib

base = Path("ufo/data")
source = base / "rpo_23dof_lafan_grounded_10s-clipped.pkl"
expected = "a3e4c3a0a80c4079c6aa4929eb95de6440ebdbd9f065ae7bdf68abfff5ce87e7"
sha = hashlib.sha256()
with source.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        sha.update(chunk)
if sha.hexdigest() != expected:
    raise SystemExit("Unexpected dataset hash. Check scripts/download_data.sh and dataset version.")
motions = joblib.load(source)
subset = {"walk_" + str(k): v for k, v in motions.items() if str(k).lower().startswith("walk")}
if len(motions) != 1168 or len(subset) != 295:
    raise ValueError((len(motions), len(subset)))
with (base / "rpo_walk_subset_unique.pkl").open("xb") as handle:
    joblib.dump(subset, handle)
print("Selected", len(subset), "of", len(motions))
