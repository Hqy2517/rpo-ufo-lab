"""Extract RPO balance/recovery clips for a weighted UFO motion mixture."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

BALANCE_PREFIXES = ("fallandgetup", "pushandfall", "pushandstumble", "push1_", "stand")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output must be different files")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    motions = joblib.load(args.source)
    if not isinstance(motions, dict):
        raise TypeError("source must contain a dictionary of motions")
    subset = {
        f"balance_{name}": motion
        for name, motion in motions.items()
        if str(name).split("__", 1)[0].lower().startswith(BALANCE_PREFIXES)
    }
    if not subset:
        raise ValueError("no balance or recovery motions found")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(subset, args.output)
    print(f"Selected {len(subset)} of {len(motions)} RPO clips into {args.output}")


if __name__ == "__main__":
    main()
