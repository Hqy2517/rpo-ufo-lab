"""Export a training run's CPU actor and the first standing target."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch
import onnxruntime as ort

from ufo.agents.common.checkpoint import load_model_from_checkpoint_dir
from ufo.tools.export_onnx import export_meta_policy_as_onnx

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
p.add_argument("out", type=Path)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
m = load_model_from_checkpoint_dir(args.run / "checkpoint", device="cpu").eval()
meta = export_meta_policy_as_onnx(m, args.out, "walk128.onnx")
session = ort.InferenceSession(str(args.out / "walk128.onnx"), providers=["CPUExecutionProvider"])
rewards = joblib.load(args.run / "reward_inference/reward_locomotion.pkl")
torch.manual_seed(52)
with torch.no_grad():
    for name, values in rewards.items():
        z = torch.as_tensor(values[0], dtype=torch.float32).reshape(1, 256)
        obs = {k: torch.randn(1, meta["actor_input_dims"][k]) for k in meta["actor_input_keys"]}
        expected = m.act(obs, z, mean=True).numpy()
        x = torch.cat([*obs.values(), z], 1).numpy()
        y = session.run(None, {"actor_obs": x})[0]
        np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-5)
        print(name, "max absolute error", float(abs(y - expected).max()))
np.savez(args.out / "stand.npz", z=np.asarray(rewards["move-ego-0-0"][0], dtype=np.float32).reshape(1, 256))
