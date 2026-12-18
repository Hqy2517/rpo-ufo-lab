"""Run one no-noise ten-second episode per goal. Net displacement is in world coordinates."""

import argparse
import json
from pathlib import Path

import joblib
import torch

from ufo.agents.common.checkpoint import checkpoint_load_device, load_model_from_checkpoint_dir
from ufo.inference.reward_inference import _default_standing_target_states
from ufo.inference.runtime import load_mjlab_env_cfg

p = argparse.ArgumentParser()
p.add_argument("run", type=Path)
run = p.parse_args().run.resolve()
tasks = [
    "move-ego-0-0",
    "move-ego-0-0.3",
    "move-ego-0-0.7",
    "move-ego-90-0.3",
    "move-ego-180-0.3",
    "move-ego--90-0.3",
    "rotate-z-5-0.5",
    "rotate-z--5-0.5",
]
device = "cuda:0"
cfg, _ = load_mjlab_env_cfg(
    run, data_path=None, robot_config=None, device=device, disable_dr=True, disable_obs_noise=True, max_episode_length_s=20.0
)
model = load_model_from_checkpoint_dir(run / "checkpoint", device=checkpoint_load_device(device)).to(device).eval()
d = joblib.load(run / "reward_inference/reward_locomotion.pkl")
z = torch.cat([torch.as_tensor(d[t][0], device=device, dtype=torch.float32).reshape(1, -1) for t in tasks])
env, _ = cfg.build(num_envs=len(tasks))
core = env._env
try:
    with torch.no_grad():
        obs, _ = env.reset(to_numpy=False, target_states=_default_standing_target_states(env, device))
        start = core.robot_root_states[:, :3].clone()
        min_h = start[:, 2].clone()
        min_u = -core.projected_gravity[:, 2].clone()
        ended = torch.zeros(len(tasks), device=device, dtype=torch.bool)
        for _ in range(round(10 / float(core.dt))):
            obs, _, term, trunc, _ = env.step(model.act(obs, z, mean=True), to_numpy=False)
            ended |= (term | trunc).flatten()
            min_h = torch.minimum(min_h, core.robot_root_states[:, 2])
            min_u = torch.minimum(min_u, -core.projected_gravity[:, 2])
        delta = (core.robot_root_states[:, :3] - start).cpu().tolist()
        rows = [
            dict(
                task=t,
                delta_xyz_m=[round(v, 3) for v in delta[j]],
                min_height_m=round(float(min_h[j]), 3),
                min_upright=round(float(min_u[j]), 3),
                ended=bool(ended[j]),
            )
            for j, t in enumerate(tasks)
        ]
    with (run / "directions.json").open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    print(json.dumps(rows, indent=2))
finally:
    env.close()
