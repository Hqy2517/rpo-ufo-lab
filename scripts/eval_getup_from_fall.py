"""Restart RPO from physically generated ground poses and test standing recovery."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import torch

from ufo.agents.common.checkpoint import checkpoint_load_device, load_model_from_checkpoint_dir
from ufo.inference.reward_inference import _default_standing_target_states
from ufo.inference.runtime import load_mjlab_env_cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    for flag in ("model-folder", "data-path", "standing-z", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pose-output", type=Path, default=None,
                        help="Save physically fallen reset poses in an NPZ file for recovery training.")
    args = parser.parse_args()
    status = args.model_folder / "checkpoint" / "train_status.json"
    step = json.loads(status.read_text(encoding="utf-8"))["global_time"]

    dirs = (("forward", 1.0, 0.0), ("backward", -1.0, 0.0),
            ("left", 0.0, 1.0), ("right", 0.0, -1.0))
    cases = [(name, x, y, yaw) for name, x, y in dirs for yaw in (-5.0, 0.0, 5.0)]
    cfg, _ = load_mjlab_env_cfg(
        args.model_folder, data_path=args.data_path, robot_config=None, device=args.device,
        disable_dr=True, disable_obs_noise=True, max_episode_length_s=30.0,
    )
    wrapped, _ = cfg.build(num_envs=len(cases))
    core = wrapped._env
    model = load_model_from_checkpoint_dir(
        args.model_folder / "checkpoint", device=checkpoint_load_device(args.device)
    ).to(args.device)
    model.eval()
    z_data = joblib.load(args.standing_z)
    z = torch.as_tensor(z_data["move-ego-0-0"][0], device=args.device, dtype=torch.float32).reshape(1, -1)
    z = z.expand(len(cases), -1).contiguous()
    targets = _default_standing_target_states(wrapped, args.device)
    for i, (_, _, _, yaw) in enumerate(cases):
        rad = math.radians(yaw)
        targets["root_states"][i, 3:7] = torch.tensor(
            [0, 0, math.sin(rad / 2), math.cos(rad / 2)],
            device=args.device, dtype=torch.float32,
        )
    dt = float(core.dt)
    warmup = round(2 / dt)
    fall_search = round(6 / dt)
    getup_steps = round(20 / dt)
    stable_window = round(.5 / dt)

    try:
        with torch.no_grad():
            obs, _ = wrapped.reset(to_numpy=False, target_states=targets)
            for _ in range(warmup):
                obs, _, _, _, _ = wrapped.step(model.act(obs, z, mean=True), to_numpy=False)

            velocity = core.robot.data.root_com_vel_w[:, :6].clone()
            for i, (_, x, y, yaw) in enumerate(cases):
                a = math.radians(yaw)
                velocity[i, 0] += 3.0 * (x * math.cos(a) - y * math.sin(a))
                velocity[i, 1] += 3.0 * (x * math.sin(a) + y * math.cos(a))
            core.robot.write_root_com_velocity_to_sim(velocity)
            core.mjlab_env.scene.write_data_to_sim()
            core.mjlab_env.sim.forward()
            core._refresh_state()

            found = torch.zeros(len(cases), dtype=torch.bool, device=args.device)
            captured_root = targets["root_states"].clone()
            captured_dof = targets["dof_states"].clone()
            capture_step = [None] * len(cases)
            for step in range(fall_search):
                obs, _, _, _, _ = wrapped.step(model.act(obs, z, mean=True), to_numpy=False)
                fresh = (core.robot_root_states[:, 2] < .25) & ~found
                if fresh.any():
                    captured_root[fresh] = core.robot_root_states[fresh]
                    captured_dof[fresh, :, 0] = core.dof_pos[fresh]
                    captured_dof[fresh, :, 1] = core.dof_vel[fresh]
                    for i in torch.where(fresh)[0].tolist():
                        capture_step[i] = step + 1
                    found |= fresh
                if found.all():
                    break
            print(f"[GETUP] physically grounded poses captured {int(found.sum())}/{len(cases)}", flush=True)

            if args.pose_output is not None:
                if not bool(found.all()):
                    raise RuntimeError("All fall poses must be captured before exporting recovery resets")
                pose_root = captured_root.clone()
                pose_root[:, :3] -= core.env_origins
                pose_root[:, 7:13] = 0
                pose_dof = captured_dof.clone()
                pose_dof[:, :, 1] = 0
                args.pose_output.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.pose_output,
                    root_states=pose_root.cpu().numpy(),
                    dof_states=pose_dof.cpu().numpy(),
                    direction=np.asarray([name for name, _, _, _ in cases]),
                    source_yaw_deg=np.asarray([yaw for _, _, _, yaw in cases]),
                )
                print(f"[GETUP] saved recovery poses: {args.pose_output}", flush=True)

            # Start from the fallen geometry at rest, with no impact momentum.
            captured_root[:, 7:13] = 0
            captured_dof[:, :, 1] = 0
            obs, _ = wrapped.reset(to_numpy=False, target_states={
                "root_states": captured_root, "dof_states": captured_dof,
            })
            initial_h = core.robot_root_states[:, 2].detach().cpu()
            initial_up = (-core.projected_gravity[:, 2]).detach().cpu()
            stable_history = torch.zeros((getup_steps, len(cases)), dtype=torch.bool)
            heights = torch.zeros_like(stable_history, dtype=torch.float32)
            uprights = torch.zeros_like(stable_history, dtype=torch.float32)
            episode_end = torch.zeros(len(cases), dtype=torch.bool)
            for step in range(getup_steps):
                obs, _, terminated, truncated, _ = wrapped.step(model.act(obs, z, mean=True), to_numpy=False)
                episode_end |= (terminated | truncated).detach().cpu()
                h = core.robot_root_states[:, 2].detach().cpu()
                up = (-core.projected_gravity[:, 2]).detach().cpu()
                speed = core.robot_root_states[:, 7:9].norm(dim=-1).detach().cpu()
                heights[step], uprights[step] = h, up
                stable_history[step] = (h >= .55) & (up >= .80) & (speed <= .30)
                if (step + 1) % 200 == 0:
                    print(f"[GETUP] {step + 1}/{getup_steps}", flush=True)

        trials = []
        for i, (name, _, _, yaw) in enumerate(cases):
            first_stable_s = None
            for start in range(getup_steps - stable_window + 1):
                if bool(stable_history[start:start + stable_window, i].all()):
                    first_stable_s = round((start + stable_window) * dt, 2)
                    break
            trials.append({
                "direction_of_original_fall": name, "initial_yaw_deg": yaw,
                "captured_ground_pose": bool(found[i]),
                "capture_after_push_s": round(capture_step[i] * dt, 2) if capture_step[i] else None,
                "restart_height_m": round(float(initial_h[i]), 4),
                "restart_tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(initial_up[i]))))), 2),
                "ever_stable_for_half_second": first_stable_s is not None,
                "first_stable_s": first_stable_s,
                "stable_at_20s": bool(stable_history[-stable_window:, i].all()),
                "final_height_m": round(float(heights[-1, i]), 4),
                "final_tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(uprights[-1, i]))))), 2),
                "episode_ended": bool(episode_end[i]),
            })
        result = {
            "checkpoint_steps": step,
            "method": "fall induced by 3m/s root COM velocity delta; capture root below 0.25m; restart from same pose with zero velocity",
            "test_duration_s": getup_steps * dt,
            "criterion": "last 0.5s: root >=0.55m, upright cosine >=0.8, horizontal speed <=0.3m/s",
            "trials": trials,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"captured": sum(x["captured_ground_pose"] for x in trials),
                          "ever_stable": sum(x["ever_stable_for_half_second"] for x in trials),
                          "stable_at_20s": sum(x["stable_at_20s"] for x in trials),
                          "output": str(args.output)}), flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
