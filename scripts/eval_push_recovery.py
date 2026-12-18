"""Controlled velocity-impulse standing and push-recovery evaluation for RPO.

This measures simulation behavior; the impulse is a change in root COM velocity,
not a force in newtons. The script does not change the trained checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import torch

from ufo.agents.common.checkpoint import checkpoint_load_device, load_model_from_checkpoint_dir
from ufo.inference.reward_inference import _default_standing_target_states
from ufo.inference.runtime import load_mjlab_env_cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-folder", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--standing-z", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.15, 0.30, 0.50, 0.75],
                        help="Root COM horizontal velocity deltas in m/s.")
    parser.add_argument("--post-s", type=float, default=4.0)
    args = parser.parse_args()
    status = args.model_folder / "checkpoint" / "train_status.json"
    step = json.loads(status.read_text(encoding="utf-8"))["global_time"]

    device = args.device
    speeds = tuple(args.speeds)
    if any(speed < 0 for speed in speeds) or args.post_s <= 0:
        parser.error("speeds must be nonnegative and --post-s must be positive")
    directions = (("forward", 1.0, 0.0), ("backward", -1.0, 0.0),
                  ("left", 0.0, 1.0), ("right", 0.0, -1.0))
    yaw_deg = (-5.0, 0.0, 5.0)
    cases = [(name, x, y, speed, yaw) for speed in speeds
             for name, x, y in directions for yaw in yaw_deg]
    n = len(cases)

    cfg, _ = load_mjlab_env_cfg(
        args.model_folder, data_path=args.data_path, robot_config=None, device=device,
        disable_dr=True, disable_obs_noise=True, max_episode_length_s=30.0,
    )
    wrapped, _ = cfg.build(num_envs=n)
    core = wrapped._env
    model = load_model_from_checkpoint_dir(
        args.model_folder / "checkpoint", device=checkpoint_load_device(device)
    ).to(device)
    model.eval()
    latent_data = joblib.load(args.standing_z)
    z0 = torch.as_tensor(latent_data["move-ego-0-0"][0], device=device, dtype=torch.float32).reshape(1, -1)
    z = z0.expand(n, -1).contiguous()
    targets = _default_standing_target_states(wrapped, device)
    for i, (_, _, _, _, yaw) in enumerate(cases):
        radians = math.radians(yaw)
        targets["root_states"][i, 3:7] = torch.tensor(
            [0.0, 0.0, math.sin(radians / 2), math.cos(radians / 2)],
            device=device, dtype=torch.float32,
        )

    dt = float(core.dt)
    warmup_steps = round(2.0 / dt)
    post_steps = round(args.post_s / dt)
    # Upright is the cosine of the root tilt. A low root indicates floor contact.
    stand_height = 0.55
    fall_height = 0.35
    fall_upright = 0.50
    recovery_upright = 0.80
    recovery_speed = 0.30
    stable_window = max(1, round(0.50 / dt))

    try:
        with torch.no_grad():
            obs, _ = wrapped.reset(to_numpy=False, target_states=targets)
            height = torch.empty((warmup_steps + post_steps + 1, n), device="cpu")
            upright = torch.empty_like(height)
            xy_speed = torch.empty_like(height)
            max_effort_ratio = torch.zeros(n, device="cpu")
            episode_end = torch.zeros(n, dtype=torch.bool, device="cpu")

            def capture(index: int) -> None:
                height[index] = core.robot_root_states[:, 2].detach().cpu()
                upright[index] = (-core.projected_gravity[:, 2]).detach().cpu()
                xy_speed[index] = core.robot_root_states[:, 7:9].norm(dim=-1).detach().cpu()
                effort = (core.torques.abs() / core.rated_effort).amax(dim=-1).detach().cpu()
                max_effort_ratio.copy_(torch.maximum(max_effort_ratio, effort))

            capture(0)
            for step in range(warmup_steps):
                obs, _, terminated, truncated, _ = wrapped.step(model.act(obs, z, mean=True), to_numpy=False)
                episode_end |= (terminated | truncated).detach().cpu()
                capture(step + 1)
            print(f"[PUSH] warmup complete: height range {height[warmup_steps].min():.3f}..{height[warmup_steps].max():.3f}", flush=True)

            # Apply one calibrated velocity delta in body horizontal axes.
            velocity = core.robot.data.root_com_vel_w[:, :6].clone()
            before = velocity[:, :2].detach().cpu().tolist()
            for i, (_, x, y, speed, yaw) in enumerate(cases):
                a = math.radians(yaw)
                velocity[i, 0] += speed * (x * math.cos(a) - y * math.sin(a))
                velocity[i, 1] += speed * (x * math.sin(a) + y * math.cos(a))
            core.robot.write_root_com_velocity_to_sim(velocity)
            core.mjlab_env.scene.write_data_to_sim()
            core.mjlab_env.sim.forward()
            core._refresh_state()

            for step in range(post_steps):
                obs, _, terminated, truncated, _ = wrapped.step(model.act(obs, z, mean=True), to_numpy=False)
                episode_end |= (terminated | truncated).detach().cpu()
                capture(warmup_steps + step + 1)
                if (step + 1) % 50 == 0:
                    print(f"[PUSH] post-push {step + 1}/{post_steps}", flush=True)

        records = []
        for i, (direction, _, _, impulse, yaw) in enumerate(cases):
            pre_h = height[: warmup_steps + 1, i]
            pre_up = upright[: warmup_steps + 1, i]
            post_h = height[warmup_steps + 1 :, i]
            post_up = upright[warmup_steps + 1 :, i]
            post_speed = xy_speed[warmup_steps + 1 :, i]
            baseline_stable = bool((pre_h[-stable_window:] >= stand_height).all()
                                   and (pre_up[-stable_window:] >= recovery_upright).all())
            nonfinite = bool((~torch.isfinite(post_h)).any() or (~torch.isfinite(post_up)).any()
                             or (~torch.isfinite(post_speed)).any())
            fell = bool(nonfinite or (post_h < fall_height).any() or (post_up < fall_upright).any())
            stable = (post_h >= stand_height) & (post_up >= recovery_upright) & (post_speed <= recovery_speed)
            recovery_s = None
            for start in range(len(stable) - stable_window + 1):
                if bool(stable[start : start + stable_window].all()):
                    recovery_s = round(start * dt, 3)
                    break
            end_stable = bool(stable[-stable_window:].all())
            records.append({
                "direction": direction, "delta_v_m_s": impulse, "initial_yaw_deg": yaw,
                "baseline_stable": baseline_stable, "fell": fell, "nonfinite": nonfinite,
                "recovered": end_stable, "recovery_time_s": recovery_s,
                "min_root_height_m": round(float(post_h.min()), 4) if not nonfinite else None,
                "max_root_tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(post_up.min()))))), 2) if not nonfinite else None,
                "final_xy_speed_m_s": round(float(post_speed[-1]), 4),
                "peak_effort_over_rated": round(float(max_effort_ratio[i]), 3),
                "episode_ended": bool(episode_end[i]),
                "xy_velocity_before_m_s": [round(v, 4) for v in before[i]],
            })

        summary = []
        for speed in speeds:
            for direction, _, _ in directions:
                subset = [x for x in records if x["delta_v_m_s"] == speed and x["direction"] == direction]
                valid = [x for x in subset if x["baseline_stable"]]
                summary.append({
                    "direction": direction, "delta_v_m_s": speed,
                    "trials": len(subset), "valid_baseline": len(valid),
                    "no_fall": sum(not x["fell"] for x in valid),
                    "recovered_at_end": sum(x["recovered"] for x in valid),
                    "median_recovery_s": sorted(x["recovery_time_s"] for x in valid if x["recovery_time_s"] is not None)[len([x for x in valid if x["recovery_time_s"] is not None]) // 2] if any(x["recovery_time_s"] is not None for x in valid) else None,
                })
        result = {
            "model_checkpoint_steps": step, "test_kind": "simulation_root_com_velocity_delta",
            "is_force_newtons": False, "domain_randomization": False,
            "observation_noise": False, "control_dt_s": dt,
            "warmup_s": warmup_steps * dt, "post_push_s": post_steps * dt,
            "criteria": {"stand_height_m": stand_height, "fall_height_m": fall_height,
                         "fall_upright_cos": fall_upright, "recovery_upright_cos": recovery_upright,
                         "recovery_xy_speed_m_s": recovery_speed,
                         "stable_window_s": stable_window * dt},
            "summary": summary, "trials": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
        print(json.dumps({"output": str(args.output), "summary": summary}), flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
