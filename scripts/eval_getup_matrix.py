from pathlib import Path
import json, math, torch, joblib, numpy as np
from ufo.agents.common.checkpoint import checkpoint_load_device, load_model_from_checkpoint_dir
from ufo.inference.reward_inference import _default_standing_target_states
from ufo.inference.runtime import load_mjlab_env_cfg
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model-folder", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
args = parser.parse_args()
out = args.output_dir
out.mkdir(exist_ok=False, parents=True)
run = args.model_folder.resolve()
dev = "cuda:0"
cfg, _ = load_mjlab_env_cfg(
    run, data_path=None, robot_config=None, device=dev, disable_dr=True, disable_obs_noise=True, max_episode_length_s=30.0
)
p = np.load("ufo/data/rpo_recovery_ground_poses.npz", allow_pickle=False)
names = list(map(str, p["direction"]))
n = len(names)
assert n == 12
N = 4 * n
env, _ = cfg.build(num_envs=N)
core = env._env
dt = float(core.dt)
model = load_model_from_checkpoint_dir(run / "checkpoint", device=checkpoint_load_device(dev)).to(dev).eval()
d = joblib.load(run / "reward_inference/reward_locomotion.pkl")
z = torch.as_tensor(d["move-ego-0-0"][0], device=dev, dtype=torch.float32).reshape(1, -1).expand(N, -1)
targets = _default_standing_target_states(env, dev)
push = torch.zeros((N, 2), device=dev)
for i in range(N):
    j = i % n
    a = math.radians(float(p["source_yaw_deg"][j]))
    if i < 2 * n:
        targets["root_states"][i] = torch.as_tensor(p["root_states"][j], device=dev)
        targets["root_states"][i, :3] += core.env_origins[i]
        targets["dof_states"][i] = torch.as_tensor(p["dof_states"][j], device=dev)
    else:
        targets["root_states"][i, 3:7] = torch.tensor([0, 0, math.sin(a / 2), math.cos(a / 2)], device=dev)
        angle = a + dict(forward=0, backward=math.pi, left=math.pi / 2, right=-math.pi / 2)[names[j]]
        push[i] = torch.tensor([3 * math.cos(angle), 3 * math.sin(angle)], device=dev)
limited = (torch.arange(N, device=dev) // n % 2 == 1)[:, None]
prev = torch.zeros((N, 23), device=dev)


def state():
    r = core.robot_root_states
    return torch.stack([r[:, 2], -core.projected_gravity[:, 2], r[:, 7:9].norm(dim=-1)], 1)


with torch.no_grad():
    obs, _ = env.reset(to_numpy=False, target_states=targets)
    data = [state().cpu()]
    done = []
    warm = round(2 / dt)
    for t in range(round(22 / dt)):
        if t == warm:
            v = core.robot.data.root_com_vel_w[:, :6].clone()
            v[:, :2] += push
            core.robot.write_root_com_velocity_to_sim(v)
            core.mjlab_env.scene.write_data_to_sim()
            core.mjlab_env.sim.forward()
            core._refresh_state()
        raw = model.act(obs, z, mean=True)
        target = (raw * 3.2).clamp(-0.6, 0.6)
        prev = prev + (target - prev).clamp(-8 * dt, 8 * dt)
        obs, _, term, trunc, _ = env.step(torch.where(limited, prev / 3.2, raw), to_numpy=False)
        data.append(state().cpu())
        done.append((term | trunc).flatten().cpu())
        if t % 250 == 0:
            print(t, flush=True)
data = torch.stack(data).numpy()
done = torch.stack(done).numpy()
np.savez_compressed(out / "trace.npz", states=data, done=done, dt=dt)
rows = []
window = round(0.5 / dt)
for i in range(N):
    dyn = i >= 2 * n
    start = warm if dyn else 0
    end = start + round(20 / dt)
    h, u, v = data[start : end + 1, i].T
    alive = ~np.maximum.accumulate(np.r_[False, done[:end, i]])[start:]
    ground = np.where((h < 0.25) & alive)[0]
    floor = int(ground[0]) if len(ground) else None
    ok = (h >= 0.55) & (u >= 0.8) & (v <= 0.3) & alive
    valid_start = not dyn or bool(ok[:1].all() and (data[warm - window + 1 : warm + 1, i, 0] >= 0.55).all())
    if floor is None or not valid_start:
        ok[:] = False
    else:
        ok[: floor + 1] = False
    hits = np.flatnonzero(np.convolve(ok.astype(int), np.ones(window, dtype=int), "valid") == window)
    first = int(hits[0] + window - 1) if len(hits) else None
    rows.append(
        dict(
            test="push" if dyn else "fixed",
            limits=bool(i // n % 2),
            direction=names[i % n],
            yaw_deg=float(p["source_yaw_deg"][i % n]),
            start_valid=valid_start,
            ground_s=None if floor is None else round(floor * dt, 2),
            first_stable_after_ground_s=None if first is None else round((first - floor) * dt, 2),
            stable_at_20s=bool(ok[-window:].all()),
            ended=not bool(alive[-1]),
            final_height_m=round(float(h[-1]), 3),
        )
    )
result = dict(
    checkpoint=json.loads((run / "checkpoint/train_status.json").read_text())["global_time"],
    task="move-ego-0-0",
    dt=dt,
    criterion="ground <0.25 m; 0.5 s height >=0.55 m, upright cosine >=0.8, speed <=0.30 m/s, no episode reset",
    trials=rows,
)
(out / "results.json").write_text(json.dumps(result, indent=2))
print("DONE", flush=True)
env.close()
