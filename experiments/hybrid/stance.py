from pathlib import Path
import json, math, torch, joblib, numpy as np
from ufo.agents.common.checkpoint import checkpoint_load_device, load_model_from_checkpoint_dir
from ufo.inference.reward_inference import _default_standing_target_states
from ufo.inference.runtime import load_mjlab_env_cfg

out = Path(__file__).parent
run = Path("runs/rpo_walk_direction_1h_20261211").resolve()
dev = "cuda:0"
cfg, _ = load_mjlab_env_cfg(
    run, data_path=None, robot_config=None, device=dev, disable_dr=True, disable_obs_noise=True, max_episode_length_s=30.0
)
p = np.load("ufo/data/rpo_recovery_ground_poses.npz", allow_pickle=False)
names = list(map(str, p["direction"]))
n = len(names)
assert n == 12
N = 86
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
    if i < n:
        targets["root_states"][i] = torch.as_tensor(p["root_states"][j], device=dev)
        targets["root_states"][i, :3] += core.env_origins[i]
        targets["dof_states"][i] = torch.as_tensor(p["dof_states"][j], device=dev)
    elif i < 3 * n:
        targets["root_states"][i, 3:7] = torch.tensor([0, 0, math.sin(a / 2), math.cos(a / 2)], device=dev)
        angle = a + dict(forward=0, backward=math.pi, left=math.pi / 2, right=-math.pi / 2)[names[j]]
        push[i] = torch.tensor([3 * math.cos(angle), 3 * math.sin(angle)], device=dev)
import onnxruntime as ort

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
walk = ort.InferenceSession(str(out / "official.onnx"), opts, providers=["CPUExecutionProvider"])
order = [0, 6, 12, 1, 7, 13, 18, 2, 8, 14, 19, 3, 9, 15, 20, 4, 10, 16, 21, 5, 11, 17, 22]
last = torch.zeros((N, 23), device=dev)
blend = torch.zeros((N, 1), device=dev)
velocity = torch.zeros((N, 3), device=dev)
recover = torch.zeros(N, dtype=torch.bool, device=dev)
stable = torch.zeros(N, dtype=torch.long, device=dev)
settle = torch.zeros_like(stable)
failed = torch.zeros_like(recover)
frames = []
modes = []
metrics = []


def capture():
    pos = core.body_pos - core.env_origins[:, None, :]
    frames.append(torch.cat([pos, core.body_rot], -1).cpu())
    modes.append(torch.where(recover, 2, (blend[:, 0] > 0.01).long()).cpu())
    metrics.append(torch.stack([pos[:, 0, 2], -core.projected_gravity[:, 2], core.robot_root_states[:, 7:9].norm(dim=1)], 1).cpu())


mirror = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 18, 19, 20, 21, 22, 13, 14, 15, 16, 17]
sign = torch.tensor([-1, -1, 1, 1, 1, -1] * 2 + [-1] + [1, -1, -1, 1, -1] * 2, device=dev)


def joint(x):
    return x[..., mirror] * sign


def symmetric(obs):
    y = dict(obs)
    x = obs["state"]
    polar = x.new_tensor([1, -1, 1])
    y["state"] = torch.cat([joint(x[:, :23]), joint(x[:, 23:46]), x[:, 46:49] * polar, x[:, 49:52] * -polar], 1)
    y["last_action"] = joint(obs["last_action"])
    hist = obs["history_actor"].split([92, 12, 92, 92, 12], 1)
    y["history_actor"] = torch.cat(
        [
            (joint(a.reshape(N, 4, 23)) if a.shape[1] == 92 else a.reshape(N, 4, 3) * (polar if j == 4 else -polar)).flatten(1)
            for j, a in enumerate(hist)
        ],
        1,
    )
    return joint(model.act(y, z, mean=True))


# Paired baseline and calibrated straight-line trials.
baseline = torch.zeros(N, dtype=torch.bool, device=dev)
baseline[36:48] = True
baseline[60:72] = True
for j in range(24):
    angle = math.radians([-5.0, 0.0, 5.0][j % 3])
    targets["root_states"][36 + j, 3:7] = torch.tensor([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)], device=dev)
with torch.no_grad():
    obs, _ = env.reset(to_numpy=False, target_states=targets)
    reference = 2 * torch.atan2(targets["root_states"][:, 5], targets["root_states"][:, 6])
    for t in range(round(22 / dt)):
        if t == 100:
            v = core.robot.data.root_com_vel_w.clone()
            v[:, :2] += push
            core.robot.write_root_com_velocity_to_sim(v)
            core.mjlab_env.scene.write_data_to_sim()
            core.mjlab_env.sim.forward()
            core._refresh_state()
        height = core.robot_root_states[:, 2]
        upright = -core.projected_gravity[:, 2]
        speed = core.robot_root_states[:, 7:9].norm(dim=1)
        stable = torch.where((height >= 0.55) & (upright >= 0.8) & (speed <= 0.3), stable + 1, 0)
        recover = (recover | (upright < 0.5) | (height < 0.35)) & (stable < 25)
        recover[-1] = False
        cmd = torch.zeros_like(velocity)
        if 40 <= t < 100:
            cmd[24:36, 0] = 0.325
        if 50 <= t < 200:
            cmd[-2, 0] = 0.325
        if 240 <= t < 345:
            cmd[-2, 1] = 0.22
        if 385 <= t < 480:
            cmd[-2, 2] = 0.55
        if 50 <= t < 350:
            cmd[36:60, 0] = 0.325
        q = core.base_quat
        yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
        error = torch.atan2(torch.sin(reference - yaw), torch.cos(reference - yaw))
        straight = (cmd[:, 0] != 0) & (~baseline) & (~recover)
        cmd[straight, 2] = (1.4 * error[straight]).clamp(-0.25, 0.25)
        cmd[recover] = 0
        velocity = velocity.lerp(cmd, 0.18)
        settle = torch.where(cmd.norm(dim=1) > 0, 16, settle)
        settle[recover] = 0
        blend = blend.lerp((settle > 0).float()[:, None], 0.1)
        blend[recover] = 0
        settle = (settle - 1).clamp(min=0)
        capture()
        latent = z.clone()
        if 50 <= t < 220:
            latent[-1] = torch.as_tensor(d["move-ego-0-0.3"][0], device=dev).reshape(-1)
        raw = model.act(obs, latent, mean=True)
        adjust = (~recover) & (~baseline)
        adjust[-1] = False
        raw = torch.where(adjust[:, None], raw.lerp(symmetric(obs), 0.5), raw)
        x = obs["state"]
        frame = torch.cat([x[:, 49:52], x[:, 46:49], velocity, x[:, order], x[:, [23 + j for j in order]], last[:, order] / 0.25], 1)
        hist = frame.repeat(1, 10) if t == 0 else torch.cat([hist[:, 78:], frame], 1)
        pred = np.concatenate([walk.run(None, {"obs": row[None]})[0] for row in hist.cpu().numpy()])
        gait = torch.as_tensor(pred, device=dev)[:, np.argsort(order)] * 0.25
        # Stand on the two-policy midpoint, leaving walking and recovery separate.
        contribution = torch.where(adjust[:, None], 0.5 + 0.5 * blend, blend)
        target = (raw * 3.2).lerp(gait, contribution)
        # Only reference trials use the old deployment envelope.
        old = last + (target.clamp(-0.6, 0.6) - last).clamp(-0.16, 0.16)
        last = torch.where(baseline[:, None], old, target)
        obs, _, term, trunc, _ = env.step(last / 3.2, to_numpy=False)
        failed |= (term | trunc).flatten()
        if t % 200 == 0:
            print("frame", t, flush=True)
np.savez_compressed(
    out / "stance.npz",
    frames=torch.stack(frames).numpy(),
    modes=torch.stack(modes).numpy(),
    metrics=torch.stack(metrics).numpy(),
    failed=failed.cpu().numpy(),
    dt=dt,
    names=names,
)
print("done", failed.cpu(), flush=True)
env.close()
