"""Check model file integrity and replay the stored actor reference on CPU."""
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path(__file__).resolve().parent
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, filename = line.split()
    path = root / filename
    if not path.is_file():
        raise SystemExit(f"Missing {filename}. Extract the v1.0.0 policy archive at the repository root.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch for {filename}")

x = np.fromfile(root / "stance_check.bin", dtype="<f4").reshape(1, 654)
z = np.load(root / "stand.npz", allow_pickle=False)["z"]
np.testing.assert_array_equal(x[:, 375:631], z)
np.testing.assert_allclose(np.linalg.norm(z), 16, rtol=1e-5)
sessions = {}
for file, feed in [("walk128.onnx", "actor_obs"), ("stance128.onnx", "observation")]:
    session = ort.InferenceSession(str(root / file), providers=["CPUExecutionProvider"])
    sessions[file] = session
    y = session.run(None, {feed: x[:, :631]})[0]
    if y.shape != (1, 23) or not np.isfinite(y).all():
        raise ValueError(f"Invalid output from {file}")
    print(file, y.shape, "L2", float(np.linalg.norm(y)))
    if file == "stance128.onnx":
        np.testing.assert_allclose(y, x[:, 631:], atol=1e-5, rtol=1e-4)

# Independent mirror calculation across both current state and four historical frames.
idx = [6,7,8,9,10,11,0,1,2,3,4,5,12,18,19,20,21,22,13,14,15,16,17]
sign = np.array([-1,-1,1,1,1,-1]*2+[-1]+[1,-1,-1,1,-1]*2, np.float32)
sample = np.random.default_rng(128).normal(size=(32,631)).astype(np.float32)
sample[:, 375:] = z
def reflect(obs):
    out = obs.copy()
    for start, end in ((0,46),(52,167),(179,363)):
        segment = obs[:, start:end].reshape(len(obs), -1, 23)
        out[:, start:end] = (segment[:, :, idx]*sign).reshape(len(obs), -1)
    out[:, [47,49,51]] *= -1
    out[:, 167:179] *= [-1,1,-1]*4
    out[:, 363:375] *= [1,-1,1]*4
    return out

np.testing.assert_array_equal(reflect(reflect(sample)), sample)
direct, mirror = np.split(sessions["walk128.onnx"].run(None, {
    "actor_obs": np.vstack((sample,reflect(sample)))})[0], 2)
expected = .5*(direct+mirror[:,idx]*sign)
pred = np.concatenate([sessions["stance128.onnx"].run(None, {
    "observation": row[None]})[0] for row in sample])
np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=1e-4)
print("CPU reference and 32 mirror checks passed. Max abs difference", float(abs(pred-expected).max()))
