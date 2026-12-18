from pathlib import Path
import numpy as np
import json, base64, xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
robot = root.parents[1] / "ufo/data/robots/rpo"
data = np.load(root / "stance.npz")
frames = data["frames"]
assert np.isfinite(frames).all() and not data["failed"].any()
assert np.allclose(np.linalg.norm(frames[:, :, :, 3:], axis=-1), 1, atol=0.001)


def encode(arr):
    return base64.b64encode(arr.tobytes()).decode()


meshes = []
for b in ET.parse(robot / "rpo_23dof.xml").iter("body"):
    raw = (robot / "meshes" / (b.get("name") + ".STL")).read_bytes()
    vertices = np.frombuffer(raw[84:], dtype=[("normal", "3f"), ("points", "(3,3)f"), ("attr", "u2")])["points"].reshape(-1, 3)
    verts, idx = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    assert len(verts) < 65536
    meshes.append([encode(verts.astype("<f4")), encode(idx.astype("<u2"))])
assert len(meshes) == 24
metrics = data["metrics"]
clips = []
for i in range(86):
    positions = frames[:, i].copy()
    positions[:, :, :2] -= frames[0, i, 0, :2]
    clips.append([encode(positions), encode(metrics[:, i]), encode(data["modes"][:, i].astype("uint8"))])
three = (root / "three.min.js").read_text(encoding="utf8")
html = (root / "stance.html.in").read_text(encoding="utf8")
html = html.replace("/*ENGINE*/", three).replace("/*MESHES*/", json.dumps(meshes)).replace("/*CLIPS*/", json.dumps(clips))
(root / "RPO-Stance.html").write_text(html, encoding="utf8")
