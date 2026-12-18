"""Bake left/right averaging into the batch dimension of the original actor."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

root = Path(__file__).resolve().parent
model = onnx.load(root / 'walk128.onnx')
graph = model.graph
permutation = np.arange(631, dtype=np.int64)
signs = np.ones(631, dtype=np.float32)
joint_map = np.array([6,7,8,9,10,11,0,1,2,3,4,5,12,18,19,20,21,22,13,14,15,16,17])
joint_sign = np.array([-1,-1,1,1,1,-1]*2 + [-1] + [1,-1,-1,1,-1]*2, dtype=np.float32)
# Current pose, velocity, last action, then four time steps per history field.
for start in [0,23,52,75,179,271]:
    for frame in range(4 if start >= 75 else 1):
        offset = start + 23*frame
        permutation[offset:offset+23] = joint_map + offset
        signs[offset:offset+23] = joint_sign
signs[46:52] = [1,-1,1,-1,1,-1]
signs[167:179] = [-1,1,-1]*4
signs[363:375] = [1,-1,1]*4
assert np.array_equal(permutation[permutation], np.arange(631))
assert np.all(signs[permutation] * signs == 1)

for name, array in {
    'input_map': permutation, 'input_sign': signs,
    'output_map': joint_map, 'output_sign': joint_sign,
    'direct_index': np.array([0],np.int64), 'reflected_index': np.array([1],np.int64),
    'half': np.array([.5],np.float32)
}.items():
    graph.initializer.append(numpy_helper.from_array(array,name))

graph.input[0].name = 'observation'
graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
graph.output[0].name = 'stance'
for axis, size in enumerate((1,23)):
    graph.output[0].type.tensor_type.shape.dim[axis].dim_value = size
nodes = list(graph.node)
del graph.node[:]
del graph.value_info[:]
node = helper.make_node
graph.node.extend([
    node('Gather',['observation','input_map'],['swapped'],axis=1),
    node('Mul',['swapped','input_sign'],['reflected']),
    node('Concat',['observation','reflected'],['actor_obs'],axis=0),
    *nodes,
    node('Gather',['action','direct_index'],['direct'],axis=0),
    node('Gather',['action','reflected_index'],['other'],axis=0),
    node('Gather',['other','output_map'],['reordered'],axis=1),
    node('Mul',['reordered','output_sign'],['mirrored']),
    node('Add',['direct','mirrored'],['combined']),
    node('Mul',['combined','half'],['stance']),
])
onnx.checker.check_model(model)
onnx.save(model,root/'stance128.onnx')
def session(name):
    return ort.InferenceSession(str(root/name),providers=['CPUExecutionProvider'])
original = session('walk128.onnx')
stance = session('stance128.onnx')
rng = np.random.default_rng(128)
for i in range(32):
    obs = rng.normal(size=(1,631)).astype(np.float32)
    obs[:,375:] = np.load(root/'stand.npz')['z']
    if i==0:
        obs[:,:375] = 0
        obs[:,48] = -1
    mirrored = obs[:,permutation]*signs
    a = original.run(None,{'actor_obs':obs})[0]
    b = original.run(None,{'actor_obs':mirrored})[0]
    expected = (a + b[:,joint_map]*joint_sign)/2
    y = stance.run(None,{'observation':obs})[0]
    np.testing.assert_allclose(y,expected,atol=1e-5,rtol=1e-4)
    if i==0:
        np.concatenate([obs,y],axis=1).tofile(root/'stance_check.bin')
print('32 actor parity checks passed')

