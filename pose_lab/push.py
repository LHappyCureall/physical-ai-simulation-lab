"""Rigid transforms predicted by the tabletop action model. NumPy inference inside Kit."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import CELL, CELLS
from .protocol import tabletop

SCALE = np.array([.05, .03, .01, .3, .3, .65])
TIMES = np.array([24, 42, 60, 120])


def load(path):
    with np.load(Path(path), allow_pickle=False) as src:
        return dict(src)


def orient(p):
    return Rotation.from_quat(p[..., 3:7].reshape(-1, 4)).as_matrix().reshape(*p.shape[:-1], 3, 3)


def encode(pose, commands):
    """Translation-invariant action and body features, including all target tiles."""
    rot = orient(pose)
    relative = (pose[:, 1:, :2]-pose[:, :1, :2])/.15
    c = commands.copy()
    c[:, :4] -= np.tile(pose[:, 0, :2], (1, 2))
    c[:, :4] /= .05
    c[:, 4] = (commands[:, 4]-.4)/.06
    heading = rot[:, :, :2, 0].reshape(len(pose), -1)
    tiles = CELLS[0]@rot[:, 0, :2, :2].transpose(0, 2, 1)
    offset = tiles/.05-c[:, None, 2:4]
    return np.column_stack((c, heading, relative.reshape(len(c), -1), offset.reshape(len(c), -1))).astype('f')


def labels(p, target):
    r = orient(target)@orient(p)[:, None].swapaxes(-1, -2)
    rv = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(*target.shape[:-1], 3)
    return (np.concatenate((target[..., :3]-p[:, None, :, :3], rv), -1)/SCALE).astype('f')


def training_data(src, key):
    initial, cmds = tabletop(key)
    with np.load(src/f'{key}.npz') as z:
        state = z['state']
    np.testing.assert_allclose(state[:, 0], initial, atol=3.e-6)
    return encode(initial, cmds), labels(initial, state[:, TIMES])


def predict(pose, commands, net, final=True):
    x = encode(pose, commands)
    for k in (0, 2, 4, 6):
        x = x@net[f'{k}.weight'].T+net[f'{k}.bias']
        if k != 6:
            x = x/(1+np.exp(-np.clip(x, -70, 70)))
    delta = x.reshape(-1, len(TIMES), 3, 6)*SCALE
    if final:
        delta = delta[:, -1:]
    p = pose[:, None, :, :3]+delta[..., :3]
    r = Rotation.from_rotvec(delta[..., 3:].reshape(-1, 3)).as_matrix().reshape(*p.shape[:-1], 3, 3)
    q = Rotation.from_matrix((r@orient(pose)[:, None]).reshape(-1, 3, 3)).as_quat()
    out = np.concatenate((p, q.reshape(*p.shape[:-1], 4)), -1)
    return out[:, 0] if final else out
