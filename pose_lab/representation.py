"""Common representation for training and pure NumPy inference."""
import numpy as np
from scipy.spatial.transform import Rotation
from .geometry import HZ, MASS
from .push import orient

STRIDE = 12
SCALE = np.array([.22, .22, .10], dtype='f')
ORIGIN = np.array([0., 0., .116], dtype='f')


def inputs(state, force):
    """State embeddings for possible starting ticks and known external impulse sequences."""
    seq = state[:, ::STRIDE]
    r = orient(seq)[..., :2, :].reshape(*seq.shape[:-1], 6)
    pose = np.concatenate(((seq[..., :3]-ORIGIN)/SCALE, r), -1)
    x = np.concatenate((pose, seq[..., 7:10], seq[..., 10:]/12), axis=-1)
    dv = force.reshape(len(state), -1, STRIDE, 3, 3).sum(2)/HZ/MASS[:, None]
    return x.astype('f'), dv.astype('f')


def matrices(r):
    """Right-handed orthonormal frames from the first two predicted rows."""
    a, b = r[..., :3], r[..., 3:]
    a = a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-9)
    b = b-a*(a*b).sum(-1, keepdims=True)
    b = b/np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1.e-9)
    return np.stack((a, b, np.cross(a, b)), -2)


def decode(z):
    xyz = z[..., :3]*SCALE+ORIGIN
    r = matrices(z[..., 3:].astype(float))
    if np.min(np.linalg.det(r)) < .99999:
        raise ValueError('Degenerate orientation output')
    quat = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*xyz.shape[:-1], 4)
    return np.concatenate((xyz, quat), -1)


def records(x, u):
    p = x[..., [0, 1, 2, 9, 10, 11]]
    ids = np.broadcast_to(np.eye(3, dtype='f'), (*p.shape[:-1], 3))
    f = np.concatenate((x, ids, np.roll(p, 1, axis=2)-p, np.roll(p, -1, axis=2)-p), -1)
    return f.transpose(0, 2, 1, 3).reshape(-1, x.shape[1], 30), u.transpose(0, 2, 1, 3).reshape(-1, u.shape[1], 3)


def apply_spin(start, vectors):
    q = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape[:-1], 3, 3)
    r = q@matrices(start[..., 3:9])[:, None]
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*vectors.shape[:-1], 4)
