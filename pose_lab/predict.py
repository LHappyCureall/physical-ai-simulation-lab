"""Causal NumPy unroll of the two PyTorch GRUs. No recorded poses enter forecast()."""
import numpy as np
from scipy.spatial.transform import Rotation
from .representation import inputs, decode, records, apply_spin, STRIDE
from .geometry import HZ
from .tags import estimate


def recurrent(x, u, w, cell, output):
    def linear(h, layer):
        return h@w[layer+'.weight'].T+w[layer+'.bias']
    def sigmoid(z):
        return 1./(1.+np.exp(-np.clip(z, -65., 65.)))
    def mlp(h, name):
        z = linear(h, name+'.0')
        return linear(z*sigmoid(z), name+'.2')
    h = np.tanh(mlp(x, 'start'))
    xs = np.broadcast_to(x[:, None], (*u.shape[:2], x.shape[-1]))
    inp = np.concatenate((xs, u), -1)
    gates = inp@w[cell+'.weight_ih_l0'].T+w[cell+'.bias_ih_l0']
    out = []
    for t in range(u.shape[1]):
        hh = h@w[cell+'.weight_hh_l0'].T+w[cell+'.bias_hh_l0']
        ir, iz, inc = np.split(gates[:, t], 3, -1)
        hr, hz, hn = np.split(hh, 3, -1)
        new = np.tanh(inc+sigmoid(ir+hr)*hn)
        h = new+sigmoid(iz+hz)*(h-new)
        out.append(h)
    return mlp(np.stack(out, 1), output)


def forecast(initial, force, models, direct=False):
    """Predict one pose every twelve ticks from t=0 and the prescribed force plan."""
    b, t = force.shape[:2]
    if (initial.shape != (b, 3, 13) or t % STRIDE or not np.isfinite(initial).all()
            or not np.isfinite(force).all()):
        raise ValueError('Invalid starting state or incomplete 100 ms blocks')
    x, u = inputs(initial[:, None], force)
    frames = t//STRIDE
    d = recurrent(x[:, 0].reshape(b, -1), u.reshape(b, frames, 9), models['motion'], 'recurrent', 'head')
    poses = decode(d.reshape(b, frames, 3, 9)+x[..., :9])
    if not direct:
        f, v = records(x, u)
        spin = recurrent(f[:, 0], v, models['spin'], 'rnn', 'readout')
        rv = spin.reshape(b, 3, frames, 3).transpose(0, 2, 1, 3)
        poses[..., 3:7] = apply_spin(x[:, 0], rv)
    return poses


def camera_states(archive):
    """Each update uses a single burst ending at the decision tick. Never read object truth."""
    with np.load(archive) as z:
        rgb, depth, lut = z['rgb'], z['depth'], z['lut']
        ticks, centers, intrinsics, T = z['ticks'], z['center'], z['K_tiles'], z['T']
        bursts = len(ticks)//3
        np.testing.assert_array_equal(ticks, (HZ*np.arange(1, bursts+1)[:, None]-[2, 1, 0]).ravel())
    sensed = np.array([[estimate(im, dep, K, T, center, calibration)
                        for im, dep, calibration in zip(images, depths, lut)]
                       for images, depths, K, center in zip(rgb, depth, intrinsics, centers)])
    updates = np.full((len(sensed), bursts, 3, 13), np.nan)
    for i, sequence in enumerate(sensed):
        for j, burst in enumerate(sequence.reshape(bursts, 3, 3, 7)):
            if not np.isfinite(burst[-2:]).all():
                continue
            for obj in range(3):
                count = 2 if np.isfinite(burst[0, obj]).all() else 1
                left, right = burst[-1-count, obj], burst[-1, obj]
                delta = Rotation.from_quat(right[3:])*Rotation.from_quat(left[3:]).inv()
                updates[i, j, obj] = np.r_[right, (right[:3]-left[:3])*HZ/count,
                                            delta.as_rotvec()*HZ/count]
    return ticks, sensed, updates


def refresh(initial, force, updates, models):
    """Output the prior forecast at the refresh time. Corrections apply strictly afterwards."""
    b, t = force.shape[:2]
    if updates.shape != (b, t//HZ-1, 3, 13):
        raise ValueError('Expected a full scene observation for each interior second')
    pred = forecast(initial, force, models)
    for idx in range(updates.shape[1]):
        k = (idx+1)*HZ
        valid = np.isfinite(updates[:, idx]).all((1, 2))
        if valid.any():
            pred[valid, k//STRIDE:] = forecast(updates[valid, idx], force[valid, k:], models)
    return pred
