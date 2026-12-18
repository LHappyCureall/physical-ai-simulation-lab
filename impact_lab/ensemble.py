"""Sensitivity of a rollout to small perturbations of the measured initial state."""
import argparse
from pathlib import Path
import numpy as np

from .protocol import HZ
from .rollout import weights, rollout, read

MEMBERS = 9
CADENCE = HZ//10


def paths(initial, attrs, actions, model):
    """Eight perturbed histories around the same single central trajectory."""
    b, t, n, _ = actions.shape
    noise = np.random.default_rng(13271).standard_normal((MEMBERS, n, 4))
    noise[0] = 0.
    noise *= np.array([3.e-6, 3.e-6, 1.2e-5, 1.2e-5])
    start = (initial[:, None]+noise).reshape(-1, n, 4)
    pred = rollout(start, attrs.repeat(MEMBERS, axis=0), actions.repeat(MEMBERS, axis=0), model)
    return pred.reshape(b, MEMBERS, t+1, n, 4).transpose(0, 2, 3, 1, 4)


def candidates(pred, stride=1):
    """Predictors and causal, rotation-invariant inputs at the current tick."""
    pos = pred[..., :2]
    central = pos[..., 0, :]
    mean = pos.mean(-2)
    center = mean
    # Smoothed geometric median via Weiszfeld iterations.
    for _ in range(5):
        d = pos-center[..., None, :]
        w = 1/np.sqrt((d*d).sum(-1, keepdims=True)+1.e-10)
        center = (pos*w).sum(-2)/w.sum(-2)
    choices = np.stack((central, mean, center, np.zeros_like(mean)), axis=-2)
    norm = lambda x: np.sqrt((x*x).sum(-1))
    dist = norm(pos-center[..., None, :])
    avg = dist.mean(-1)
    time = np.broadcast_to(np.arange(pred.shape[1], dtype='f')[None, :, None]/(HZ*10)*stride, avg.shape)
    x = np.stack((time, norm(central), norm(mean), norm(center), norm(central-center),
                  norm(mean-center), np.log1p(1000*avg), np.log1p(1000*np.median(dist, axis=-1)),
                  dist.max(-1), norm(pred[..., 2:]).mean(-1)), -1)
    return x, choices


def inputs(src, dest, model_dir):
    dest.mkdir(exist_ok=False, parents=True)
    model = weights(model_dir/'contact.npz')
    for split in ('val', 'train'):
        state, attrs, f = read(src/f'{split}.npz')
        x, choices = [], []
        for l in range(0, len(attrs), 96):
            sl = slice(l, l+96)
            pred = paths(state[sl, 0], attrs[sl], f[sl], model)
            # Retain one snapshot per 100 ms during training only.
            xs, ys = candidates(pred[:, ::CADENCE], stride=CADENCE)
            x.append(xs[:, 1:])
            choices.append(ys[:, 1:])
            print(split, min(l+96, len(attrs)), flush=True)
        np.savez_compressed(dest/f'{split}.npz', x=np.concatenate(x), y=np.concatenate(choices),
                            target=state[:, CADENCE::CADENCE, :, :2])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'dest', 'models'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    inputs(a.source, a.dest, a.models)
