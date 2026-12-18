"""Generate contact-graph trajectory sets for a 12-second mixture objective."""
from pathlib import Path
import argparse
import numpy as np
from impact_lab.ensemble import candidates, CADENCE, MEMBERS
from impact_lab.rollout import weights, rollout
from .solver import solver
from .data import checked


def hypotheses(start, attrs, actions, contact, coupled, stride=1):
    b, t, n, _ = actions.shape
    # Same initial perturbation budget and seed as V13.
    noise = np.random.default_rng(13271).standard_normal((MEMBERS, n, 4))
    noise[0] = 0.
    noise *= [3.e-6, 3.e-6, 1.2e-5, 1.2e-5]
    p = (start[:, None]+noise).reshape(-1, n, 4)
    result = rollout(p, attrs.repeat(MEMBERS, 0), actions.repeat(MEMBERS, 0), contact,
                     coupled=coupled)
    paths = result.reshape(b, MEMBERS, t+1, n, 4).transpose(0, 2, 3, 1, 4)
    # Keep the V13 elapsed-time feature in units of ten seconds (0..1.2).
    return candidates(paths[:, ::stride], stride=stride)


def prepare(source, dest, base, graph):
    dest.mkdir(exist_ok=False, parents=True)
    contact, coupled = weights(base), solver(weights(graph))
    for split in ('val', 'train'):
        s, a, f = checked(source, split)
        x, y = [], []
        for start in range(0, len(a), 96):
            sl = slice(start, start+96)
            xs, ys = hypotheses(s[sl, 0], a[sl], f[sl], contact, coupled, CADENCE)
            x.append(xs[:, 1:])
            y.append(ys[:, 1:])
            print(split, min(start+96, len(a)), flush=True)
        np.savez_compressed(dest/f'{split}.npz', x=np.concatenate(x), y=np.concatenate(y),
                            target=s[:, CADENCE::CADENCE, :, :2])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'dest', 'base', 'graph'):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.source, a.dest, a.base, a.graph)
