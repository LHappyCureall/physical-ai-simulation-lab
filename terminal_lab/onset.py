"""V54 Franka target-push contact scoring. Deployment requires only NumPy."""
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1]/'reference/terminal/onset/weights.npz'
VARIANTS = ('balanced', 'uniform')
MEMBERS, HIDDEN, INPUTS = 3, 24, 26
WIDTH = INPUTS+5
SHAPES = dict(mean=(WIDTH,), scale=(WIDTH,), w=(MEMBERS, WIDTH, HIDDEN),
              b=(MEMBERS, 1, HIDDEN), v=(MEMBERS, HIDDEN, 2), c=(MEMBERS, 1, 2))


def design(x):
    """Expand clipped V51 features with predicted relative-center geometry only."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != INPUTS or not np.isfinite(x).all():
        raise ValueError('Expected finite N by 26 response features')
    x = x.clip(-3., 3.)
    start = x[:, 13:15]*[.08, .06]
    end = x[:, 15:17]*.06
    move = end-start
    t = (-(start*move).sum(1)/np.maximum((move**2).sum(1), 1.e-12)).clip(0., 1.)
    closest = np.linalg.norm(start+t[:, None]*move, axis=1)
    distance = np.linalg.norm(start, axis=1)
    return np.column_stack((x, distance, closest, t, distance-closest, np.abs(x[:, 4])))


def forward(net, x):
    h = np.tanh(x@net['w']+net['b'])
    logits = h@net['v']+net['c']
    return h, .5+.5*np.tanh(.5*logits)


def predict(net, x):
    """Return N by 3 scores for zero, one or at least two per-stroke rising edges."""
    z = ((design(x)-net['mean'])/net['scale']).clip(-4., 4.)
    _, p = forward(net, z)
    any_hit, repeated = p[..., 0], p[..., 1]
    return np.stack((1.-any_hit, any_hit*(1.-repeated), any_hit*repeated), -1).mean(0)


def load(path=DEFAULT):
    """Read both fixed ensembles without loading any training data or simulator."""
    path = Path(path)
    if path.is_dir():
        path /= 'weights.npz'
    ensembles = {}
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {name+'_'+k for name in VARIANTS for k in SHAPES}:
            raise ValueError('Missing or unexpected V54 parameters')
        for name in VARIANTS:
            net = {}
            for k, shape in SHAPES.items():
                a = data[name+'_'+k]
                if (a.shape != shape or a.dtype.kind != 'f' or not np.isfinite(a).all()
                        or (k == 'scale' and (a <= 0.).any())):
                    raise ValueError('Invalid V54 parameter '+k)
                a.flags.writeable = False
                net[k] = a
            ensembles[name] = net
    return ensembles
