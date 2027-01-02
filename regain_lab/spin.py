"""V175. Learn incremental and cumulative errors of the frozen V171 rotation forecast."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from pulse_lab import spin as prior
from pulse_lab.spin import PAST, TAIL, history_from, observe, pack, reversed_spin, rotate, wrap, yaw

DIR = Path(__file__).resolve().parents[1]/'reference/regain/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 42
LIMIT = 18.


def signals(parent, *args):
    return prior.signals(parent['prior'], *args)


def features(s, o, p):
    """Each feature at depth k uses the initial observations and k commands only."""
    # The inherited geometry and history projection produces signed features in
    # the push frame. Use the V171 predicted orientations for the exposed tiles.
    x, urgency, peak = prior.features(s, o, p)
    course = yaw(p['quaternion'])
    step = wrap(np.diff(course, axis=1, prepend=s['initial139']))
    def offset(z):
        return wrap(yaw(z['quaternion'])-course)

    a = p['parent']
    b = a['parent']['parent']
    c = b['parent']['parent']['parent']
    peers = np.stack((offset(a), offset(b), offset(c)), -1)
    median = np.median(peers, axis=-1)
    spread = np.max(abs(peers), axis=-1)
    guide = wrap(s['guide139']-course)
    age = np.arange(course.shape[1])/3.
    # Expected persistence of a high-error turn increases after a risky early contact.
    risk = p['refresh_score']
    cumulative = 1.-np.cumprod(1.-risk, axis=1)
    attention = np.maximum(peak, np.tanh(spread/.45))
    translation = np.diff(s['paths'][:, :, 0, :2], axis=1, prepend=s['obs'][:, None, 0, :2])
    ray = s['commands'][..., 2:4]-s['commands'][..., :2]
    direction = ray/np.linalg.norm(ray, axis=-1, keepdims=True).clip(.001)
    slip = prior.cross(direction, translation)/prior.CELL
    lag = np.roll(step, 1, axis=1)
    lag[:, 0] = 0.
    risk_turn = np.cumsum(step*risk, axis=1)
    extra = np.stack((median, median*peak, spread*step, lag, lag*urgency, slip,
                      np.cumsum(slip, axis=1), np.diff(guide, axis=1, prepend=0.),
                      np.diff(median, axis=1, prepend=0.), risk_turn*age,
                      x[..., 8]*cumulative, x[..., 10]*attention,
                      x[..., 3]*cumulative, step*urgency, lag*step**2), axis=-1)
    return np.concatenate((x, peers, extra), axis=-1), attention


def paths(net, x, attention):
    """Regress the current endpoint, integrate turn increments and consult the severe-event model."""
    z = (x/net['scale']).clip(-4., 4.)
    endpoint = z@net['endpoint']
    increment = z@net['increment']
    specialist = z@net['rare']
    drift = np.cumsum(increment, axis=1)
    urgent = attention*specialist
    return np.stack((endpoint, drift, urgent), axis=-1).clip(-LIMIT, LIMIT)


def uniform(net):
    """Control with ordinary layout weights and no severe-event specialist."""
    return dict(net, endpoint=net['uniform_endpoint'], increment=net['uniform_increment'],
                rare=np.zeros(WIDTH), gain=net['uniform_gain'])


def correction(net, x, attention):
    shifts = paths(net, x, attention)
    gain = net['gain'][:x.shape[1]]
    return np.sum(shifts*gain, axis=-1).clip(-LIMIT, LIMIT)


def predict(net, s, o, parent=None):
    p = prior.predict(net['prior'], s, o) if parent is None else parent
    delta = np.radians(correction(net, *features(s, o, p)))
    # Keep V171's observation process and event probabilities fixed. Compare
    # signed yaw on exactly the same pre-contact observations and planned poses.
    return dict(p, parent=p, shift=p['shift']+delta, quaternion=rotate(p['quaternion'], delta),
                correction=delta)


def detail(z, i):
    return prior.detail(z, i)


def forecast(net, observed, commands, guides, mu, mass, impulse, layout, history=None, *,
             details=None, nospin=False):
    """Append one first-push refresh decision per candidate. No future images are read."""
    if nospin:
        return prior.forecast(net['prior'], observed, commands, guides, mu, mass, impulse, layout,
                              history=history, details=details)
    if len(commands) != len(guides) or any(len(u) != len(g) or not 1 <= len(u) <= 4
                                           for u, g in zip(commands, guides)):
        raise ValueError('Expected one to four commands per path')
    if not len(commands):
        return []
    n, h = len(commands), max(map(len, commands))

    def pad(rows):
        if h == 1:
            return np.asarray(rows)
        return np.stack([np.asarray(r)[np.minimum(np.arange(h), len(r)-1)] for r in rows])

    props = np.tile([mu, mass, impulse], (n, 1))
    tiles = np.repeat(np.asarray(layout[0])[None], n, 0)
    s = signals(net['prior'], np.repeat(observed[None], n, 0), pad(commands), pad(guides),
                props, tiles, np.full(n, tiles.shape[1]))
    context = observe(*pack(history, observed), props[:1])
    o = {k: np.broadcast_to(v, (n, *v.shape[1:])) for k, v in context.items()}
    z = predict(net, s, o)
    if details is not None:
        details.extend(detail(z, i) for i in range(n))
    paths = s['paths']
    paths[:, :, 0, 3:] = z['quaternion']
    return [(paths[i, :k], s['delta'][i, :k]+z['shift'][i, :k], z['radius'][i, :k], z['prob'][i, :k])
            for i, k in enumerate(map(len, commands))]


def load(path=DIR/'weights.npz'):
    with np.load(path, allow_pickle=False) as z:
        if str(z['parent']) != digest(PARENT):
            raise ValueError('Changed V171 checkpoint')
        net = {k:z[k] for k in z.files if k != 'parent'}
    shapes = dict(scale=(WIDTH,), endpoint=(WIDTH,), rare=(WIDTH,), increment=(WIDTH,),
                  uniform_endpoint=(WIDTH,), uniform_increment=(WIDTH,), gain=(4, 3), uniform_gain=(4, 3))
    if (net.keys() != shapes.keys() or any(net[k].shape != v or not np.isfinite(net[k]).all()
            for k,v in shapes.items()) or net['scale'].min() <= 0.
            or any(net[k].min() < 0. or net[k].sum(axis=1).max() > 1. for k in ('gain', 'uniform_gain'))
            or np.any(net['uniform_gain'][:, 2])):
        raise ValueError('Malformed V175 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
