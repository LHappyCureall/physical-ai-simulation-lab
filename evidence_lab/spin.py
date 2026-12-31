"""V163. Forecast severe turns and issue causal requests for extra visual feedback."""
from pathlib import Path

import numpy as np

from choice_lab import spin as prior
from choice_lab.spin import (PAST, TAIL, history_from, observe, pack, reversed_spin,
                             rotate, sigmoid, wrap, yaw)
from object_lab.observations import digest

DIR = Path(__file__).resolve().parents[1]/'reference/evidence/world'
PARENT = prior.DIR/'weights.npz'
EVENT, ANGLE = 19, 12


def signals(net, *args):
    return prior.signals(net['prior'], *args)


def features(s, o, p):
    """Use the issued prefix, one guide forecast and completed visual history."""
    course = yaw(p['quaternion'])
    step = wrap(np.diff(course, axis=1, prepend=s['initial139']))
    turn = wrap(course-s['initial139'])
    drift = wrap(s['guide139']-course)
    guided = wrap(np.diff(s['guide139'], axis=1, prepend=s['initial139']))
    mass, peaks = p['angular_mass'], p['angular_peak']
    signed = mass[..., 2]-mass[..., 0]
    expected = (mass*peaks).sum(-1)
    # Weight the most recent visual innovation twice as heavily as the previous one.
    weights = o['mask']*np.exp2(np.arange(o['mask'].shape[1]))
    history = (o['eye']*weights[..., None]).sum(1)/weights.sum(1, keepdims=True).clip(1.)
    old, slip, surprise = [np.broadcast_to(history[:, j:j+1], step.shape) for j in (0, 1, 3)]
    depth = np.broadcast_to(np.arange(step.shape[1]), step.shape)
    mu = np.broadcast_to(s['props'][:, :1], step.shape)
    # Separate an extreme physical turn or V159 miss from the original tail classifier.
    event = np.stack((abs(step), abs(turn), abs(drift), abs(guided), abs(step-guided),
                      abs(signed), abs(expected), mass[..., 1], p['reverse_prob'], p['prob'],
                      p['moment_spread_deg'], p['visual_spread'], p['radius'], p['high_prob'],
                      abs(old), abs(slip), abs(surprise), mu, depth), -1)
    angle = np.stack((step, turn, drift, wrap(guided-step), signed, expected, p['correction'],
                      old, slip, surprise, step*mu, turn*depth), -1)
    return event, angle


def residual(net, angle, risk):
    x = (angle/net['scale']).clip(-5., 5.)
    return (x@net['regular']+risk*(x@net['extreme'])).clip(-12., 12.)


def logits(net, event):
    x = ((event-net['center'])/net['span']).clip(-5., 5.)
    return x@net['hazard']+net['bias']


def score(net, event):
    return sigmoid(logits(net, event)+net['intercept'][:event.shape[1]])


def predict(net, s, o, parent=None):
    p = prior.predict(net['prior'], s, o) if parent is None else parent
    event, angle = features(s, o, p)
    risk = score(net, event)
    delta = np.radians(net['gain']*residual(net, angle, risk))
    return dict(p, parent=p, shift=p['shift']+delta, quaternion=rotate(p['quaternion'], delta),
                correction=delta, refresh_score=risk, refresh_requested=risk >= net['threshold'])


def detail(z, i):
    return dict(prior.detail(z, i), refresh_score=float(z['refresh_score'][i, 0]),
                refresh_requested=bool(z['refresh_requested'][i, 0]))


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
            raise ValueError('Changed V159 checkpoint')
        net = {k: z[k] for k in z.files if k != 'parent'}
    shapes = dict(center=(EVENT,), span=(EVENT,), hazard=(EVENT,), bias=(), intercept=(4,), scale=(ANGLE,),
                  regular=(ANGLE,), extreme=(ANGLE,), threshold=(), gain=())
    if (net.keys() != shapes.keys() or any(net[k].shape != v or not np.isfinite(net[k]).all()
            for k, v in shapes.items()) or min(net['scale'].min(), net['span'].min()) <= 0.
            or not 0. < net['threshold'] < 1. or not 0. <= net['gain'] <= 1.):
        raise ValueError('Malformed V163 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
