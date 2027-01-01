"""V167. Retrieve earlier extreme contacts using only completed observations and planned motion."""
from pathlib import Path

import numpy as np

from evidence_lab import spin as prior
from evidence_lab.spin import (PAST, TAIL, history_from, observe, pack, reversed_spin,
                               rotate, wrap, yaw)
from object_lab.observations import digest
from pose_lab.geometry import CELL

DIR = Path(__file__).resolve().parents[1]/'reference/carry/world'
PARENT = prior.DIR/'weights.npz'
ODD, WIDTH = 10, 19
SIGN = np.where(np.arange(WIDTH) < ODD, -1., 1.)
CLIP = 18.


def signals(parent, *args):
    return prior.signals(parent['prior'], *args)


def key(s, o, p):
    """One prefix descriptor per predicted endpoint. Reflection reverses the first ten terms."""
    angle = yaw(p['quaternion'])
    step = wrap(np.diff(angle, axis=1, prepend=s['initial139']))
    total = wrap(angle-s['initial139'])
    guide = wrap(s['guide139']-angle)
    cmd = s['commands']
    push = cmd[..., 2:4]-cmd[..., :2]
    length = np.linalg.norm(push, axis=-1).clip(.001)
    axis = push/length[..., None]
    start = np.concatenate((s['obs'][:, None, 0, :2], s['paths'][:, :-1, 0, :2]), axis=1)
    arm = (cmd[..., :2]-start)/CELL
    lever = arm[..., 0]*axis[..., 1]-arm[..., 1]*axis[..., 0]
    progress = ((s['paths'][:, :, 0, :2]-start)*axis).sum(-1)/CELL
    # A hard turn early in the plan can dominate the final angular error.
    risk = p['refresh_score']
    w = risk**2
    def trace(v):
        return np.cumsum(w*v, axis=1)/np.cumsum(w, axis=1).clip(.1)

    # Include the visible response of completed contacts. Command padding and
    # future poses cannot influence an issued correction.
    eye = o['eye']
    valid = o['mask']*np.exp2(np.arange(eye.shape[1]))
    sample = (eye*valid[..., None]).sum(1)/valid.sum(1, keepdims=True).clip(1.)
    def scalar(v):
        return np.broadcast_to(v, step.shape)

    mu = scalar(s['props'][:, :1])
    old = scalar(sample[:, :1])
    surprise = scalar(sample[:, 3:4])
    return np.stack((step, total, guide, lever, trace(step), trace(guide),
                     np.sin(4.*angle), np.sin(4.*(angle-step)), old, surprise,
                     risk, np.maximum.accumulate(risk, axis=1), np.cos(4.*angle),
                     progress, length/CELL, p['reverse_prob'], p['visual_spread'],
                     mu, scalar(np.arange(step.shape[1]))), -1)


def retrieve(net, query):
    """Use all past events and controls, paired with their sign-reflected copies."""
    shape = query.shape[:-1]
    x = ((query-net['center'])/net['scale']).clip(-4., 4.).reshape(-1, WIDTH)
    bank = net['bank']
    def weight(q):
        squared = ((q*q).sum(-1, keepdims=True)+net['norm']-2.*(q@bank.T)).clip(0.)
        return np.exp((-squared/(2.*net['bandwidth']**2)).clip(-100.))

    left, right = weight(x), weight(x*SIGN)
    total = left+right
    mass = total@net['weight']
    support = mass/(mass+1.)
    event = net['event']
    risk = (total@(net['weight']*event))/mass
    signed = left-right
    values = net['weight']*net['residual']
    change = (signed@values)/(mass+1.)
    # A separate read from the event bank exposes its contribution to the
    # signed residual while retaining ordinary contacts as counterweight.
    extreme = (signed@(values*event))/(mass+1.)
    return {k:v.reshape(shape) for k, v in dict(memory_risk=risk, memory_support=support,
                                                base=change-extreme, extreme=extreme).items()}


def update(net, result, prior_score):
    risk = (prior_score+net['mix']*result['memory_support']*(result['memory_risk']-prior_score)).clip(0., 1.)
    # The first forecast starts at a fresh observation. Let the correction
    # grow with the length of the open loop, without seeing its final length.
    strength = (1.+np.arange(prior_score.shape[1]))/4.
    shift = (strength*(net['regular']*result['base']+net['rare']*result['extreme'])).clip(-CLIP, CLIP)
    return risk, shift


def predict(net, s, o, parent=None):
    p = prior.predict(net['prior'], s, o) if parent is None else parent
    result = retrieve(net, key(s, o, p))
    risk, shift = update(net, result, p['refresh_score'])
    delta = np.radians(shift)
    return dict(p, parent=p, shift=p['shift']+delta, quaternion=rotate(p['quaternion'], delta),
                correction=delta, refresh_score=risk, refresh_requested=risk >= net['threshold'],
                memory_risk=result['memory_risk'], memory_support=result['memory_support'])


def detail(z, i):
    return dict(prior.detail(z, i), memory_risk=float(z['memory_risk'][i, 0]),
                memory_support=float(z['memory_support'][i, 0]),
                memory_shift_deg=float(np.degrees(z['correction'][i, 0])))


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
            raise ValueError('Changed V163 checkpoint')
        net = {k:z[k] for k in z.files if k != 'parent'}
    n = len(net.get('bank', []))
    shapes = dict(center=(WIDTH,), scale=(WIDTH,), bank=(n, WIDTH), weight=(n,), norm=(n,),
                  event=(n,), residual=(n,), regular=(), rare=(), mix=(), bandwidth=(), threshold=())
    if (n == 0 or net.keys() != shapes.keys() or any(net[k].shape != v or not np.isfinite(net[k]).all()
            for k,v in shapes.items()) or net['scale'].min() <= 0. or net['weight'].min() <= 0.
            or np.any(net['center'][:ODD]) or not np.array_equal(np.unique(net['event']), [0, 1])
            or not np.allclose((net['bank']**2).sum(1), net['norm'], atol=1.e-10, rtol=0.)
            or abs(net['residual']).max() > CLIP or not .3 <= net['bandwidth'] <= 3.
            or not 0. < net['threshold'] < 1. or not 0. <= net['mix'] <= 1.
            or max(abs(net['regular']), abs(net['rare'])) > 3.):
        raise ValueError('Malformed V167 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
