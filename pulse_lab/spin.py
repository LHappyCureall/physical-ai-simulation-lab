"""V171. Estimate yaw locking and trigger cameras from pre-contact evidence."""
from pathlib import Path

import numpy as np

from carry_lab import spin as prior
from carry_lab.spin import (PAST, TAIL, history_from, observe, pack, reversed_spin,
                            rotate, wrap, yaw)
from object_lab.observations import digest
from pose_lab.geometry import CELL, PADDLE
from repeat_lab.spin import cross, dot

DIR = Path(__file__).resolve().parents[1]/'reference/pulse/world'
PARENT = prior.DIR/'weights.npz'
WIDTH = 24
LIMIT = 20.


def signals(parent, *args):
    return prior.signals(parent['prior'], *args)


def features(s, o, p):
    """Signed tile-support and turning cues. Each term uses its own prefix only."""
    theta = yaw(p['quaternion'])
    before = np.concatenate((s['initial139'], theta[:, :-1]), axis=1)
    turn = wrap(theta-before)
    cmd = s['commands']
    ray = cmd[..., 2:4]-cmd[..., :2]
    direction = ray/np.linalg.norm(ray, axis=-1, keepdims=True).clip(.001)
    position = np.concatenate((s['obs'][:, None, 0, :2], s['paths'][:, :-1, 0, :2]), 1)
    forward = dot(direction, s['paths'][:, :, 0, :2]-position)/CELL
    lever = cross(direction, position-cmd[..., :2])/CELL
    # Smoothly locate the first exposed tiles and the transverse contact torque.
    relative = before-np.arctan2(direction[..., 1], direction[..., 0])
    c, t = np.cos(relative)[..., None], np.sin(relative)[..., None]
    u, v = np.moveaxis(s['tiles'][:, None]/CELL, -1, 0)
    along = c*u-t*v
    side = t*u+c*v
    width = (abs(direction)@np.array(PADDLE[1::-1]))/(2.*CELL)
    edge = abs(side+lever[..., None])-.5*(abs(c)+abs(t))-width[..., None]
    valid = np.arange(side.shape[-1]) < s['count'][:, None, None]
    distance = along+2.*edge.clip(0.)
    votes = np.exp((-7.*distance).clip(-40., 40.))*valid
    votes /= votes.sum(-1, keepdims=True).clip(1.e-16)
    torque = -(votes*side).sum(-1)
    loading = np.minimum(abs(forward), 2.)
    # Voxel faces align at quarter turns. Diagonal supports add an eighth turn.
    lock, diagonal = np.sin(4.*theta), np.sin(8.*theta)
    prior_turn = wrap(s['guide139']-theta)
    risk = p['refresh_score']
    peak = np.maximum.accumulate(risk, axis=1)
    def accumulated(x):
        return np.cumsum(x, axis=1)
    def broadcast(x):
        return np.broadcast_to(x, turn.shape)
    eye = o['eye']
    w = o['mask']*np.exp2(np.arange(eye.shape[1]))
    hist = (w[..., None]*eye).sum(1)/w.sum(1, keepdims=True).clip(1.)
    old, slip, surprise, peer = [broadcast(hist[:, j:j+1]) for j in (0, 1, 3, 4)]
    innovation = broadcast(hist[:, 10:11])
    mu = broadcast(s['props'][:, :1])
    net_turn = wrap(theta-s['initial139'])
    trace = accumulated(turn*risk)
    x = np.stack((turn, net_turn, prior_turn, torque*loading, lever*loading,
                  accumulated(torque*loading), accumulated(lever*loading), trace,
                  old, slip, surprise, peer, lock, diagonal, np.sin(4.*before),
                  np.sin(4.*relative), lock*loading, lock*peak, diagonal*peak,
                  net_turn*mu, turn*(mu-.35), p['correction'], p['shift'],
                  trace*innovation), -1)
    # A surprising previous contact, an unstable future orientation, or a
    # concentrated tile load increases the expected cost of a missed event.
    urgency = (.35*np.tanh(innovation/.30)+.2*np.tanh(abs(peer)/.2)
               +.2*np.tanh(abs(torque)*loading)+.25*np.tanh(p['visual_spread']/4.))
    return x, urgency, peak


def trigger(net, urgency):
    """Lower the calibrated threshold on high-consequence contacts only."""
    return (net['threshold']+net['slope']*(net['center']-urgency)).clip(.05, .95)


def correction(net, x, peak):
    z = (x/net['scale']).clip(-5., 5.)
    regular = z@net['regular']
    extreme = peak*(z@net['rare'])
    angular = regular+extreme
    # Select one shrinkage per forecast depth, independent of the queue length.
    return (angular*net['gain'][:x.shape[1]]).clip(-LIMIT, LIMIT)


def update(net, data):
    x, urgency, peak = data
    return correction(net, x, peak), trigger(net, urgency)


def predict(net, s, o, parent=None):
    p = prior.predict(net['prior'], s, o) if parent is None else parent
    delta, threshold = update(net, features(s, o, p))
    delta = np.radians(delta)
    return dict(p, parent=p, shift=p['shift']+delta, quaternion=rotate(p['quaternion'], delta),
                correction=delta, refresh_requested=p['refresh_score'] >= threshold,
                trigger_threshold=threshold)


def detail(z, i):
    return dict(prior.detail(z, i), trigger_threshold=float(z['trigger_threshold'][i, 0]))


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
            raise ValueError('Changed V167 checkpoint')
        net = {k:z[k] for k in z.files if k != 'parent'}
    shapes = dict(scale=(WIDTH,), regular=(WIDTH,), rare=(WIDTH,), gain=(4,),
                  threshold=(), center=(), slope=())
    if (net.keys() != shapes.keys() or any(net[k].shape != v or not np.isfinite(net[k]).all()
            for k,v in shapes.items()) or net['scale'].min() <= 0.
            or not 0. < net['threshold'] < 1. or not 0. <= net['center'] <= 1.
            or not 0. < net['slope'] <= 1. or not 0. <= net['gain'].min() <= net['gain'].max() <= 2.):
        raise ValueError('Malformed V171 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
