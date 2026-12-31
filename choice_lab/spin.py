"""V159. Recurrent angular corrections from visual innovations and contact geometry."""
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from pose_lab.geometry import CELL, PADDLE
from repeat_lab.spin import cross, dot
from steady_lab import spin as prior
from steady_lab.spin import (PAST, TAIL, history_from, logit, pack, reversed_spin,
                             rotate, sigmoid, wrap, yaw)

DIR = Path(__file__).resolve().parents[1]/'reference/choice/world'
PARENT = prior.DIR/'weights.npz'
MEMBERS, WIDTH, OUTPUT = 3, 40, 5
NS, NX, ODD_S, ODD_X = 16, 44, 6, 18


def signals(net, *args):
    return prior.signals(net['prior'], *args)


def observe(past, moves, seen, impulses, completed, props):
    """Read measured response to earlier pushes only, in each paddle frame."""
    o = prior.observe(past, moves, seen, impulses, completed, props)
    travel = moves[..., 2:4] - moves[..., :2]
    axis = travel/np.linalg.norm(travel, axis=-1, keepdims=True).clip(.001)
    dx = (seen[:, :, 0, :2] - past[:, :, 0, :2])/CELL
    turn = o['odd'][..., 0]
    reach, slip = dot(axis, dx), cross(axis, dx)
    lever = o['odd'][..., 5]/(20.*CELL)
    # Regularized planar response. Slip and transfer to a second body can
    # change the sign of the turn, so keep the signed innovation.
    expected = np.arctan2(lever*reach, 2.+lever**2)
    innovation = wrap(turn-expected)
    peer = o['odd'][..., 4]
    o['eye'] = np.stack((turn, slip, lever, innovation, peer, expected,
                         abs(turn), abs(slip), reach, abs(lever), abs(innovation), abs(peer),
                         o['even'][..., 4], np.log1p(impulses.clip(0.)*5.),
                         turn*expected, innovation*lever), -1).clip(-5., 5.)
    return o


def features(s, p):
    """Contact and rotation evidence in the predicted local frame of each push."""
    cmd = s['commands']
    movement = cmd[..., 2:4]-cmd[..., :2]
    distance = np.linalg.norm(movement, axis=-1).clip(.001)
    axis = movement/distance[..., None]
    start = np.concatenate((s['obs'][:, None, :, :2], s['paths'][:, :-1, :, :2]), 1)
    dx = (s['paths'][:, :, 0, :2]-start[:, :, 0])/CELL
    arm = (cmd[..., :2]-start[:, :, 0])/CELL
    lever, approach = cross(arm, axis), -dot(axis, arm)
    advance, slip = dot(axis, dx), cross(axis, dx)
    late = (cmd[..., 2:4]-s['paths'][:, :, 0, :2])/CELL
    peer = (start[:, :, 1:]-start[:, :, :1])/CELL
    nearest = np.take_along_axis(peer, np.linalg.norm(peer, axis=-1).argmin(-1)[..., None, None],
                                 axis=2)[:, :, 0]
    yaw_path = yaw(p['quaternion'])
    step = wrap(np.diff(yaw_path, axis=1, prepend=s['initial139']))
    physical = np.arctan2(lever*advance, 2.+lever**2)
    before = yaw_path-step
    relative = before-np.arctan2(axis[..., 1], axis[..., 0])
    # The work done by a broad tool depends on which tile is encountered first.
    c, t = np.cos(relative), np.sin(relative)
    a, b = (s['tiles'][:, None, :, k]/CELL for k in (0, 1))
    along = c[..., None]*a-t[..., None]*b
    across = t[..., None]*a+c[..., None]*b
    gap = abs(across+lever[..., None])-(abs(axis)@np.array(PADDLE[1::-1])/(2*CELL))[..., None]
    eligible = np.arange(across.shape[2]) < s['count'][:, None, None]
    impact = along + gap.clip(0.)*2.
    strength = eligible*np.exp((-5.*impact).clip(-25., 25.))
    strength /= strength.sum(-1, keepdims=True).clip(1.e-14)
    center = (strength*across).sum(-1)
    front = (strength*along).sum(-1)
    variance = (strength*(across-center[..., None])**2).sum(-1)
    inertia = np.broadcast_to(s['inertia'], step.shape)
    friction = np.broadcast_to(s['props'][:, :1], step.shape)
    delta = wrap(yaw_path-s['initial139'])
    return np.stack((lever, slip, step, delta, physical, physical-step, step*p['reverse_prob'],
                     cross(late, axis), cross(axis, nearest), center, center*advance,
                     np.sin(4.*before), np.sin(4.*relative), p['correction'], p['recoil_deg']/20.,
                     wrap(s['guide139']-yaw_path), lever*advance, np.cumsum(physical, axis=1),
                     abs(lever), approach, advance, abs(slip), abs(step), abs(delta), abs(physical),
                     distance/CELL, dot(late, axis), dot(axis, nearest), abs(cross(axis, nearest)),
                     abs(center), front, variance, np.cos(4.*before), np.cos(4.*relative), inertia*2000.,
                     friction, p['prob']*5., p['radius']/30., p['reverse_prob'], p['moment_spread_deg']/25.,
                     p['angular_mass'][..., 1], p['switch_prob'], np.cumsum(abs(step), axis=1),
                     abs(step-physical)), -1).clip(-6., 6.)


def scale(x, mu, sd, sign):
    v = ((x-mu)/sd).clip(-4., 4.)
    return np.concatenate((v, v*sign), axis=0)


def latent(net, x, eye, valid):
    """Apply gated visual corrections, then forecast with no further images."""
    xx = scale(x, net['x_mu'], net['x_sd'], net['x_sign'])
    yy = scale(eye, net['eye_mu'], net['eye_sd'], net['eye_sign'])
    inp = xx[None]@net['action'][:, None]+net['bias']
    proposal, logits = np.split(yy[None]@net['sensor'][:, None]+net['sensor_bias'], 2, axis=-1)
    gate = sigmoid(logits)*np.tile(valid, (2, 1))[None, ..., None]
    state = np.zeros_like(inp[:, :, 0])
    for k in range(valid.shape[1]):
        candidate = np.tanh(proposal[:, :, k]+state@net['filter'])
        state += gate[:, :, k]*(candidate-state)
    out = []
    for k in range(x.shape[1]):
        state = np.tanh(inp[:, :, k]+state@net['memory'])
        out.append(state@net['readout']+net['offset'])
    positive, negative = np.split(np.stack(out, 2), 2, axis=1)
    return .5*(positive+negative*np.array([-1., -1., 1., 1., 1.]))


def heads(z):
    course = 12.*np.tanh(z[..., 0])+np.cumsum(20.*np.tanh(z[..., 1]), axis=2)
    return course.clip(-65., 65.), z[..., 2:].mean(0)


def guide_change(s, p):
    """Limit trust in accumulated learned shifts at longer horizons."""
    err = wrap(s['guide139']-yaw(p['quaternion']))
    depth = np.arange(err.shape[1])/3.
    return depth**2*err.clip(-np.radians(8.), np.radians(8.))


def exposure(p, spread, change):
    """A disagreement signal is available on every candidate before contact."""
    return np.log1p(np.stack((spread/5., abs(change)/10., p['moment_spread_deg']/15.,
                              p['radius']/30.), -1))


def predict(net, s, o, parent=None):
    p = prior.predict(net['prior'], s, o) if parent is None else parent
    raw = latent(net, features(s, p), o['eye'], o['mask'])
    proposals, events = heads(raw)
    n = proposals.shape[-1]
    spread = proposals.std(0)
    # Shrink unstable corrections before applying a validation-selected gain.
    change = proposals.mean(0)/(1.+(spread/10.)**2)
    delta = np.radians(change*net['gain'])+net['restore']*guide_change(s, p)
    anchor = np.stack((p['reverse_prob'], p['prob'], p['switch_prob']), -1)
    logits = logit(anchor)
    scores = logits+net['mix']*(events-logits)+net['intercept'][:n]
    confidence = exposure(p, spread, proposals.mean(0))-net['risk_center'][:n]
    scores[..., 1] += (confidence@net['risk']).clip(-1., 1.)
    calibrated = sigmoid(scores)
    calibrated[:, 0, 2] = 0.
    radius = np.hypot(p['radius'], net['gain']*spread)*net['width'][:n]
    return dict(p, parent=p, shift=p['shift']+delta, quaternion=rotate(p['quaternion'], delta),
                correction=delta, radius=np.minimum(radius, 180.), visual_spread=spread,
                reverse_prob=calibrated[..., 0], prob=calibrated[..., 1], switch_prob=calibrated[..., 2])


def detail(z, i):
    return dict(prior.detail(z, i), visual_spread_deg=float(z['visual_spread'][i, 0]))


def forecast(net, observed, commands, guides, mu, mass, impulse, layout, history=None, *,
             details=None, nospin=False):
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
            raise ValueError('Changed V155 checkpoint')
        net = {k: z[k] for k in z.files if k != 'parent'}
    w, m = WIDTH, MEMBERS
    shapes = dict(action=(m, NX, w), memory=(m, w, w), readout=(m, w, OUTPUT),
                  bias=(m, 1, 1, w), offset=(m, 1, OUTPUT), sensor=(m, NS, 2*w),
                  sensor_bias=(m, 1, 1, 2*w), filter=(m, w, w),
                  gain=(), restore=(), mix=(3,), intercept=(4, 3), width=(4,), risk_center=(4, 4), risk=(4,))
    for name, size, odd in [('x', NX, ODD_X), ('eye', NS, ODD_S)]:
        for key in ('mu', 'sd', 'sign'):
            shapes[name+'_'+key] = (size,)
        if (name+'_sign' not in net or
                not np.array_equal(net[name+'_sign'], np.where(np.arange(size)<odd, -1., 1.))):
            raise ValueError('Malformed reflection convention')
    if (shapes.keys() != net.keys() or any(net[k].shape != v or not np.isfinite(net[k]).all()
            for k, v in shapes.items()) or any(net[k].min() <= 0. for k in ('x_sd','eye_sd','width'))
            or any(not 0 <= net[k].min() <= net[k].max() <= 1. for k in ('mix','gain','restore'))):
        raise ValueError('Malformed V159 checkpoint')
    net['prior'] = prior.load(PARENT)
    return net
