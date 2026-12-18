"""Estimate observed states from causal RGB-D frames, then replay dynamics between updates."""
from pathlib import Path

import numpy as np

from impact_lab.rollout import error, rollout, weights
from .solver import solver
from .camera import observe


def models(root):
    contact = weights(root.parent/'impact/models/contact.npz')
    graph = weights(root/'models/graph.npz')
    return contact, {'independent': None, 'joint': solver(), 'gnn': solver(graph)}


def metrics(s, p, hz):
    d = error(s, p)
    return dict(path_mm=float(d.mean()), first_second_mm=float(d[:, :hz].mean()),
                final_mm=float(d[:, -1].mean()), world_mm=d.mean(1).round(6).tolist(),
                curve_mm=d.mean(0).round(6).tolist())


def measurements(observed, mask, reference):
    delta = np.linalg.norm((observed[mask]-reference[mask]).reshape(-1, 2, 2), axis=-1)*1000
    if not len(delta):
        raise ValueError('No complete RGB-D observations')
    return dict(valid=len(delta), total=mask.size, mean_xy_mm=float(delta[:, 0].mean()),
                max_xy_mm=float(delta[:, 0].max()), mean_speed_error_mm_s=float(delta[:, 1].mean()),
                worst_speed_error_mm_s=float(delta[:, 1].max()))


def arm_trial(path, base, methods):
    with np.load(path) as npz:
        z = dict(npz)
    ticks, hz = z['ticks'], int(z['hz'])
    obs, valid = observe(*(z[k] for k in ('rgb', 'depth', 'ticks', 'hz', 'K', 'T', 'center',
                                          'z', 'attrs', 'palette')))
    first = np.searchsorted(ticks, z['last_contact'], side='right')+2
    start = ticks[first]
    if not valid[first].all() or z['paddle'][start:].max() > 1e-7:
        raise ValueError('Need three post-push observations and no additional hand contact')
    s, a = z['state'][None, start:], z['attrs'][None]
    f = np.zeros((1, s.shape[1]-1, a.shape[1], 2))
    initial = obs[first:first+1]
    def run(method, updates=None):
        return rollout(initial, a, f, base, observations=updates, hz=hz, limit=z['limit'],
                       coupled=methods[method])
    p = {k: run(k) for k in methods}
    updates = {}
    for label, cadence in [('one_hz', 30), ('feedback', 3)]:
        frames = range(first+cadence, len(ticks)-1, cadence)
        # A missed observation skips the entire refresh, never fills from simulator truth.
        table = {int(ticks[k]-start): obs[k:k+1] for k in frames if valid[k].all()}
        p[label] = run('gnn', table)
        updates[label] = list(table)
    shared = ((z['contact'] > 1e-7).sum(-1) >= 2).any(-1)
    result = dict(start=int(start), end=int(ticks[-1]), hz=hz, frames=len(ticks),
                  shared_states=(np.where(shared)[0]+1).tolist(), updates=updates,
                  motion=measurements(obs, valid, z['state'][ticks]),
                  methods={k: metrics(s, q, hz) for k, q in p.items()})
    stride = hz//int(z['fps'])
    example = dict(truth=s[0, ::stride, :, :2], attrs=a[0], limit=z['limit'],
                   events=np.r_[False, shared[start:].reshape(-1, stride).any(-1)],
                   rgb=z['rgb'][first:], depth=z['depth'][first:], palette=z['palette'], valid=valid[first:])
    for k in ('independent', 'joint', 'gnn', 'feedback'):
        example[k] = p[k][0, ::stride, :, :2]
    return result, example


def atlas_trial(path, s, a, f, base, methods, source_hash):
    with np.load(path) as npz:
        z = dict(npz)
    hz = int(z['hz'])
    ticks = z['ticks']
    if str(z['source_sha256']) != source_hash or hz != 120:
        raise ValueError('Camera and state archives disagree')
    np.testing.assert_array_equal(ticks, (hz*np.arange(1, 12)[:, None]-[8, 4, 0]).ravel())
    n = len(z['rgb'])
    if n != 8:
        raise ValueError('Expected all eight worlds')
    s, a, f = s[:n], a[:n], f[:n]
    measured = [observe(z['rgb'][i], z['depth'][i], ticks, hz, z['K_tiles'][i], z['T'],
                        z['center'][i], z['z'], a[i], z['palette']) for i in range(n)]
    states = np.stack([x[0][2::3] for x in measured])
    valid = np.stack([x[1][2::3] for x in measured])
    refresh = ticks[2::3]
    out = dict(worlds=n, motion=measurements(states, valid, s[:, refresh]), methods={})
    for name in ('gnn', 'feedback'):
        forecasts = []
        for i in range(n):
            updates = {int(t): states[i:i+1, j] for j, t in enumerate(refresh) if valid[i, j].all()}
            pred = rollout(s[i:i+1, 0], a[i:i+1], f[i:i+1], base,
                           observations=updates if name == 'feedback' else None, coupled=methods['gnn'])
            forecasts.append(pred)
        out['methods'][name] = metrics(s, np.concatenate(forecasts), hz)
    return out
