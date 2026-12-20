"""Replay V40 Franka failures for a compact command-aligned endpoint update."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from horizon_lab.robot import protocol
from horizon_lab.score_metrics import measurements
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab import residual
from . import correct

SOURCE = correct.DEFAULT.parents[2]/'horizon'
SEED, STEPS, BATCH = 41087, 3000, 64
PARTS = ('train', 'val', 'test')


def collect(source=SOURCE):
    hashes = read(source/'scores/sources.json') | read(source/'scores/reserve.json')['sources']
    data, index, layouts = [], [], set()
    for block in ('paired', 'holdout', 'reserve'):
        modes, _, make = protocol(block)
        for split in ('low', 'high'):
            for case, (reset, goal, _) in enumerate(make(split)):
                part = 2 if block == 'reserve' else int(block == 'holdout' and case >= 40)
                layout = len(layouts)
                layouts.add(tuple(np.r_[reset[:, :2].ravel(), goal]))
                if len(layouts) != layout+1:
                    raise ValueError('Repeated V40 reset')
                for mode in modes:
                    stem = Path(block)/split/f'{mode}-{case:03d}'
                    for ext in ('.npz', '.json'):
                        rel = stem.with_suffix(ext)
                        if digest(source/rel) != hashes[rel.as_posix()]:
                            raise ValueError('V40 data changed')
                    log = read(source/stem.with_suffix('.json'))
                    with np.load(source/stem.with_suffix('.npz'), allow_pickle=False) as z:
                        rec = {k:z[k] for k in ('state','contact','observed','ticks','goal','initial','actions')}
                    np.testing.assert_allclose(rec['initial'], reset, rtol=0., atol=1.e-7)
                    np.testing.assert_allclose(rec['goal'], goal, rtol=0., atol=1.e-7)
                    outcome, strokes = measurements(rec)
                    episode = len(index)
                    index.append(dict(stem=stem.as_posix(), part=PARTS[part], layout=layout,
                                      strokes=len(strokes), **outcome))
                    # A queue contributes only the first command actually executed.
                    for k in range(1, len(strokes)):
                        plan = log['plans'][k]
                        command = np.array(plan['commands'][0])
                        np.testing.assert_allclose(command, rec['actions'][k], rtol=0., atol=1.e-7)
                        data.append(dict(part=part, layout=layout, episode=episode, stroke=k,
                            failed=not outcome['success'], repeated=bool(strokes[k]['pair_contact']
                                and strokes[k-1]['pair_contact']), goal=goal, command=command,
                            start=rec['observed'][k], origin=rec['observed'][0],
                            prediction=np.asarray(plan['predicted'][0]),
                            target=rec['state'][rec['ticks'][k+1], 0, :7]))
    return {k:np.stack([a[k] for a in data]) for k in data[0]}, index


def take(data, part):
    return {k:a[data['part'] == part] for k,a in data.items()}


def inputs(z):
    return correct.features(z['start'], z['command'], z['prediction'])


def targets(z, u, v):
    q, actual = z['prediction'][:, 0], z['target']
    along, lateral = correct.project(actual[:, :2]-q[:, :2], u, v)
    yaw = residual.wrap(residual.yaw(actual)-residual.yaw(q))
    return np.stack((along, lateral, yaw), -1)/correct.SCALES


def weights(z, y, hard):
    if not np.all(z['part'] == 0):
        raise ValueError('Replay must use training actions only')
    # Keep difficult failures observable without letting a single outlier dominate.
    factor = 1.+.6*z['failed']+.5*z['repeated']+np.minimum(abs(y[:, 1])+abs(y[:, 2]), 2.)
    prob = factor if hard else np.ones(len(y))
    return prob/prob.sum()


def score_gate(model, val, features):
    f, activity, u, v = features
    y = targets(val, u, v)
    change = correct.local(model, f, activity)/correct.SCALES
    gates = np.arange(5)*.25
    err = np.abs(y-gates[:, None, None]*change)
    xy = np.mean(np.hypot(err[..., 0], err[..., 1])+.5*err[..., 1], 1)
    yaw = err[..., 2].mean(1)
    return float(xy.min()+yaw.min()), np.array([gates[xy.argmin()]]*2+[gates[yaw.argmin()]])


def fit(train, val, hard):
    import torch
    from torch import nn
    if not np.all(val['part'] == 1):
        raise ValueError('Expected validation actions')
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = nn.Sequential(nn.Linear(correct.INPUTS, correct.WIDTH), nn.Tanh(),
                        nn.Linear(correct.WIDTH, 3), nn.Tanh())
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.02)
    f, activity, u, v = inputs(train)
    y = targets(train, u, v)
    prob = weights(train, y, hard)
    f, activity, y = [torch.tensor(a, dtype=torch.float32) for a in (f, activity, y)]
    scale = torch.tensor([1., 1.5, 1.])
    validation = inputs(val)
    history, best = [], np.inf
    for step in range(1, STEPS+1):
        ids = rng.choice(len(f), BATCH, replace=True, p=prob)
        est = net(f[ids])*activity[ids]
        loss = nn.functional.smooth_l1_loss(est, y[ids], beta=.2, reduction='none')
        opt.zero_grad(set_to_none=True)
        (loss*scale).mean().backward()
        opt.step()
        if step % 100 == 0:
            model = {k: p.detach().numpy().T.astype(float)
                     for k,p in zip(('w','b','v','c'), net.parameters())}
            model['gate'] = np.ones(3)
            metric, gate = score_gate(model, val, validation)
            history.append(dict(step=step, score=metric, gate=gate.tolist()))
            if metric < best:
                best, selected, saved = metric, step, dict(model, gate=gate)
    return saved, dict(step=selected, failed_mass=float(prob@train['failed']),
                       repeated_mass=float(prob@train['repeated']), history=history)


def errors(z, model):
    target = z['target']
    before = z['prediction'][:, 0]
    if model is None:
        p = before
    else:
        delta = correct.update(model, z['start'], z['command'], z['prediction'])
        p = residual.apply(before, delta)
    # Cross-track axis is fixed by the first camera measurement and goal.
    axis = z['goal']-z['origin'][:, 0, :2]
    axis = axis/np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.e-9)
    distance = 1000*(p[:, :2]-target[:, :2])
    cross = distance[:, 1]*axis[:, 0]-distance[:, 0]*axis[:, 1]
    a, b = p[:, 3:], target[:, 3:]
    cos = np.sum(a*b, 1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
    angle = np.rad2deg(2*np.arccos(np.clip(abs(cos), 0., 1.)))
    return dict(xy_mm=np.linalg.norm(distance, axis=1), lateral_mm=abs(cross), so3_deg=angle)


def report(z, models):
    result = {'actions': len(z['part']), 'layouts': len(np.unique(z['layout']))}
    for name, m in models.items():
        err = errors(z, m)
        result[name] = {group:dict(n=int(mask.sum()), **{k:float(a[mask].mean()) if mask.any()
                        else None for k,a in err.items()})
                        for group,mask in [('all', np.ones(len(z['part']), bool)),
                                           ('failed', z['failed']), ('repeated', z['repeated'])]}
    return result


def run(path, publish=False, retrain=False):
    if publish:
        path.mkdir(parents=True, exist_ok=False)
    data, index = collect()
    if publish:
        save(path/'episodes.json', index)
        np.savez_compressed(path/'replay.npz', **data)
    else:
        compare(index, read(path/'episodes.json'), 'episodes')
        with np.load(path/'replay.npz') as archive:
            for k, a in data.items():
                np.testing.assert_array_equal(archive[k], a)
    train, val, test = [take(data, i) for i in range(3)]
    models = dict(raw=None)
    for name in ('uniform', 'weights'):
        file, history = path/(name+'.npz'), path/(name+'.json')
        if retrain or publish:
            model, trace = fit(train, val, name == 'weights')
            if publish:
                save(history, trace)
                np.savez_compressed(file, **model)
            else:
                compare(trace, read(history), name)
                for k,a in correct.load(file).items():
                    np.testing.assert_allclose(model[k], a, rtol=1.e-6, atol=1.e-7)
        models[name] = correct.load(file)
    scores = {k:report(z, models) for k,z in zip(PARTS, (train,val,test))}
    if publish:
        save(path/'scores.json', scores)
    else:
        compare(scores, read(path/'scores.json'), 'scores')
    return scores['test']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--retrain', action='store_true')
    options = cli.parse_args()
    print(run(options.path, options.publish, options.retrain))
