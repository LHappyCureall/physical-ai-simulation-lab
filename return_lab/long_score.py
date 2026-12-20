"""Paired SO(3) and angular momentum diagnostics for the V48 held-out worlds."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import angles, conjugate, logarithm, product
from horizon_lab.long_train import increments
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.protocol import SPLITS
from object_lab.score import save
from passage_lab import long_score as v46
from passage_lab.long_motion import strata
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from .long_blind import KEY, archive
from .long_memory import stabilize, verify
from .long_train import PRIOR, SCALE, SEEDS, augment, checkpoints, dataset, inertia, momentum

HISTORY = (v46.KEY, *v46.ARCHIVED)
LABELS = ('hold', 'after_one', 'v46', 'old_head', 'kinematic', 'reset', 'short', 'full')


def pack(q):
    return torch.as_tensor(q, dtype=torch.float64).transpose(1, 2).flatten(0, 1)


@torch.no_grad()
def hypotheses(heads, initial, force, z, tensor, memory, old, nets, calibration):
    """Only initial state, inferred parameters, control schedule and experts are inputs."""
    a, b = [heads[k] for k in ('v31', 'full')]
    w, t, n = a.shape[:3]
    x, base, gain = v42.observations(a, b, initial, z, force, 120, memory)
    spin = augment(x, a, b, initial, tensor.float())
    seconds, retention = calibration
    anchor = torch.as_tensor(initial[..., 3:7], dtype=torch.float64).reshape(w*n, 1, 4)
    yield 'hold', anchor.expand(-1, t, -1)
    for seed in v46.SEEDS:
        q = old[f'weighted_{seed}'](x, base, gain)[0]
        v = stabilize(q, spin, gain, 0., retention)
        yield f'v46_{seed}', v
        # Short visual resets can cut the trajectory before the one-second anchor.
        frozen = v if t <= 10 else torch.cat((v[:, :10], v[:, 9:10].expand(-1, t-10, -1)), 1)
        yield f'after_one_{seed}', frozen
        yield f'old_head_{seed}', stabilize(q, spin, gain, seconds, retention)
    for seed in SEEDS:
        model = nets[f'momentum_{seed}']
        q = model(spin, base, gain)[0]
        reset = model(spin, base, gain, reset=True)[0]
        control = nets[f'kinematic_{seed}'](spin, base, gain)[0]
        yield f'kinematic_{seed}', stabilize(control, spin, gain, seconds, retention)
        yield f'reset_{seed}', stabilize(reset, spin, gain, seconds, retention)
        yield f'short_{seed}', stabilize(q, spin, gain, 0., retention)
        yield f'full_{seed}', stabilize(q, spin, gain, seconds, retention)


def metrics(truth, repeated, tensor):
    """Set up evaluators for flattened [world * body, time, 4] trajectories."""
    w, t, n = repeated.shape
    fast = strata(truth, repeated)['rapid']
    y = pack(truth)
    target = momentum(y, tensor)
    dq = increments(y)

    def flatten(mask):
        return torch.from_numpy(mask.transpose(0, 2, 1).copy()).flatten(0, 1)

    mask, rapid = flatten(repeated), flatten(fast)
    if not fast.any((1, 2)).all():
        raise ValueError('At least one world has no rapid repeated-impact rotation')

    def avg(values, valid=None):
        grid = values.reshape(w, n, -1)
        if valid is None:
            return grid.mean((1, 2)).numpy()
        support = valid.reshape(w, n, -1)
        return ((grid*support).sum((1, 2))/support.sum((1, 2))).numpy()

    def measure(q):
        if q.shape != (w*n, t, 4) or not torch.isfinite(q).all():
            raise ValueError('Invalid forecast shape or value')
        q = q.double()
        np.testing.assert_allclose(q.norm(dim=-1).numpy(), 1., atol=2.e-5)
        deg = torch.rad2deg(logarithm(product(conjugate(y), q)).norm(dim=-1))
        inc = torch.rad2deg(angles(increments(q), dq)).squeeze(-1)
        spin = (momentum(q, tensor)-target).norm(dim=-1)/SCALE
        return dict(angle_deg=avg(deg), repeat_body_deg=avg(deg, mask),
                    final_six_deg=avg(deg[:, -60:]), increment_deg=avg(inc),
                    repeat_increment_deg=avg(inc, mask[:, 1:]), rapid_increment_deg=avg(inc, rapid),
                    momentum_mNms=avg(spin), repeat_momentum_mNms=avg(spin, mask[:, 1:]),
                    rapid_momentum_mNms=avg(spin, rapid))

    return measure, fast.sum((1, 2)).tolist()


def evaluate(root, key, nets):
    if key in (KEY, v46.KEY, v42.KEY):
        src, fn = {KEY: (root, archive), v46.KEY: (PRIOR, v46.archive),
                   v42.KEY: (v46.REFINE, v42.archive)}[key]
        heads, hashes = fn(src)
    else:
        src, heads, hashes = v42.experts(v42.HORIZON, key)
    initial, force, _, _, z = inputs(src, key)
    path = src/f'data/{key}.npz'
    with np.load(path, allow_pickle=False) as data:
        tensor = inertia(data['ids'], z)
        truth = torch.tensor(data['state'][:, 12::12, :, 3:7], dtype=torch.float64)
        repeated = v42.repeated_bodies(data['pair'])
    measure, quick = metrics(truth, repeated, tensor)
    rows = {name: measure(q) for name, q in hypotheses(heads, initial, force, z, tensor, *nets)}
    for name in LABELS[1:]:
        seeds = v46.SEEDS if name in ('after_one', 'v46', 'old_head') else SEEDS
        rows[name] = {m: np.mean([rows[f'{name}_{s}'][m] for s in seeds], axis=0)
                      for m in rows['hold']}
    if key != KEY:
        historical = read(PRIOR/'scores.json')['open_loop'][key]
        compare(_digest(path), historical['source'], 'earlier source')
        for label, previous in [('v46', 'stable'), ('hold', 'hold')]:
            for metric, values in historical['per_world'][previous].items():
                compare(rows[label][metric].tolist(), values, f'{key} {label} {metric}')
    means = {k: {m: float(v.mean()) for m, v in row.items()} for k, row in rows.items()}
    effects = {k: {m: paired(v, rows['full'][m]) for m, v in rows[k].items()} for k in LABELS[:-1]}
    for name in ('after_one', 'v46', 'full'):
        print(key, name, {k: round(v, 5) for k, v in means[name].items()}, flush=True)
    return dict(seed=SPLITS[key][-1], source=_digest(path), experts=hashes,
                worlds=len(initial), repeat_frames=repeated.sum((1, 2)).tolist(), rapid_frames=quick,
                means=means, baseline_minus_full=effects,
                per_world={k: {m: v.tolist() for m, v in row.items()} for k, row in rows.items()})


def pooled(rows):
    per_world = {k: {m: np.concatenate([rows[s]['per_world'][k][m] for s in HISTORY])
                     for m in rows[HISTORY[0]]['means'][k]} for k in LABELS}
    return dict(worlds=sum(rows[k]['worlds'] for k in HISTORY),
                means={k: {m: float(v.mean()) for m, v in row.items()} for k, row in per_world.items()},
                baseline_minus_full={k: {m: paired(v, per_world['full'][m]) for m, v in per_world[k].items()}
                                     for k in LABELS[:-1]})


def audit(root, publish=False, retrain=None):
    torch.set_num_threads(1)
    path = root/'scores.json'
    if publish and path.exists():
        raise FileExistsError(path)
    nets = (v42.base_models(v42.OLD)['memory'], v46.checkpoints(PRIOR),
            checkpoints(root, dataset(retrain) if retrain else None), verify(root))
    results = {k: evaluate(root, k, nets) for k in (KEY, *HISTORY)}
    report = dict(primary=KEY, historical=list(HISTORY), history=pooled(results), cohorts=results,
                  training=_digest(root/'training.json'), memory=_digest(root/'memory.json'),
                  v46=_digest(PRIOR/'scores.json'), draws=10000, seed=18117,
                  units='Angles in degrees, secant angular momentum in mN m s.')
    if publish:
        save(path, report)
    else:
        compare(report, read(path), 'V48 score audit')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--retrain', type=Path)
    args = cli.parse_args()
    audit(args.root, args.publish, args.retrain)
