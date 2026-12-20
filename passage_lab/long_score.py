"""V46 paired open-loop SO(3) evaluation on fresh and historical cohorts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from fidelity_lab.score import average
from horizon_lab.long_gate import gate
from horizon_lab.long_model import angles, preprocess
from horizon_lab.long_train import increments
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.protocol import SPLITS
from object_lab.score import save
from pose_lab.audit import compare, read
from pose_lab.score import distance
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from sequence_lab.long_cache import EXPERTS, REFERENCE
from .long_blind import KEY, archive
from .long_filter import filter_pose, verify
from .long_train import SEEDS, checkpoints, dataset

REFINE = REFERENCE/'refine/long'
ARCHIVED = (v42.KEY, *[k for k in v42.KEYS if SPLITS[k][2] == 84])
GROUPS = dict(v40_clip=v42.PRIOR_SEEDS, hard=v42.SEEDS, plain=SEEDS, weighted=SEEDS,
              stable=SEEDS, plain_stable=SEEDS)


@torch.no_grad()
def hypotheses(heads, initial, force, z, memory, graphs, hard, routing, retention):
    """Read out rotations. No SAT translation repair is needed for SO(3) scores."""
    a, b = [heads[name] for name in EXPERTS]
    w, t, n = a.shape[:3]
    x, base, gain = v42.observations(a, b, initial, z, force, 120, memory)

    def restore(q):
        return q.numpy().reshape(w, n, t, 4).transpose(0, 2, 1, 3).astype('d')

    yield 'hold', np.broadcast_to(initial[:, None, :, 3:7], (w, t, n, 4))
    yield 'memory', restore(base[..., 3:])
    if graphs:
        mid = average([a, b])[..., 3:]
        features, midpoint = preprocess(a, b, initial[..., :7], z, force, 120)
        for seed, graph in graphs.items():
            proposed = restore(graph(features, midpoint)[0])
            yield f'v40_clip_{seed}', gate(a[..., 3:], b[..., 3:], mid, proposed)[0]
    for key, model in hard.items():
        yield key, restore(model(x, base, gain)[0])
    for key, model in routing.items():
        q = model(x, base, gain)[0]
        yield key, restore(q)
        label = key.replace('weighted_', 'stable_').replace('plain_', 'plain_stable_')
        yield label, restore(filter_pose(q, x, gain, retention))


def measure(q, truth, mask):
    if (q.shape != truth[..., 3:].shape or not np.isfinite(q).all()
            or q.shape[:-1] != mask.shape or mask.dtype != bool):
        raise ValueError('Invalid orientation trajectory')
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., atol=2.e-5)
    pose = np.concatenate((np.zeros_like(truth[..., :3]), q), axis=-1)
    deg = distance(pose, truth)[1]
    predicted, actual = [torch.tensor(x, dtype=torch.float64) for x in (q, truth[..., 3:])]
    change = torch.rad2deg(angles(increments(predicted), increments(actual))).numpy()[..., 0]
    if not mask[:, 1:].any((1, 2)).all():
        raise ValueError('No repeated contact coverage for at least one world')

    def conditional(x, support):
        return (x*support).sum((1, 2))/support.sum((1, 2))

    return dict(angle_deg=deg.mean((1, 2)), final_six_deg=deg[:, -60:].mean((1, 2)),
                increment_deg=change.mean((1, 2)), repeat_body_deg=conditional(deg, mask),
                repeat_increment_deg=conditional(change, mask[:, 1:]))


def evaluate(root, key, nets):
    if key in (KEY, v42.KEY):
        src = root if key == KEY else REFINE
        heads, hashes = (archive if key == KEY else v42.archive)(src)
    else:
        src, heads, hashes = v42.experts(v42.HORIZON, key)
    initial, force, _, _, z = inputs(src, key)
    path = src/f'data/{key}.npz'
    with np.load(path, allow_pickle=False) as d:
        truth = d['state'][:, 12::12, :, :7]
        mask = v42.repeated_bodies(d['pair'])
    rows = {label: measure(q, truth, mask)
            for label, q in hypotheses(heads, initial, force, z, *nets)}
    for mode, seeds in GROUPS.items():
        rows[mode] = v42.pooled(rows, seeds, mode)
    means = {k: {field: float(v.mean()) for field, v in row.items()} for k, row in rows.items()}
    if key != KEY:
        prior = read(REFINE/'scores.json')['open_loop'][key]
        compare(_digest(path), prior['source'], 'historical simulation')
        for name in ('memory', 'v40_clip', 'hard'):
            for metric in ('angle_deg', 'final_six_deg', 'increment_deg', 'repeat_body_deg'):
                compare(means[name][metric], prior['means'][name][metric], name)
    effects = {}
    for mode in ('memory', 'v40_clip', 'hard', 'plain', 'weighted', 'plain_stable'):
        effects[mode] = {k: paired(v, rows['stable'][k]) for k, v in rows[mode].items()}
    for name in ('v40_clip', 'hard', 'weighted', 'plain_stable', 'stable'):
        print(key, name, {k: round(v, 4) for k, v in means[name].items()}, flush=True)
    return dict(seed=SPLITS[key][-1], worlds=len(initial), bodies=truth.shape[2], seconds=84,
                source=_digest(path), experts=hashes, repeat_frames=mask.sum((1, 2)).tolist(),
                means=means, baseline_minus_stable=effects,
                per_world={k: {m: v.tolist() for m, v in row.items()} for k, row in rows.items()})


def audit(root, *, publish=False, retrain=None):
    torch.set_num_threads(1)
    target = root/'scores.json'
    if publish and target.exists():
        raise FileExistsError(target)
    nets = (v42.base_models(v42.OLD)['memory'],
            {s: v42.prior_models(v42.HORIZON, s)['graph'] for s in v42.PRIOR_SEEDS},
            {k: m for k, m in v42.checkpoints(REFINE).items() if k.startswith('hard_')},
            checkpoints(root, dataset(retrain) if retrain else None), verify(root))
    result = dict(primary=KEY, historical=list(ARCHIVED),
                  protocol='Average error by seed per world. Baseline minus stabilized weighted. '
                           '10000 paired bootstrap draws of worlds, seed 18117. Percentile 95% intervals.',
                  training=_digest(root/'training.json'), calibration=_digest(root/'filter.json'),
                  v42=_digest(REFINE/'training.json'),
                  v40={s: _digest(v42.HORIZON/s/'training.json') for s in v42.PRIOR_SEEDS},
                  open_loop={k: evaluate(root, k, nets) for k in (KEY, *ARCHIVED)})
    if publish:
        save(target, result)
    else:
        compare(result, read(target), 'V46 long prediction')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--retrain', type=Path)
    args = parser.parse_args()
    audit(args.root, publish=args.publish, retrain=args.retrain)
