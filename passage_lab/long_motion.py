"""Exploratory check for a static-pose advantage in angular increment errors."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from horizon_lab.long_model import angles
from horizon_lab.long_train import increments
from implicit_lab.predict import inputs
from object_lab.diagnostics import paired
from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from refine_lab import long_score as v42
from .long_blind import KEY, archive
from .long_filter import verify
from .long_score import ARCHIVED, REFINE, hypotheses
from .long_train import SEEDS, checkpoints

CUT_DEG = 10.


def strata(truth, repeated):
    """Partition repeated-impact endpoints by the observed 100 ms rotation."""
    magnitude = torch.rad2deg(angles(truth[:, 1:], truth[:, :-1])).numpy()[..., 0]
    rapid = magnitude >= CUT_DEG
    return dict(rapid=rapid & repeated[:, 1:], slow=(~rapid) & repeated[:, 1:])


def pooled_history(rows):
    def values(label, field):
        return np.concatenate([rows[k]['per_world'][label][field] for k in ARCHIVED])
    for key in ARCHIVED:
        if rows[key]['seconds'] != 84 or rows[key]['bodies'] != 8:
            raise ValueError('Changed historical cohorts')
    fields = rows[KEY]['means']['stable']
    mean = {k: {m: float(values(k, m).mean()) for m in fields}
            for k in ('hold', 'v40_clip', 'hard', 'plain_stable', 'stable')}
    return dict(worlds=sum(rows[k]['worlds'] for k in ARCHIVED), keys=list(ARCHIVED), means=mean,
                v42_minus_stable={k: paired(values('hard', k), values('stable', k)) for k in fields})


@torch.no_grad()
def audit(root, publish=False):
    torch.set_num_threads(1)
    target = root/'motion.json'
    if publish and target.exists():
        raise FileExistsError(target)
    scores = read(root/'scores.json')['open_loop']
    heads, _ = archive(root)
    initial, command, _, _, latent = inputs(root, KEY)
    memory = v42.base_models(v42.OLD)['memory']
    hard = {k: m for k, m in v42.checkpoints(REFINE).items() if k.startswith('hard_')}
    routing = {k: m for k, m in checkpoints(root).items() if k.startswith('weighted_')}
    forecasts = hypotheses(heads, initial, command, latent, memory, {}, hard, routing, verify(root))
    with np.load(root/f'data/{KEY}.npz', allow_pickle=False) as d:
        truth = torch.tensor(d['state'][:, 12::12, :, 3:7], dtype=torch.float64)
        repeated = v42.repeated_bodies(d['pair'])
    masks = strata(truth, repeated)
    if not all(m.any((1, 2)).all() for m in masks.values()):
        raise ValueError('Missing stratum in an evaluation world')
    scores_by_seed = {}
    for label, q in forecasts:
        rotation = torch.tensor(q, dtype=torch.float64)
        error = torch.rad2deg(angles(increments(rotation), increments(truth))).numpy()[..., 0]
        score = {k: (error*m).sum((1, 2))/m.sum((1, 2)) for k, m in masks.items()}
        full = (error*repeated[:, 1:]).sum((1, 2))/repeated[:, 1:].sum((1, 2))
        compare(full.tolist(), scores[KEY]['per_world'][label]['repeat_increment_deg'], label)
        scores_by_seed[label] = score
    for label, seeds in [('hard', v42.SEEDS), ('weighted', SEEDS), ('stable', SEEDS)]:
        scores_by_seed[label] = v42.pooled(scores_by_seed, seeds, label)
    means = {label: {k: float(v.mean()) for k, v in scores_by_seed[label].items()}
             for label in ('hold', 'memory', 'hard', 'weighted', 'stable')}
    report = dict(exploratory=True, rapid_deg_per_100ms=CUT_DEG, scores=_digest(root/'scores.json'),
                  support={k: m.sum((1, 2)).tolist() for k, m in masks.items()}, means=means,
                  baseline_minus_stable={k: {m: paired(v, scores_by_seed['stable'][m])
                                             for m, v in scores_by_seed[k].items()}
                                         for k in ('hold', 'hard', 'weighted')},
                  history=pooled_history(scores))
    print(means, flush=True)
    if publish:
        save(target, report)
    else:
        compare(report, read(target), 'V46 angular speed audit')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    audit(args.root, args.publish)
