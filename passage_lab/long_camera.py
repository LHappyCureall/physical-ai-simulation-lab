"""V46 collision-weighted value of RGB-D feedback under the V44 camera budget."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch

from object_lab.score import save
from pose_lab.audit import compare, read
from recursive_lab.pack import _digest
from steer_lab import long_study as study
from .long_filter import filter_pose, verify
from .long_score import REFINE
from .long_train import checkpoints

REFERENCE = study.REFERENCE/'steer/long'
WEIGHTS = (0., 1., 3., 7.)


def fit(rows, extra):
    """Weighted benefit is learned on historical V42 errors. Only training masks enter."""
    if extra not in WEIGHTS or not rows or any(r['key'] not in study.TRAIN for r in rows):
        raise ValueError('Use the historical camera training cohorts only')
    data = []
    for row in rows:
        w = 1.+extra*row['repeated']
        data.append(dict(x=row['x'], enabled=row['enabled'], slow=w*row['slow'], fast=w*row['fast']))
    return study.fit(data)


def calibrate():
    heads = [m for k, m in study.checkpoints(REFINE).items() if k.startswith('hard_')]
    nets = study.base_models(study.OLD)['memory'], heads
    rows = [study.cohort(key, REFERENCE, nets) for key in study.TRAIN]
    compare(fit(rows, 0.), read(REFERENCE/'value.json')['model'], 'V44 training')
    cv = []
    for extra in WEIGHTS:
        scores = []
        for row in rows:
            fitted = fit([r for r in rows if r is not row], extra)
            rank = study.score(fitted, row['x'])
            schedule = study.assign(rank[None], row['enabled'])[0]
            active = np.repeat(schedule, 10, axis=1)[..., None]
            error = np.where(active, row['fast'], row['slow'])
            mask = row['repeated']
            repeated = (error*mask).sum((1, 2))/mask.sum((1, 2))
            scores.append(dict(key=row['key'], angle_deg=float(error.mean()),
                               repeat_body_deg=float(repeated.mean())))
        loss = np.mean([.5*(r['angle_deg']+r['repeat_body_deg']) for r in scores])
        cv.append(dict(extra=extra, objective=float(loss), folds=scores))
    choice = min(cv, key=lambda r: r['objective'])['extra']
    return dict(training=list(study.TRAIN), replay=list(study.TEST), extra=choice, cv=cv,
                fit=fit(rows, choice), v44=_digest(REFERENCE/'value.json'),
                sources={r['key']: r['source'] for r in rows})


def stabilized(x, pose, gain, *, head, retention):
    q, h = head(x, pose, gain)
    return filter_pose(q, x, gain, retention), h


def audit(root, publish=False):
    torch.set_num_threads(1)
    target = root/'camera.json'
    if publish and target.exists():
        raise FileExistsError(target)
    if set(study.TRAIN).intersection(study.TEST):
        raise ValueError('Overlapping camera splits')
    info = calibrate()
    retention = verify(root)
    heads = [partial(stabilized, head=m, retention=retention)
             for k, m in checkpoints(root).items() if k.startswith('weighted_')]
    nets = study.base_models(study.OLD)['memory'], heads
    v44 = read(REFERENCE/'value.json')['model']
    historical = read(REFERENCE/'evaluation.json')
    evaluations = {}
    for key in study.TEST:
        row = study.cohort(key, REFERENCE, nets)
        result = study.evaluate(row, info['fit'])
        control = study.evaluate(row, v44)['policies']['value']
        compare(control['selected_fast'], historical['cohorts'][key]['policies']['value']['selected_fast'],
                'V44 RGB-D selection')
        result['policies']['v44'] = control
        evaluations[key] = result
    report = dict(**info, stabilized=_digest(root/'filter.json'), cohorts=evaluations,
                  seed=study.RNG, random_schedules=study.SIMULATIONS,
                  summary=study.summary(evaluations), comparison=historical['summary'])
    print(info['extra'], report['summary'], flush=True)
    if publish:
        save(target, report)
    else:
        compare(report, read(target), 'V46 adaptive camera')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    audit(args.root, args.publish)
