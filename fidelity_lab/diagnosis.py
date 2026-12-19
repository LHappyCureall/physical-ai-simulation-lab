"""Separate terminal candidate coverage, ranking and execution misses.

Classifications use the mean-material trajectory for the final push. A
counterfactual is only a prediction. Only the executed command has a label.
"""
from collections import Counter
from pathlib import Path

import numpy as np

from pose_lab.audit import read
from .robot import MODES, MORE, SPLITS, FOLLOWUP, REFIT, FINAL


def classify(item, states, goal):
    drift = np.linalg.norm(states[:, 1:, :2]-states[0, 1:, :2], axis=-1).max(axis=1)
    miss = np.linalg.norm(states[-1, 0, :2]-goal)
    success = bool(drift.max() <= .020 and miss <= .010)
    result = dict(success=success, miss_mm=float(miss*1000), drift_mm=float(drift.max()*1000))
    if len(states) != 4 or len(item['plans']) != 3 or 'coupled' not in item['plans'][-1]:
        return dict(result, status='early_success' if success else 'early_stop')
    log = item['plans'][-1]['coupled']
    endpoint = np.asarray(log['paths'])[:, 0, -1]
    error = np.linalg.norm(endpoint[:, 0, :2]-goal, axis=1)
    neighbor = np.asarray(log['drift_m'])[:, 0]
    feasible = (error <= .010) & (neighbor <= .020)
    i = log['selected']
    if success:
        category = 'success'
    elif drift[:-1].max() > .020:
        category = 'prior_breach'
    elif not feasible.any():
        category = 'no_predicted_hit'
    elif not feasible[i]:
        category = 'ranked_elsewhere'
    else:
        category = 'execution_miss'
    return dict(result, status=category, candidates=len(error), predicted_hits=int(feasible.sum()),
                chosen_hit=bool(feasible[i]), chosen_miss_mm=float(1000*error[i]),
                chosen_drift_mm=float(1000*neighbor[i]))


def evaluate(root):
    stats = {}
    for name, modes, splits in [('robot', MODES, SPLITS), ('followup', MORE, FOLLOWUP),
                                ('refit', FINAL, REFIT)]:
        stats[name] = {}
        for mode in modes:
            trials = []
            for split in ('low', 'high'):
                for i in range(splits[split][1]):
                    src = Path(root)/name/split/f'{mode}-{i:03d}'
                    with np.load(src.with_suffix('.npz'), allow_pickle=False) as z:
                        result = classify(read(src.with_suffix('.json')), z['state'][z['ticks']], z['goal'])
                    trials.append(dict(split=split, case=i, **result))
            stats[name][mode] = dict(counts=dict(Counter(x['status'] for x in trials)), trials=trials)
    return stats
