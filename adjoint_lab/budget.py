"""Empirical V30 planner deadlines and within-search comparisons, using JSON only."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .robot import MODES, SPLITS


DEADLINES = (.5, 1., 2.)
TOL = 1.e-4  # Per command component, in metres or seconds, matching the arm audit.
METRICS = ('joint_mm', 'goal_mm', 'cvar_mm', 'slack_mm')


def _timing(values):
    ms = np.asarray(values, float)
    if not np.isfinite(ms).all() or (ms <= 0.).any():
        raise ValueError('Search times must be finite and positive')
    hits = {str(d): int((ms <= 1000*d).sum()) for d in DEADLINES}
    fractions = {k: n/len(ms) if len(ms) else None for k, n in hits.items()}
    p50, p95 = np.percentile(ms, [50., 95.]).tolist() if len(ms) else (None, None)
    return dict(searches=len(ms), p50_ms=p50, p95_ms=p95, hits=hits, fractions=fractions)


def _comparison(plan):
    """At the same observation, compare the base beam leader and final selection."""
    beam, opt = plan['coupled'], plan['optimization']
    n, idx, pick = opt['base_count'], opt['incumbent'], beam['selected']
    queues = np.asarray(beam['queues'], float)
    values = np.array([beam[k] for k in ('joint_m', 'target_m', 'cvar_m', 'slack_m')]).T
    if (values.shape != (len(queues), 4) or not np.isfinite(values).all() or (values < 0.).any()
            or queues.ndim != 3 or queues.shape[2] != 5 or not np.isfinite(queues).all()
            or beam['mode'] != 'joint' or any(type(i) is not int for i in (n, idx, pick))
            or not 1 <= n <= len(queues) or idx != values[:n, 0].argmin() or pick != values[:, 0].argmin()
            or opt['accepted'] is not (pick >= n) or len(opt['steps']) != len(queues)-n):
        raise ValueError('Inconsistent adjoint candidate selection')
    np.testing.assert_array_equal(queues[pick], plan['commands'])
    np.testing.assert_allclose(values[idx, 0]-values[pick, 0], opt['gain_m'], atol=1.e-10)
    np.testing.assert_allclose(np.maximum(values[:, 2]-.020, 0.), values[:, 3], atol=1.e-10)
    # Both forecasts include the planned continuation. Only the first action is issued.
    return dict(accepted=opt['accepted'], change=queues[pick, 0]-queues[idx, 0],
                forecast=values[[idx, pick]]*1000.)


def _describe(rows):
    forecasts = np.array([r['forecast'] for r in rows]).reshape(-1, 2, 4)
    change = np.abs(np.array([r['change'] for r in rows]).reshape(-1, 5))
    delta = forecasts[:, 0]-forecasts[:, 1]

    def mean(x):
        return float(np.mean(x)) if len(x) else None

    def summary(index):
        return {name: mean(forecasts[:, index, i]) for i, name in enumerate(METRICS)}

    return dict(searches=len(rows), accepted=sum(r['accepted'] for r in rows),
                changed_push=int((change > TOL).any(1).sum()),
                changed_endpoint=int((change[:, 2:4] > TOL).any(1).sum()),
                mean_end_xy_change_mm=mean(1000.*np.linalg.norm(change[:, 2:4], axis=1)),
                mean_gain_mm=mean(delta[:, 0]), incumbent=summary(0), selected=summary(1),
                higher_goal=int((delta[:, 1] < -1.e-8).sum()), lower_goal=int((delta[:, 1] > 1.e-8).sum()),
                higher_cvar=int((delta[:, 2] < -1.e-8).sum()), lower_cvar=int((delta[:, 2] > 1.e-8).sum()))


def _searches(log, mode):
    """Skip the common probe and any decision that did not run a search."""
    plans, actions = log['plans'], log['actions']
    if (len(plans) > 3 or log['status'] not in ('budget', 'lost pose', 'planner stop')
            or len(plans) != len(actions)+int(log['status'] == 'planner stop')
            or (log['status'] == 'budget' and len(actions) != 3)):
        raise ValueError('Invalid number of decisions or strokes')
    for k, plan in enumerate(plans):
        ran = 'coupled' in plan
        if (bool(plan['commands']) != (k < len(actions)) or ran != (0 < k < len(actions))
                or ('optimization' in plan) != (ran and mode == 'adjoint')):
            raise ValueError('Expected exactly one trace per post-probe search')
        if not ran:
            continue
        horizon = len(plan['commands'])
        ms = plan['planning_ms']
        if not 1 <= horizon <= 3-k or type(ms) not in (float, int):
            raise ValueError('Invalid prediction horizon or duration')
        np.testing.assert_array_equal(plan['commands'][0], actions[k])
        yield horizon, ms, plan


def evaluate(root):
    """Pool actual searches across both cohorts, including first calls after warmup."""
    timings = {m: [] for m in MODES}
    pairs = []
    for split in ('low', 'high'):
        for i in range(SPLITS[split][1]):
            for mode in MODES:
                path = Path(root)/'robot'/split/f'{mode}-{i:03d}.json'
                log = json.loads(path.read_text(encoding='utf8'))
                if (log['mode'], log['case'], log['split']) != (mode, i, split):
                    raise ValueError(f'Unexpected recording {path.name}')
                for h, ms, plan in _searches(log, mode):
                    timings[mode].append((h, ms))
                    if mode == 'adjoint':
                        pairs.append(_comparison(plan))
    data = dict(deadlines_s=list(DEADLINES),
                scope='Search wall time including synchronization, excluding setup, probes, stops and actuation',
                comparison='Predictions at the same observation. Only the selected first action was executed.',
                refinement=dict(all=_describe(pairs),
                                accepted_only=_describe([r for r in pairs if r['accepted']])))
    for mode, records in timings.items():
        data[mode] = dict(pooled=_timing([ms for _, ms in records]),
                          by_horizon={str(h): _timing([ms for k, ms in records if k == h]) for h in (1, 2)})
    return data


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    print(json.dumps(evaluate(cli.parse_args().root), indent=2, allow_nan=False))
