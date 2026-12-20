"""Audit V48 placement, late reachability and online search deadlines."""
from itertools import combinations

import numpy as np

from passage_lab import score as previous
from pose_lab.arm_score import BOOTSTRAP, SEED
from refine_lab.score import _mean
from refine_lab.score_metrics import indices
from . import robot, servo

CHECKPOINTS = (3, 4)
DEADLINE = 120.


def independence():
    return previous.independence(('v48', robot, robot.BLOCKS))


def _intervention(h, mode, friction):
    """All finalists, including rejected branches, must obey the ablation."""
    if mode == 'v46':
        if any(key in h for key in ('adapt', 'back_enabled', 'branch_enabled')):
            raise ValueError('Frozen V46 received V48 options')
        return
    if (h['back_enabled'] is not (mode != 'noback') or
            h['branch_enabled'] is not (mode != 'nobranch')):
        raise ValueError('Ablation flags differ from controller')
    expected = 0. if mode == 'noadapt' else np.clip((friction-.28)/.15, 0., 1.)
    if (not np.isfinite(friction) or not 0. <= h['adapt'] <= 1.
            or not np.isclose(h['adapt'], expected, atol=1.e-7, rtol=0.)
            or (mode == 'noadapt' and h['adapt'] != 0.)):
        raise ValueError('Invalid adaptation')
    for f in h['finalists']:
        if (not np.isfinite(f['backward_mm']) or f['backward_mm'] < 0.
                or (mode == 'noback' and f['backward_mm'] != 0.)
                or f['detour_bonus_mm'] != 0.):
            raise ValueError('Invalid branch or backward cost')


def _checkpoint(row, plans, centers, goal, k):
    """Use a settled hold after stopping. Distinguish it from an executed stroke."""
    n = len(row['strokes'])
    if len(centers) != n+1:
        raise ValueError('Missing settled state')
    axis = goal-centers[0]
    axis /= np.linalg.norm(axis)
    error = 1000.*(centers[min(n, k)]-goal)
    longitudinal = float(error@axis)
    miss = float(np.linalg.norm(error))
    peak = row['strokes'][min(n, k)-1]['cumulative_peak_mm'] if n else row['peak_mm']
    item = dict(executed=n >= k, miss_mm=miss, longitudinal_mm=longitudinal,
                shortfall_mm=max(0., -longitudinal), short_over_10=longitudinal < -10.,
                breach=peak > 20., passed=miss <= 10. and peak <= 20.,
                searched=False, best_queue_mm=None, selected_queue_mm=None, q=None)
    # The planner at index k has received the measurement after stroke k.
    if k < len(plans) and 'horizon' in plans[k]:
        h = plans[k]['horizon']
        finals = h['finalists']
        def distance(f):
            return float(1000.*np.linalg.norm(np.asarray(f['path'][-1][0][:2])-goal))
        item.update(searched=True, best_queue_mm=min((distance(f) for f in finals if f['feasible']),
                                                    default=None))
        if h['selected'] is not None:
            chosen = finals[h['selected']]
            item.update(selected_queue_mm=distance(chosen), q=chosen['q'])
    return item


def _annotate(row, plans, mode, goal, archive):
    for s in row['searches']:
        h = plans[s['stroke']]['horizon']
        _intervention(h, mode, plans[s['stroke']]['estimated_friction'])
        if mode != 'v46':
            s['adapt'] = h['adapt']
            if h['selected'] is not None:
                s['backward_mm'] = h['finalists'][h['selected']]['backward_mm']
    with np.load(archive, allow_pickle=False) as z:
        centers = z['state'][z['ticks'], 0, :2].astype(float)
    row['after'] = {str(k): _checkpoint(row, plans, centers, goal, k) for k in CHECKPOINTS}


def _progress(rows, k):
    all_states = [r['after'][str(k)] for r in rows]
    pending = [(s, r) for s, r in zip(all_states, rows)
               if s['executed'] and not s['breach'] and not s['passed']]
    selected = [s for s, _ in pending if s['selected_queue_mm'] is not None]
    short = [(s, r) for s, r in pending if s['short_over_10']]
    return dict(trials=len(rows), executed=sum(s['executed'] for s in all_states),
                passed=sum(s['passed'] for s in all_states),
                breached=sum(s['breach'] for s in all_states),
                short_over_10_mm=sum(s['short_over_10'] for s in all_states),
                mean_shortfall_mm=_mean(all_states, 'shortfall_mm'),
                pending=dict(trials=len(pending), searched=sum(s['searched'] for s, _ in pending),
                             selected=len(selected), mean_q=_mean(selected, 'q'),
                             any_reviewed_hit=sum(s['best_queue_mm'] <= 10. for s in selected),
                             selected_hit=sum(s['selected_queue_mm'] <= 10. for s in selected),
                             successes=sum(r['success'] for _, r in pending),
                             short_over_10_mm=len(short),
                             successes_from_short=sum(r['success'] for _, r in short)))


def _deadline(timing, values):
    if len(values) != timing['decisions']:
        raise ValueError('Timing denominator mismatch')
    under = sum(t < DEADLINE for t in values)
    timing.update(under_120_ms=under, at_least_120_ms=len(values)-under,
                  p95_under_120_ms=timing['p95_ms'] < DEADLINE if values else None)


def _timings(info, rows):
    searches = [s for r in rows for s in r['searches']]
    _deadline(info['search'], [s['planning_ms'] for s in searches])
    _deadline(info['all_calls'], [t for r in rows for t in r['planning_ms']])
    _deadline(info['post_probe'], [t for r in rows for t in r['planning_ms'][1:]])
    for stage, data in info['stages'].items():
        _deadline(data['search'], [s['planning_ms'] for s in searches if s['stage'] == stage])
    info['reachability'].update(
        mean_adapt=_mean([s for s in searches if 'adapt' in s], 'adapt'),
        mean_backward_mm=_mean([s for s in searches if 'backward_mm' in s], 'backward_mm'))


def study(cases, modes):
    out = previous.study(cases, modes)
    draws = indices(cases)
    for mode in modes:
        rows = [r[mode] for r in cases]
        _timings(out[mode], rows)
        out[mode]['after'] = {str(k): _progress(rows, k) for k in CHECKPOINTS}
    for a, b in combinations(modes, 2):
        changes = out['paired'][f'{a}_vs_{b}']['after'] = {}
        for k in map(str, CHECKPOINTS):
            change = changes[k] = {}
            for metric, field in [('shortfall_mm', 'shortfall_mm'), ('undershoot_rate', 'short_over_10')]:
                diff = np.array([float(c[a]['after'][k][field])-float(c[b]['after'][k][field]) for c in cases])
                change[metric] = dict(improvement=float(diff.mean()),
                                      ci95=previous._interval(diff[draws].mean(1)))
    return out


def evaluate(src, block, split, *, partial=False):
    cases, modes, seed = previous.collect(src, block, split, partial=partial, bench=robot,
                                         select=servo.select,
                                         extra=dict(policy=robot.POLICY, executed=robot.EXECUTED),
                                         annotate=_annotate)
    return dict(**study(cases, modes), seed=seed, cases=cases)


def evaluate_both(root, block):
    return previous.evaluate_both(root, block, evaluate=evaluate, study=study, bench=robot)


def _targets(full):
    return dict(success_rate=full['successes']/full['trials'],
                at_least_55_percent=100*full['successes'] >= 55*full['trials'],
                search_p95_under_120_ms=full['search']['p95_under_120_ms'])


def summarize(studies):
    primary = studies['paired']
    total = previous.telemetry(studies, robot)
    rows = [c[m] for block in robot.BLOCKS for c in studies[block]['cases'] for m in robot.protocol(block)[0]]
    _deadline(total['search'], [s['planning_ms'] for r in rows for s in r['searches']])
    _deadline(total['all_calls'], [t for r in rows for t in r['planning_ms']])
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=primary['v46'], full=primary['full'],
                paired=primary['paired'], targets=_targets(primary['full']),
                all_runs=total, unique_layouts=independence())


def audit(root, *, publish=False):
    return previous.audit(root, publish=publish, evaluate_both=evaluate_both,
                          summarize=summarize, independence=independence)


if __name__ == '__main__':
    previous.main(__doc__, evaluate=evaluate, evaluate_both=evaluate_both, audit=audit)
