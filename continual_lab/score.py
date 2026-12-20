"""Audit the V52 paired Franka runs, forecast corrections, failure modes and latency."""
from collections import Counter
from functools import partial as bind
from itertools import combinations

import numpy as np

from passage_lab import score as common, servo
from pose_lab.arm_score import BOOTSTRAP, SEED
from refine_lab.score_metrics import indices
from return_lab import score as prior
from return_lab.diagnose import classify
from . import response, robot
from .score_events import comparison, contact_count, intervention, same_action


def _annotate(row, plans, mode, goal, archive, *, event_prior):
    with np.load(archive, allow_pickle=False) as z:
        ticks, state, paddle, contacts = (z[k] for k in ('ticks', 'state', 'paddle', 'contact'))
        row['actions'] = z['actions'].tolist()
    centers = state[ticks, 0, :2].astype(float)
    row['after'] = {str(k): prior._checkpoint(row, plans, centers, goal, k) for k in prior.CHECKPOINTS}
    row['category'] = classify(row)
    for s in row['searches']:
        k = s['stroke']
        h = plans[k]['horizon']
        intervention(h, mode, event_prior)
        if mode != 'v46':
            s.update(changed=h['learning']['changed'], reranked=h['learning']['reranked'])
        if not s['queue_length']:
            continue
        lo, hi = ticks[k:k+2]
        hand = float(paddle[lo:hi, 0].sum(dtype=np.float64))
        events = contact_count(contacts[lo:hi])
        s.update(paddle_target_Ns=hand, target_onsets=events)
        if s['body'] == 0 and mode != 'v46':
            chosen = h['finalists'][h['selected']]
            s['same_action'] = comparison(chosen, state[hi], events, hand)


def _first_change(a, b):
    """One-based stroke whose nominal commands diverge, including an early stop."""
    for k, (x, y) in enumerate(zip(a, b), 1):
        if not np.allclose(x, y, atol=1.e-7, rtol=0.):
            return k
    return min(len(a), len(b))+1 if len(a) != len(b) else None


def _transitions(cases, a, b):
    """Separate losses from gains even when the aggregate change is zero."""
    table, changes = {}, {'gained': [], 'lost': []}
    for case in cases:
        x, y = case[a], case[b]
        first = _first_change(x['actions'], y['actions'])
        column = table.setdefault(x['category'], Counter())
        column[y['category']] += 1
        if x['success'] == y['success']:
            continue
        key = 'gained' if y['success'] else 'lost'
        failure = x if y['success'] else y
        changes[key].append(dict(split=case['split'], case=case['case'], category=failure['category'],
                                 first_different_stroke=first, shortfall_mm=failure['shortfall_mm'],
                                 final_mm=failure['final_mm'], peak_mm=failure['peak_mm']))
    return dict(matrix={k: dict(v) for k, v in table.items()}, **changes)


def study(cases, modes):
    out = prior.study(cases, modes)
    draws = indices(cases)
    for mode in modes:
        rows = [case[mode] for case in cases]
        info = out[mode]
        info['categories'] = dict(Counter(r['category'] for r in rows))
        searches = [s for row in rows for s in row['searches']]
        targets = [s for s in searches if s['body'] == 0 and s['queue_length']]
        info['selected_target'] = dict(strokes=len(targets),
            no_target_impulse=sum(s['paddle_target_Ns'] <= 1.e-7 for s in targets),
            multiple_onsets=sum(s['target_onsets'] >= 2 for s in targets))
        if mode == 'v46':
            continue
        info['learning'] = dict(searches=len(searches), reranked=sum(s['reranked'] for s in searches),
                                changed=sum(s['changed'] for s in searches),
                                layouts_changed=sum(any(s['changed'] for s in r['searches']) for r in rows))
        info['same_action'] = same_action(rows, draws)
        if info['same_action']['strokes'] != len(targets):
            raise ValueError('Missing forecast comparison')
    for a, b in combinations(modes, 2):
        pair = out['paired'][f'{a}_vs_{b}']
        pair['transitions'] = _transitions(cases, a, b)
    return out


def evaluate(src, block, split, *, partial=False):
    annotate = bind(_annotate, event_prior=response.load(robot.MODEL)['full']['prior'])
    cases, modes, seed = common.collect(src, block, split, partial=partial, bench=robot,
                                       select=servo.select, extra=dict(policy=robot.POLICY),
                                       annotate=annotate)
    return dict(**study(cases, modes), seed=seed, cases=cases)


def evaluate_both(root, block):
    return common.evaluate_both(root, block, evaluate=evaluate, study=study, bench=robot)


def summarize(studies):
    primary = studies['paired']
    total = common.telemetry(studies, robot)
    rows = [c[m] for b in robot.BLOCKS for c in studies[b]['cases'] for m in robot.protocol(b)[0]]
    prior._deadline(total['search'], [s['planning_ms'] for r in rows for s in r['searches']])
    prior._deadline(total['all_calls'], [t for r in rows for t in r['planning_ms']])
    return dict(layouts=primary['layouts'], ablation_layouts=studies['ablate']['layouts'],
                bootstrap=BOOTSTRAP, seed=SEED, v46=primary['v46'], full=primary['full'],
                paired=primary['paired'], targets=prior._targets(primary['full']),
                all_runs=total, unique_layouts=robot.independence())


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both,
                        summarize=summarize, independence=robot.independence)


if __name__ == '__main__':
    common.main(__doc__, evaluate=evaluate, evaluate_both=evaluate_both, audit=audit)
