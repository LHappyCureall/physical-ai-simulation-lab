"""Independently check V84 Franka placements, contact margins and candidate rankings."""
from argparse import ArgumentParser
from functools import partial as bind
import json
from pathlib import Path

import numpy as np

from passage_lab import score as common
from reach_lab import contact
from stage_lab import score as stage
from . import backward, robot
from .score_protocol import (CONTROLS, DESIGN, FAMILIES, INTERVENTIONS, approach, capacity, changes,
                             handoffs, spin_effect,
                             sensitivity, verify_cases, verify_schedule)

NEW_COSTS = ('drive_cost_m', 'guard_cost_m')
FIELDS = (*NEW_COSTS, 'clearance_mm', 'capacity_mm', 'residual_mm')
COUNTS = ('drive_rays', 'unsafe_removed')


def validate(h, k, mode):
    if mode == 'v46':
        if set(COUNTS) & set(h) or any(set(FIELDS) & set(f) for f in h['finalists']):
            raise ValueError('The frozen baseline contains V84 options')
        return
    if mode not in CONTROLS or h['learning']['mode'] != mode:
        raise ValueError('Wrong drive policy label')
    if any(type(h[key]) is not int or h[key] < 0 for key in (*COUNTS, 'kept', 'screened')):
        raise ValueError('Invalid V84 screening counts')
    raw = h['screened']+h['unsafe_removed']
    count = sum(h[key] for key in ('drive_rays', 'staging_rays', 'move_rays', 'generated'))
    if (h['kept'] > h['screened'] or count > raw or h['drive_rays'] > 12 or (raw and not h['screened'])
            or (mode == 'norisk' and h['unsafe_removed']) or (mode == 'noreach' and h['drive_rays'])):
        raise ValueError('Approach filtering is inconsistent with the generated candidates')
    for f in h['finalists']:
        if (not all(np.isfinite(f[key]) for key in FIELDS) or min(f['capacity_mm'], f['residual_mm']) < 0.
                or (mode == 'noreach' and f['drive_cost_m'])
                or (mode == 'norisk' and f['guard_cost_m'])
                or abs(f['drive_cost_m']) > .030000001 or not 0. <= f['guard_cost_m'] <= .025000001
                or ((mode == 'noreach' or k not in (2, 3)) and f['capacity_mm'])):
            raise ValueError('Invalid V81 capacity or V84 guard term')


def project(plans, mode):
    """Recover the V76 cost identity without mutating decisions or calibrated scores."""
    # V64 used "noreach" for the learned probability cost. That cost stays active here.
    prior = 'full' if mode == 'noreach' else mode
    result = []
    for k, plan in enumerate(plans):
        h = plan.get('horizon')
        if h is not None:
            validate(h, k, mode)
            if mode != 'v46':
                pool = [dict(f, cost_m=f['cost_m']-sum(f[key] for key in NEW_COSTS))
                        for f in h['finalists']]
                # V76 counted raw candidates. V84 logs only survivors as screened.
                lifted = dict(h, finalists=pool, screened=h['screened']+h['unsafe_removed'],
                              learning=dict(h['learning'], mode=prior))
                plan = dict(plan, horizon=lifted)
        result.append(plan)
    return stage.project(result, prior)


def clearance(geometry, command):
    """Smallest separating-axis gap in mm between the descending hand and any tile."""
    centers, normals, radius = geometry
    offset = centers-np.asarray(command[:2])
    separation = np.abs(offset@normals.transpose(0, 2, 1))-radius[:, None, :]
    return float(1000.*separation.max(-1).min())


def confirm(pool, other, mode, deployed):
    """Only costs and predictions may differ across replays of a single reviewed pool."""
    for a, b in zip(pool, other, strict=True):
        if any(a[key] != b[key] for key in ('body', 'commands', 'feasible', 'unrotated')):
            raise ValueError('A fixed-candidate replay modified the queue, path source or veto')
        if mode in ('noworld', 'bare'):
            if b['path'] != a['unrotated'] or b['world_cost_m'] or any(b['yaw_delta']):
                raise ValueError('World correction survived the fixed-pool intervention')
        if mode in ('noreach', 'bare') and (b['drive_cost_m'] or b['capacity_mm']):
            raise ValueError('Capacity correction survived the fixed-pool intervention')
        if mode == 'norisk' and b['guard_cost_m']:
            raise ValueError('Guard survived the fixed-pool intervention')
        if mode == 'nolearn' and any(b[k] for k in ('reach_cost_m','budget_cost_m','policy_cost_delta_m')):
            raise ValueError('Learned cost survived the fixed-pool intervention')
        if mode == deployed:
            keys = ('cost_m', 'world_cost_m', 'stage_cost_m', 'lanes', *FIELDS,
                    'budget_cost_m', 'policy_cost_delta_m', 'underpush_cost_m', 'reach_cost_m',
                    'value', 'logit', 'reach')
            np.testing.assert_allclose([b[key] for key in keys], [a[key] for key in keys],
                                       rtol=1.e-8, atol=1.e-9)
            np.testing.assert_allclose(b['path'], a['path'], rtol=0., atol=1.e-8)


def drive_matches(s, h, observed, goal, inferred, plan, cache):
    """Replay raw drive proposals and verify the projected travel at each predicted next pose."""
    k = s['stroke']
    enabled = h['learning']['mode'] != 'noreach'
    mu, mass = plan['estimated_friction'], plan['estimated_mass']
    rays = []
    if enabled:
        frame = contact.frame(observed[k], inferred)
        rays = backward.invert(cache['drive'], observed[k], goal, mu, .23, frame, observed[0])
    s.update(stage.matches(h, rays, [0]*len(rays), 'drive'))
    for f in h['finalists']:
        pose = np.asarray(f['path'][0])
        if enabled and k in (2, 3):
            limit, residual = backward.evaluate(cache['drive'], pose, goal, inferred, mu, mass, robot.BUDGET-k,
                                                 observed[0])
        else:
            limit, residual = 0., np.linalg.norm(pose[0, :2]-goal)
        np.testing.assert_allclose([1000*limit, 1000*residual], [f['capacity_mm'], f['residual_mm']],
                                   rtol=0., atol=1.e-6)
    if enabled and k == 3 and s['queue_length']:
        # Freeze the command and settled forecast. Restore only the V77 range test.
        pose = np.asarray(h['finalists'][h['selected']]['path'][0])
        _, v77 = backward.base.evaluate(cache['drive'][0], pose, goal, inferred, mu, mass, 2)
        s['v77_residual_mm'] = float(1000*v77)
        # This frame is used for a post-hoc comparison with the prediction only.
        s['observed_residual_mm'] = None
        if len(observed) > k+1 and np.isfinite(observed[k+1]).all():
            _, error = backward.evaluate(cache['drive'], observed[k+1], goal, inferred, mu, mass, 2, observed[0])
            s['observed_residual_mm'] = float(1000*error)


def review(s, plan, mode, observed, goal, impulse, inferred, cache):
    from . import planner
    h, k = plan['horizon'], s['stroke']
    pool = h['finalists']
    frame = contact.frame(observed[k], inferred)
    bids = []
    for f in pool:
        command = f['commands'][0]
        if not np.isclose(clearance(frame, command), f['clearance_mm'], rtol=0., atol=1.e-6):
            raise ValueError('Wrong initial hand separation')
        bids.append(dict(body=f['body'], feasible=f['feasible'], first=command, costs={}))
    if pool:
        for variant in INTERVENTIONS:
            data, label = cache, variant
            if variant == 'v78':
                from .score_rollout import frozen
                data, label = dict(cache, world=frozen(cache['world'])), 'full'
            other = planner.counterfactual(pool, data, observed[k], observed[0], goal, robot.BUDGET-k,
                                           label, plan['estimated_friction'], plan['estimated_mass'],
                                           impulse, inferred)
            confirm(pool, other, variant, mode)
            if variant == 'v78' and mode == 'full':
                for base, deployed in zip(other, pool, strict=True):
                    np.testing.assert_allclose(np.asarray(base['path'])[..., :3],
                                               np.asarray(deployed['path'])[..., :3], rtol=0., atol=1.e-8)
            for bid, option in zip(bids, other, strict=True):
                bid['costs'][variant] = option['cost_m']
    s.update(review=bids, deployed=mode, selected_index=h['selected'],
             issued=plan['commands'][0] if plan['commands'] else None)
    changes(s)
    if s['queue_length']:
        chosen = pool[h['selected']]
        s['adjustments'].update({key:chosen[key] for key in FIELDS})


def world_fee(row, goal):
    """Recompute the V84 endpoint and edge terms from the archived pose sequence."""
    def endpoint(path):
        distance = np.linalg.norm(path[-1, 0, :2]-goal)
        return .66*distance-np.clip(.012-distance, 0., .005)
    raw = np.asarray(row['unrotated'])
    final = np.asarray(row['path'])
    # A quaternion chord d implies an edge displacement 2 R d sqrt(1-d²/4).
    # Min over both signs, including the case that only the quaternion sign flipped.
    a, b = raw[:, 0, 3:], final[:, 0, 3:]
    q2 = np.minimum(((a-b)**2).sum(1), ((a+b)**2).sum(1))
    edge = .080*np.sqrt(np.maximum(0., q2*(1.-q2/4.)))
    gap = np.linalg.norm(final[:, 1:, :2]-final[:, :1, :2],axis=2).min(axis=1)
    scale = np.interp(gap, [.070, .130], [1., .2])
    charge = endpoint(final)-endpoint(raw)+min(.009, max(scale*edge))
    return float(np.clip(charge, -.025, .025))


def annotate(row, plans, mode, goal, archive, *, inferred, bank, cache):
    fee = (lambda f, g: 0.) if mode == 'noworld' else world_fee
    stage.annotate(row, plans, mode, goal, archive, inferred=inferred, bank=bank, projector=project,
                   fee=fee)
    with np.load(archive, allow_pickle=False) as z:
        observed, ticks, paddle = z['observed'], z['ticks'], z['paddle']
    for k, event in enumerate(row['post_probe'], 1):
        geometry = contact.frame(observed[k], inferred)
        event['gap_mm'] = clearance(geometry, plans[k]['commands'][0])
    if mode == 'v46':
        return
    for s in row['searches']:
        k = s['stroke']
        plan = plans[k]
        h = plan['horizon']
        s.update({key:h[key] for key in COUNTS})
        drive_matches(s, h, observed, goal, inferred, plan, cache)
        impulse = float(paddle[ticks[k-1]:ticks[k]].sum(dtype=float))
        review(s, plan, mode, observed, goal, impulse, inferred, cache)


def study(cases, modes):
    result = stage.study(cases, modes)
    for mode in modes:
        rows = [case[mode] for case in cases]
        info = result[mode]
        info['approach'] = approach(rows)
        if mode != 'v46':
            info['capacity'] = capacity(rows)
            info['handoffs'] = handoffs(rows)
            if mode == 'full':
                info['spin_effect'] = spin_effect(rows)
            info['rerank'] = dict(overall=sensitivity(rows),
                                  by_push={str(k): sensitivity(rows, k) for k in range(2, 6)})
    return result


def scene(inferred, block, split):
    return stage.scene(inferred, block, split, bench=robot)


def evaluate(src, block, split, *, partial=False):
    from . import learn, world
    cache = dict(world=world.load(robot.WORLD), adapted=learn.load(robot.MODEL),
                 drive=backward.load(robot.DRIVE))
    np.testing.assert_array_equal(cache['drive'][0], backward.base.load(robot.v80.DRIVE))
    return stage.evaluate(src, block, split, partial=partial, bench=robot, schedule=verify_schedule,
                          annotator=bind(annotate, cache=cache), aggregate=study, assets=dict(drive=robot.DRIVE))


def evaluate_both(root, block):
    families, modes, _ = verify_schedule(robot, block)
    groups = {s: evaluate(Path(root)/block/s, block, s) for s in families}
    cases = [row for group in groups.values() for row in group.pop('cases')]
    result = dict(**study(cases, modes), cases=cases, cohorts=groups, stroke_budget=robot.BUDGET)
    verify_cases(result, block)
    return result


def summarize(studies):
    return stage.summarize(studies, bench=robot, design=DESIGN)


def audit(root, *, publish=False):
    return common.audit(root, publish=publish, evaluate_both=evaluate_both,
                        summarize=summarize, independence=robot.independence)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--block', choices=DESIGN)
    cli.add_argument('--split', choices=FAMILIES)
    cli.add_argument('--partial', action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src, args.block, args.split, partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root, args.block)
    else:
        result = audit(args.root, publish=args.publish)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2, allow_nan=False))
