"""Replay V24 actions and compare both predictors on the same executed strokes."""
from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

import numpy as np

from pose_lab.arm_score import _match, _pose_error
from spatial_lab import arm_score as base
from . import planner
from .robot import MODES, SPLITS, V22_WEIGHTS, arm_layout, robot


def _check_plan(record, replay):
    """Check candidate order, endpoints, adjustments, guard state and selected action."""
    base._check_plan(record, replay)
    a, b = record.get('rerank'), replay.get('rerank')
    if a is None and b is None:
        return
    if not isinstance(a, dict) or not isinstance(b, dict) or a.keys() != b.keys():
        raise ValueError('Missing or incomplete recursive search trace')
    for key in ('selected', 'mode', 'locked'):
        if type(a[key]) is not type(b[key]) or a[key] != b[key]:
            raise ValueError(f'Inconsistent reranking field {key}')
    for key in ('commands', 'endpoints', 'proposal_cost_m', 'adjusted_cost_m',
                'spatial_loss_m', 'rollout_loss_m'):
        x, y = np.asarray(a[key], float), np.asarray(b[key], float)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Invalid reranking field {key}')
        if key == 'endpoints':
            errors = _pose_error(x, y)
            if (errors > [.1, .05]).any():
                raise ValueError('Rollout predictions disagree with replay')
        else:
            np.testing.assert_allclose(x, y, rtol=0., atol=1.e-4)
    selected = 0 if a['locked'] else int(np.argmin(a['adjusted_cost_m']))
    if (a['selected'] != selected or not _match(a['commands'][selected], record['commands'][0])
            or not np.isclose(record['cost_m'], a['adjusted_cost_m'][selected], atol=1.e-9)):
        raise ValueError('Logged decision differs from the selected push')


def _stroke(sensor, decision, z, k):
    base._stroke(sensor, decision, z, k)
    detail = decision.get('rerank')
    if detail is None:
        return
    selected = detail['selected']
    endpoint = np.asarray(detail['endpoints'][selected][0])
    measured = np.array(sensor['measured_target_pose'])
    xyz, angle = _pose_error(endpoint[None], measured[None])[0]
    sensor.update(rollout_target_pose=endpoint.tolist(), rollout_target_xyz_mm=float(xyz),
                  rollout_target_angle_deg=float(angle), shortlisted=len(detail['commands']),
                  changed=selected != 0, guard_locked=detail['locked'])


def _mode_summary(rows):
    result = base._mode_summary(rows)
    strokes = [s for row in rows for s in row['sensors'] if 'shortlisted' in s]

    def paired(items):
        fields = ('rollout_target_xyz_mm', 'rollout_target_angle_deg',
                  'predicted_target_xyz_mm', 'predicted_target_angle_deg')
        return dict(strokes=len(items), **{key: float(np.mean([s[key] for s in items])) if items else None
                                         for key in fields})

    result.update(reranked=len(strokes), shortlisted=sum(s['shortlisted'] for s in strokes),
                  rerank_changes=sum(s['changed'] for s in strokes),
                  guard_locked=sum(s['guard_locked'] for s in strokes),
                  on_selected=paired(strokes),
                  on_selected_contact=paired([s for s in strokes if s['pair_contact']]))
    return result


def _replay(*args):
    return base._replay(*args, modes=MODES, planner=planner.plan)


_trial = partial(base._trial, replay=_replay, check_plan=_check_plan, stroke=_stroke)
_summarize = partial(base._summarize, modes=MODES, summary=_mode_summary)


def evaluate(src, weights_path, split):
    return base.evaluate(src, weights_path, split, modes=MODES, layout_source=robot, shapes=arm_layout,
                         baseline=V22_WEIGHTS, digest_key='v22_sha256', load_models=planner.load_models,
                         trial=_trial, summarize=_summarize)


def evaluate_both(root, weights_path):
    cohorts = {s: evaluate(Path(root)/s, weights_path, s) for s in ('low', 'high')}
    return base._combine(cohorts, summarize=_summarize, digest_key='v22_sha256', splits=SPLITS)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('src', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('split', choices=(*SPLITS, 'both'))
    args = parser.parse_args()
    out = (evaluate_both(args.src, args.weights) if args.split == 'both'
           else evaluate(args.src, args.weights, args.split))
    print(json.dumps(out, indent=2, allow_nan=False))
