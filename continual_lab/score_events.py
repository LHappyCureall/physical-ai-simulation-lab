"""Audit V52's intervention and compare two forecasts of each executed target push."""
import numpy as np
from scipy.spatial.transform import Rotation

from horizon_lab.score_metrics import forecast
from passage_lab.score import _interval


def contact_count(contact):
    """Count each target-neighbor rising edge, resetting at stroke boundaries."""
    values = np.asarray(contact)
    if values.ndim != 3 or values.shape[1:] != (3, 3) or not len(values):
        raise ValueError('Missing pair impulse history')
    pairs = values[:, 0, 1:]
    if not np.isfinite(pairs).all() or (pairs < 0.).any():
        raise ValueError('Invalid target contact impulse')
    active = pairs > 1.e-7
    return int(active[0].sum() + np.count_nonzero(active[1:] & ~active[:-1]))


def _finalist(f, mode, prior):
    cost, base = f['base_cost_m'], np.asarray(f['base_pose'], dtype=float)
    delta = np.asarray(f['correction'], dtype=float)
    if (not np.isfinite(cost) or base.shape != (3, 7) or not np.isfinite(base).all()
            or delta.shape != (3,) or not np.isfinite(delta).all()):
        raise ValueError('Malformed intervention record')
    if f['body'] != 0 and (np.any(delta != 0.) or f['event_p'] != [0., 0., 0.]):
        raise ValueError('Applied event model to a neighbor move')
    if mode == 'norotation' and delta[2] != 0.:
        raise ValueError('Yaw update in the rotation ablation')
    if f['body'] == 0:
        p = np.asarray(f['event_p'], dtype=float)
        if (p.shape != (3,) or not ((0. <= p) & (p <= 1.)).all()
                or not np.isclose(p.sum(), 1., atol=1.e-6, rtol=0.)):
            raise ValueError('Invalid event distribution')
        if mode == 'noevent':
            np.testing.assert_allclose(p, prior, atol=1.e-7, rtol=0.)
    after = np.asarray(f['path'][0], dtype=float)
    np.testing.assert_allclose(np.linalg.norm(base[:, 3:], axis=1), 1., atol=1.e-5)
    np.testing.assert_allclose(after[1:], base[1:], atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(after[0, :3]-base[0, :3], [*delta[:2], 0.], atol=1.e-7, rtol=0.)
    q = Rotation.from_euler('z', delta[2])*Rotation.from_quat(base[0, 3:])
    if (q.inv()*Rotation.from_quat(after[0, 3:])).magnitude() > 1.e-6:
        raise ValueError('Rotation differs from logged correction')


def intervention(h, mode, prior):
    """Recover both the winning queue and whether its first action changed."""
    candidates = h['finalists']
    if mode == 'v46':
        if 'learning' in h or any('base_cost_m' in f for f in candidates):
            raise ValueError('V46 must be frozen')
        return
    for f in candidates:
        _finalist(f, mode, prior)
    allowed = [i for i, f in enumerate(candidates) if f['feasible']]
    before = min(allowed, key=lambda i: candidates[i]['base_cost_m'], default=None)
    after = h['selected']
    if (after is None and allowed) or (after is not None and after not in allowed):
        raise ValueError('Controller picked an invalid queue')
    label = h['learning']
    changed = (before != after and
               candidates[before]['commands'][0] != candidates[after]['commands'][0])
    if (label['mode'] != mode or label['before'] != before or
            label['reranked'] is not (before != after) or label['changed'] is not changed):
        raise ValueError('Learning intervention disagrees with reviewed actions')


def comparison(chosen, actual, events, hand):
    """Both forecasts refer to the same command, initial state and measured outcome."""
    base = forecast(chosen['base_pose'], actual)
    final = forecast(chosen['path'][0], actual)
    return dict(base_mm=base['target_error_mm'], corrected_mm=final['target_error_mm'],
                base_deg=base['target_error_deg'], corrected_deg=final['target_error_deg'],
                event_count=events, event_p=chosen['event_p'], paddle_target_Ns=hand)


def _accuracy(items):
    truth = np.array([min(2, s['event_count']) for s in items], dtype=int)
    p = np.asarray([s['event_p'] for s in items], dtype=float).reshape(-1, 3)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (truth, p.argmax(axis=1)), 1)
    present = matrix.sum(axis=1) > 0
    if not items:
        return dict(confusion=matrix.tolist(), accuracy=None, balanced_accuracy=None, brier=None)
    recalls = np.diag(matrix)[present]/matrix.sum(axis=1)[present]
    return dict(confusion=matrix.tolist(), accuracy=float(matrix.trace()/len(items)),
                balanced_accuracy=float(recalls.mean()) if present.all() else None,
                brier=float(np.mean(np.sum((p-np.eye(3)[truth])**2, axis=1))))


def _errors(groups, draws):
    """Pool strokes but resample whole layouts. Skip an interval if any draw is empty."""
    sizes = np.array(list(map(len, groups)))
    result = dict(strokes=int(sizes.sum()), layouts=int(np.count_nonzero(sizes)))
    if not sizes.any():
        return result
    n = sizes[draws].sum(axis=1)
    for unit in ('mm', 'deg'):
        by_layout = np.array([[sum(s[f'{label}_{unit}'] for s in group)
                               for label in ('base', 'corrected')] for group in groups])
        a, b = by_layout.sum(axis=0)/sizes.sum()
        reduced = by_layout[:, 0]-by_layout[:, 1]
        ci = _interval(reduced[draws].sum(axis=1)/n) if n.all() else None
        result[unit] = dict(base=float(a), corrected=float(b), improvement=float(a-b), ci95=ci)
    return result


def same_action(rows, draws):
    groups = [[s['same_action'] for s in r['searches'] if 'same_action' in s] for r in rows]
    items = [s for group in groups for s in group]
    result = dict(**_errors(groups, draws), **_accuracy(items),
                  no_target_impulse=sum(s['paddle_target_Ns'] <= 1.e-7 for s in items))
    result['by_event'] = {}
    for label, index in (('none', 0), ('one', 1), ('multiple', 2)):
        subset = [[s for s in group if min(2, s['event_count']) == index] for group in groups]
        result['by_event'][label] = _errors(subset, draws)
    return result
