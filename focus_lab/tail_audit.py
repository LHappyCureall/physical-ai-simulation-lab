"""V132. Angular forecasts, proper scores and uncertainty on held-out approaches."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from anchor_lab.spin_timing import comparison
from descent_lab.spin_audit import horizon
from lateral_lab.spin_audit import measure
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP, SEED
from pose_lab.audit import read, compare
from refine_lab.score import sources
from refine_lab.score_metrics import indices
from vector_lab.spin_audit import refresh
from . import robot, tail, tail_fit
from .score_protocol import (DESIGN, TEST, compare_live, reference_uncertainty,
                             uncertainty, verify_cases)

EDGES = (0., .01, .025, .05, .10, .20, .40, 1.)


def controls():
    """Both constants come from the historical V128 calibration layouts."""
    s, o, parent, groups = tail_fit.records()
    calib = groups['calibration']
    z = tail.predict(tail.load(), s, o, parent=parent)
    y = tail_fit.distance(z['quaternion'], s['actual'])
    pooled = tail_fit.calibration({k:s[k][calib] for k in ('layout', 'horizon')}, y[calib])
    return [dict(rate=float((y[calib[:, j], j] > tail.TAIL).mean()),
                 radius_deg=q['quantile'], layouts=q['layouts']) for j, q in enumerate(pooled)]


def loss(p, y):
    """Binary log loss in nats, with the same numerical floor as in training."""
    return -np.log(np.where(y, p, 1.-p).clip(1.e-9, 1.-1.e-9))


def reliability(p, y):
    if (not len(y) or y.shape != p.shape or not np.isfinite(p).all()
            or (p < 0.).any() or (p > 1.).any()):
        raise ValueError('Invalid event sample')
    bins = []
    for lo, hi in zip(EDGES, EDGES[1:]):
        keep = (lo <= p) & ((p < hi) if hi < 1. else (p <= hi))
        bins.append(dict(lower=lo, upper=hi, n=int(keep.sum()),
                         predicted=float(p[keep].sum()), observed=int(y[keep].sum())))
    return dict(observed=int(y.sum()), predicted=float(p.sum()),
                brier=float(np.mean((p-y)**2)), log_loss=float(loss(p, y).mean()),
                ece=sum(abs(b['predicted']-b['observed']) for b in bins)/len(y), bins=bins)


def risk(rows, constant, draws):
    """Report both native events and a common event for a paired probability test."""
    if not rows:
        return None
    idx = np.asarray([r['index'] for r in rows])
    prior, current, q, p = np.asarray([[r[k] for k in ('prior','error','prior_p','p')]
                                        for r in rows]).T
    old_y, y = prior > tail.TAIL, current > tail.TAIL
    base = np.full_like(p, constant)

    def paired(a, b):
        return comparison(idx, a, b, draws)

    def compare_to(old):
        return dict(brier=paired((old-y)**2, (p-y)**2),
                    log_loss=paired(loss(old, y), loss(p, y)))

    return dict(v127=reliability(q, old_y), v131=reliability(p, y),
                v127_gap=paired(old_y.astype(float), q),
                v131_gap=paired(y.astype(float), p),
                v127_on_v131=compare_to(q), constant_on_v131=compare_to(base))


def panel(source, study, mode, baseline):
    cases = source['cases']
    compare(uncertainty(cases), source['uncertainty'], 'V131 uncertainty')
    compare(reference_uncertainty(cases), source['uncertainty_reference'], 'V127 uncertainty')
    n = compare_live(study, mode, cases)
    if n != source['online_estimates']:
        raise ValueError('Mismatch in issued forecasts')
    draws = indices(cases)
    report = dict(verification=dict(issued=n), all=[], repeat=[])
    for h, old in enumerate(baseline, 1):
        rows = horizon(cases, h)
        for group, sample, key in [('all', rows, 'all'),
                                   ('repeat', [r for r in rows if r['repeated']], 'repeat_contact')]:
            info = measure(sample, old, draws)
            archived = source['reference'][key][str(h)]
            if info['windows'] != archived['windows']:
                raise ValueError('Missing forecast window')
            if sample:
                ref = archived['rotation_deg']
                np.testing.assert_allclose([info['current']['mean'], info['earlier']['mean']],
                                           [ref['after'], ref['before']], atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(info['improvement']['ci95'], ref['ci95'], atol=1.e-8, rtol=0.)
                info['risk'] = risk(sample, old['rate'], draws)
            report[group].append(info)
    return report


def score(root):
    from . import tail_replay
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    compare(sources(root), archive, 'Recordings before V132 angular audit')
    training = read(tail.DIR/'fit.json')
    if (training['weights'] != rollout['weights'] or training['parent'] != rollout['v127']
            or training['archive'] != digest(tail.DIR/'calibration.npz')
            or rollout['weights'] != digest(robot.TAIL) or rollout['v127'] != digest(robot.WORLD)
            or rollout['guide'] != digest(robot.TERMINAL)):
        raise ValueError('Wrong angular checkpoint, calibration or guide')
    baseline = controls()
    result = dict(bootstrap=BOOTSTRAP, seed=SEED, controls=baseline, threshold_deg=tail.TAIL,
                  files={f:digest(root/f) for f in ('rollout.json', 'scores/sources.json')},
                  training=digest(tail.DIR/'fit.json'))
    for block in TEST:
        study = read(root/'scores'/f'{block}.json')
        verify_cases(study, block)
        result[block] = {}
        for mode in DESIGN[block][2]:
            source = rollout[block][mode]
            report = panel(source, study, mode, baseline)
            result[block][mode] = report
            if block == 'paired':
                cases = source['cases']
                draws = indices(cases)
                report['refresh'] = refresh(cases, draws)
                if mode == 'full':
                    result['four_steps'] = horizon(cases, 4)
                    result['components'] = tail_replay.components(root, cases, draws, training, loss)
                    result['ranking'] = tail_replay.ranking(root, cases)
                    if result['ranking']['issued'] != report['verification']['issued']:
                        raise ValueError('Incomplete angular shortlist replay')
    compare(sources(root), archive, 'Recordings after V132 angular audit')
    return result


def main(root=robot.ROOT, publish=False, figure=None):
    path = root/'uncertainty.json'
    if publish and path.exists():
        raise FileExistsError(path)
    result = score(root)
    if publish:
        save(path, result)
    else:
        compare(result, read(path), 'V132 angular uncertainty')
    print('Matched issued forecasts', result['paired']['full']['verification'])
    for h, g in enumerate(result['paired']['full']['all'], 1):
        if g['windows']:
            print(h, g['windows'], g['current'], 'observed', g['extreme'], 'expected', g['expected'])
    if figure:
        from .tail_figure import draw
        draw(result, figure)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--figure', type=Path)
    main(**vars(cli.parse_args()))
