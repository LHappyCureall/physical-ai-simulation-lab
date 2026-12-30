"""V144. Angular forecasts, proper scores and uncertainty on held-out approaches."""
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
from . import robot, spin, spin_fit
from .score_protocol import (DESIGN, TEST, compare_live, reference_uncertainty,
                             uncertainty, verify_cases)

from focus_lab.tail_audit import reliability, loss


def controls():
    """The baseline rates and radius come from the historical V140 calibration layouts."""
    s, o, parent, profile, groups = spin_fit.records()
    calib = groups['calibration']
    z = spin.predict(spin.load(), s, o, parent=parent)
    y = spin_fit.distance(z['quaternion'], s['actual'])
    pooled = spin_fit.calibration({k:s[k][calib] for k in ('layout', 'horizon')}, y[calib])
    reversal = spin.reversed_spin(profile)
    switch = spin.between(profile)
    high = spin_fit.high_regime(s)
    return [dict(regime_rate=float(high[calib[:, j]].mean()),
                 switch_rate=float(switch[calib[:, j], j].mean()) if j else None,
                 reversal_rate=float(reversal[calib[:, j], j].mean()),
                 rate=float((y[calib[:, j], j] > spin.TAIL).mean()),
                 radius_deg=q['quantile'], layouts=q['layouts']) for j, q in enumerate(pooled)]


def risk(rows, constant, draws):
    """Report both native events and a common event for a paired probability test."""
    if not rows:
        return None
    idx = np.asarray([r['index'] for r in rows])
    prior, current, q, p = np.asarray([[r[k] for k in ('prior','error','prior_p','p')]
                                        for r in rows]).T
    old_y, y = prior > spin.TAIL, current > spin.TAIL
    base = np.full_like(p, constant)

    def paired(a, b):
        return comparison(idx, a, b, draws)

    def compare_to(old):
        return dict(brier=paired((old-y)**2, (p-y)**2),
                    log_loss=paired(loss(old, y), loss(p, y)))

    return dict(v139=reliability(q, old_y), v142=reliability(p, y),
                v139_gap=paired(old_y.astype(float), q),
                v142_gap=paired(y.astype(float), p),
                v139_on_v142=compare_to(q), constant_on_v142=compare_to(base))


def panel(source, study, mode, baseline):
    cases = source['cases']
    compare(uncertainty(cases), source['uncertainty'], 'V142 uncertainty')
    compare(reference_uncertainty(cases), source['uncertainty_reference'], 'V139 uncertainty')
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
    from . import spin_replay
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    compare(sources(root), archive, 'Recordings before V144 angular audit')
    training = read(spin.DIR/'fit.json')
    if (training['weights'] != rollout['weights'] or training['parent'] != rollout['v139']
            or training['archive'] != digest(spin.DIR/'calibration.npz')
            or rollout['weights'] != digest(robot.SPIN) or rollout['v139'] != digest(robot.SPIN139)
            or rollout['guide'] != digest(robot.TERMINAL)):
        raise ValueError('Wrong angular checkpoint, calibration or guide')
    baseline = controls()
    result = dict(bootstrap=BOOTSTRAP, seed=SEED, controls=baseline, threshold_deg=spin.TAIL,
                  files={f:digest(root/f) for f in ('rollout.json', 'scores/sources.json')},
                  training=digest(spin.DIR/'fit.json'))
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
                report['refresh_reference'] = spin_replay.refresh_reference(cases, draws)
                report['refresh_jumps'] = spin_replay.jumps(report['refresh'],report['refresh_reference'])
                if mode == 'full':
                    result['four_steps'] = horizon(cases, 4)
                    result['components'] = spin_replay.components(root, cases, draws, baseline, loss)
                    result['ranking'] = spin_replay.ranking(root, cases)
                    if result['ranking']['issued'] != report['verification']['issued']:
                        raise ValueError('Incomplete angular shortlist replay')
    compare(sources(root), archive, 'Recordings after V144 angular audit')
    return result


def main(root=robot.ROOT, publish=False, figure=None):
    path = root/'uncertainty.json'
    if publish and path.exists():
        raise FileExistsError(path)
    result = score(root)
    if publish:
        save(path, result)
    else:
        compare(result, read(path), 'V144 angular uncertainty')
    print('Matched issued forecasts', result['paired']['full']['verification'])
    for h, g in enumerate(result['paired']['full']['all'], 1):
        if g['windows']:
            print(h, g['windows'], g['current'], 'observed', g['extreme'], 'expected', g['expected'])
    if figure:
        from .spin_figure import draw
        draw(result, figure)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=robot.ROOT)
    cli.add_argument('--publish', action='store_true')
    cli.add_argument('--figure', type=Path)
    main(**vars(cli.parse_args()))
