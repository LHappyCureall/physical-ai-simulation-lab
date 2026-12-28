"""V120 angular forecast, timing and independent phase ablations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lateral_lab.spin_audit import by_action,extract,measure
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score_metrics import indices
from rescue_lab.spin_audit import warning_checks
from tandem_lab.spin_audit import panel,add_evidence,compare_risk
from vector_lab.spin_audit import refresh
from . import robot,spin,spin_fit,spin_timing
from .score_protocol import DESIGN,TEST,uncertainty,reference_uncertainty


def controls():
    s,o,_,groups = spin_fit.records()
    fit,calib = groups['fit'],groups['calibration']
    y = spin_fit.distance(spin.predict(spin.load(),s,o)['quaternion'],s['actual'])
    fixed = spin_fit.calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib])
    return [dict(rate=float((y[fit[:,j],j]>spin.TAIL).mean()),radius_deg=q['quantile'],layouts=q['layouts'])
            for j,q in enumerate(fixed)]


def annotate(report):
    """The shared V100 scorer labels its reference V95 and its challenger V98."""
    for row in report['all']:
        if row['windows']:
            q = row['comparison']
            baseline = q.pop('v95')
            baseline['brier_on_v119'] = baseline.pop('brier_on_v98')
            q['v115'] = baseline
            q['v119_bins'] = q.pop('v98_bins')


def observation_check(root,block,mode,cases):
    """Require finite inputs through each issued stroke, retaining final missing detections."""
    missing = []
    for i,c in enumerate(cases):
        stem = root/block/c['split']/f"{mode}-{c['case']:03d}"
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            poses,n = z['observed'],len(z['actions'])
            if (len(poses)!=n+1 or not np.isfinite(poses[:n]).all()
                    or not np.isfinite(z['state'][z['ticks'],0,:7]).all()):
                raise ValueError('Missing forecast input or physical target readout')
        expected = [(j,n-j+1) for j in range(2,n+1)]
        if [(w['push'],len(w['steps'])) for w in c['windows']]!=expected:
            raise ValueError('Skipped a real command after the probe')
        lost = np.flatnonzero(~np.isfinite(poses[-1]).all(-1))
        if len(lost):
            missing.append(dict(index=i,split=c['split'],case=c['case'],push=n,
                                bodies=lost.tolist(),suffixes=len(expected)))
    return missing


def baseline_panel(root,block,mode,source,archive,baseline):
    """V116 and the no-spin-upgrade control used V115 online. Compare the live scores to that model's first step."""
    cases = source['cases']
    compare(uncertainty(cases),source['uncertainty'],'V119 uncertainty on baseline commands')
    compare(reference_uncertainty(cases),source['uncertainty_reference'],'V115 uncertainty on baseline commands')
    def use_live(win):
        first = win['steps'][0]
        step = dict(first,radius_deg=first['radius_reference_deg'],tail_prob=first['tail_reference_prob'])
        return dict(win,steps=[step,*win['steps'][1:]])
    live = [dict(c,windows=[use_live(w) for w in c['windows']]) for c in cases]
    records,checks = extract(root,block,mode,live,archive)
    add_evidence(root,block,mode,cases,records,checks)
    warning_checks(root,block,mode,live,checks)
    # The comparison remains V115 versus V119 at every horizon, including the
    # first one. Only online matching above reads the baseline's scores.
    first = [w['steps'][0] for c in cases for w in c['windows']]
    for row,step in zip(records[0],first,strict=True):
        row.update(radius=step['radius_deg'],p=step['tail_prob'])
    draws = indices(cases)
    report = dict(verification=checks,all=[],repeat=[])
    for j,(rows,control) in enumerate(zip(records,baseline,strict=True),1):
        result = measure(rows,control,draws)
        archive_row = source['reference']['all'][str(j)]
        if result['windows']!=archive_row['windows']:
            raise ValueError('Window count changed')
        if rows:
            ref = archive_row['rotation_deg']
            np.testing.assert_allclose([result['current']['mean'],result['earlier']['mean']],
                                       [ref['after'],ref['before']],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(result['improvement']['ci95'],ref['ci95'],atol=1.e-8,rtol=0.)
            result['comparison'] = compare_risk(rows,draws)
        report['all'].append(result)
        report['repeat'].append(measure([r for r in rows if r['repeated']],control,draws))
    return report


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v115']!=digest(robot.FROZEN):
        raise ValueError('Wrong V119 checkpoint or parent')
    baseline = controls()
    evidence = ['rollout.json','scores/sources.json','world/fit.json','world/weights.npz',
                'world/direct.json','world/direct.npz']
    for key,weights in (('fit','weights'),('direct','direct')):
        if read(root/'world'/f'{key}.json')['weights']!=digest(root/'world'/f'{weights}.npz'):
            raise ValueError('V119 training receipt mismatch')
    result = dict(bootstrap=BOOTSTRAP,seed=SEED,controls=baseline,
                  files={f:digest(root/f) for f in evidence})
    for block in TEST:
        result[block] = {}
        for mode in DESIGN[block][2]:
            source = rollout[block][mode]
            missing = observation_check(root,block,mode,source['cases'])
            if mode in ('v116','nospin'):
                report = baseline_panel(root,block,mode,source,archive,baseline)
                annotate(report)
                report['verification']['terminal_missing'] = missing
                result[block][mode] = report
                continue
            report,last = panel(root,block,mode,source,archive,baseline)
            annotate(report)
            warning_checks(root,block,mode,source['cases'],report['verification'])
            report['verification']['terminal_missing'] = missing
            result[block][mode] = report
            if block=='paired':
                result['four_steps'] = last
                result['by_action'] = by_action(root,last)
                cases = source['cases']
                draws = indices(cases)
                result['timing'] = spin_timing.audit(root,cases,draws)
                result['refresh'] = refresh(cases,draws)
                for m,r in zip(result['timing']['all'],report['all'],strict=True):
                    if m['windows']!=r['windows']:
                        raise ValueError('Missing temporal measurements')
    return result


def main(root=robot.ROOT,publish=False,figure=None,refresh_figure=None,momentum_figure=None):
    target = root/'uncertainty.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'V119 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3].get('current'))
    print('Peak momentum',result['timing']['all'][3].get('peak'))
    if figure:
        from .spin_figure import draw
        draw(result,figure)
    if refresh_figure:
        from .spin_figure import refresh as draw_refresh
        draw_refresh(result,refresh_figure)
    if momentum_figure:
        from .spin_figure import momentum
        momentum(result,momentum_figure)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--figure',type=Path)
    parser.add_argument('--refresh-figure',type=Path)
    parser.add_argument('--momentum-figure',type=Path)
    main(**vars(parser.parse_args()))
