"""V124. Check the V123 specialist on unseen command sequences."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lateral_lab.spin_audit import by_action
from finale_lab.spin_audit import observation_check,baseline_panel
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score_metrics import indices
from rescue_lab.spin_audit import warning_checks
from tandem_lab.spin_audit import panel
from vector_lab.spin_audit import refresh
from . import robot,spin,spin_fit,spin_timing
from .score_protocol import DESIGN,TEST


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
            baseline['brier_on_v123'] = baseline.pop('brier_on_v98')
            q['v119'] = baseline
            q['v123_bins'] = q.pop('v98_bins')


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v119']!=digest(robot.FROZEN):
        raise ValueError('Wrong V123 checkpoint or parent')
    baseline = controls()
    evidence = ['rollout.json','scores/sources.json','world/fit.json','world/weights.npz',
                'world/uniform.json','world/uniform.npz','world/calibration.json','world/calibration.npz']
    for key,weights in (('fit','weights'),('uniform','uniform')):
        if read(root/'world'/f'{key}.json')['weights']!=digest(root/'world'/f'{weights}.npz'):
            raise ValueError('V123 training receipt mismatch')
    if read(root/'world/calibration.json')['archive']!=digest(root/'world/calibration.npz'):
        raise ValueError('V123 calibration receipt mismatch')
    result = dict(bootstrap=BOOTSTRAP,seed=SEED,controls=baseline,
                  files={f:digest(root/f) for f in evidence})
    for block in TEST:
        result[block] = {}
        for mode in DESIGN[block][2]:
            source = rollout[block][mode]
            missing = observation_check(root,block,mode,source['cases'])
            if mode in ('v120','nospin'):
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
        compare(result,read(target),'V123 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3].get('current'))
    print('One-step tilt',result['timing']['all'][0].get('tilt'))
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
