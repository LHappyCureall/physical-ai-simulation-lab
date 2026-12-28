"""V112 angular forecast, timing and independent phase ablations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lateral_lab.spin_audit import by_action
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score_metrics import indices
from tandem_lab.spin_audit import panel
from vector_lab.spin_audit import refresh
from . import robot,spin,spin_fit,spin_timing
from .score_protocol import DESIGN,TEST


def controls():
    s,o,_,groups = spin_fit.records()
    fit,calib = groups['fit'],groups['calibration']
    y = spin_fit.errors(s['nominal'],s['actual'],spin.predict(spin.load(),s,o)['shift'])
    fixed = spin_fit.calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib])
    return [dict(rate=float((y[fit[:,j],j]>spin.TAIL).mean()),radius_deg=q['quantile'],layouts=q['layouts'])
            for j,q in enumerate(fixed)]


def annotate(report):
    """The shared V100 scorer labels its reference V95 and its challenger V98."""
    for row in report['all']:
        if row['windows']:
            q = row['comparison']
            baseline = q.pop('v95')
            baseline['brier_on_v111'] = baseline.pop('brier_on_v98')
            q['v106'] = baseline
            q['v111_bins'] = q.pop('v98_bins')


def warning_checks(root,block,mode,cases,checks):
    """Audit every winning command against an independently recomputed suffix."""
    peak = np.zeros(2)
    tally = {source:0 for source in ('ranked','shortcut','single')}
    flagged = tally.copy()
    for c in cases:
        log = read(root/block/c['split']/f"{mode}-{c['case']:03d}.json")
        for w in c['windows']:
            h = log['plans'][w['push']-1]['horizon']
            a = h.get('warning')
            if mode=='norisk':
                if a is not None:
                    raise ValueError('Unexpected winner risk in ablation')
                continue
            feasible = sum(f['feasible'] for f in h['finalists'])
            source = 'single' if feasible==1 else 'shortcut' if h['tandem']['world_skipped'] else 'ranked'
            if not a or a['source']!=source or feasible<1:
                raise ValueError('Unexpected warning source')
            tally[source] += 1
            flagged[source] += int(a['radius_deg']>=20. or a['tail_prob']>=.15)
            p,q = ([r[k] for k in ('radius_deg','tail_prob')] for r in (a,w['steps'][0]))
            np.testing.assert_allclose(p,q,atol=1.e-6,rtol=0.)
            peak = np.maximum(peak,abs(np.subtract(p,q)))
    expected = 0 if mode=='norisk' else checks['issued']
    if sum(tally.values())!=expected or tally['ranked']!=checks['online_matches']:
        raise ValueError('Mismatch between online and recorded forecasts')
    checks.update(winner=sum(tally.values()),warning_sources=tally,warning_flags=flagged,
                  max_winner_radius_deg=float(peak[0]),max_winner_tail_prob=float(peak[1]))


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v106']!=digest(robot.FROZEN):
        raise ValueError('Wrong V111 checkpoint or parent')
    baseline = controls()
    evidence = ['rollout.json','scores/sources.json','world/fit.json','world/weights.npz']
    result = dict(bootstrap=BOOTSTRAP,seed=SEED,controls=baseline,
                  files={f:digest(root/f) for f in evidence})
    for block in TEST:
        result[block] = {}
        for mode in DESIGN[block][2]:
            if mode=='v46':
                continue
            source = rollout[block][mode]
            report,last = panel(root,block,mode,source,archive,baseline)
            annotate(report)
            warning_checks(root,block,mode,source['cases'],report['verification'])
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
        compare(result,read(target),'V111 uncertainty')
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
