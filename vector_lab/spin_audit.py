"""V104 independent audit of V98/V102 on the same paths, including sign ablations."""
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
from . import robot,spin,spin_fit,spin_modes
from .score_protocol import DESIGN,TEST


def controls():
    s,groups = spin_fit.records()
    fit,calib = groups['fit'],groups['calibration']
    y = spin_fit.errors(s['nominal'],s['actual'],spin.predict(spin.load(),s)['shift'])
    fixed = spin_fit.calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib])
    return [dict(rate=float((y[fit[:,j],j]>spin.TAIL).mean()),radius_deg=q['quantile'],layouts=q['layouts'])
            for j,q in enumerate(fixed)]


def annotate(report):
    """The shared V100 scorer labels its reference V95 and its challenger V98."""
    for row in report['all']:
        if row['windows']:
            q = row['comparison']
            baseline = q.pop('v95')
            baseline['brier_on_v102'] = baseline.pop('brier_on_v98')
            q['v98'] = baseline
            q['v102_bins'] = q.pop('v98_bins')


def refresh(cases,draws):
    """Hold the last measured pose and issued commands fixed while moving the start."""
    rows = []
    for i,c in enumerate(cases):
        windows = c['windows']
        if len(windows)!=4:
            continue
        if [(w['push'],len(w['steps'])) for w in windows]!=[(2,4),(3,3),(4,2),(5,1)]:
            raise ValueError('Unmatched command suffixes')
        rows.append(dict(index=i,split=c['split'],case=c['case'],
                         forecasts_deg=[w['steps'][-1]['rotation_after_deg'] for w in windows]))
    if not rows:
        return dict(layouts=0)
    values = np.array([r['forecasts_deg'] for r in rows])
    n = draws.shape[1]
    ids = np.array([r['index'] for r in rows])
    counts = np.bincount(ids,minlength=n)[draws].sum(1)
    summaries = []
    for j,y in enumerate(values.T):
        gain = values[:,0]-y
        totals = np.bincount(ids,weights=gain,minlength=n)[draws].sum(1)
        sample = totals[counts>0]/counts[counts>0]
        summaries.append(dict(start_push=2+j,mean_deg=float(y.mean()),below_ten=int((y<10.).sum()),
                              extreme=int((y>spin.TAIL).sum()),gain_deg=float(gain.mean()),
                              gain_ci95=np.percentile(sample,[2.5,97.5]).tolist()))
    return dict(layouts=len(rows),by_start=summaries,rows=rows)


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v98']!=digest(robot.FROZEN):
        raise ValueError('Wrong V102 checkpoint or parent')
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
            result[block][mode] = report
            if block=='paired':
                result['four_steps'] = last
                result['by_action'] = by_action(root,last)
                cases = source['cases']
                draws = indices(cases)
                result['momentum'] = spin_modes.audit(root,cases,draws)
                result['refresh'] = refresh(cases,draws)
                for m,r in zip(result['momentum']['all'],report['all'],strict=True):
                    if m['windows']!=r['windows']:
                        raise ValueError('Missing momentum measurements')
    return result


def main(root=robot.ROOT,publish=False,figure=None,refresh_figure=None):
    target = root/'uncertainty.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'V102 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3].get('current'))
    print('Direction errors',result['momentum']['all'][3].get('misclassification'))
    if figure:
        from .spin_figure import draw
        draw(result,figure)
    if refresh_figure:
        from .spin_figure import refresh as draw_refresh
        draw_refresh(result,refresh_figure)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--figure',type=Path)
    parser.add_argument('--refresh-figure',type=Path)
    main(**vars(parser.parse_args()))
