"""Audit V98 interval coverage, rare events, momentum transfer and live predictions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from lateral_lab.spin_audit import by_action,extract,measure
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score_metrics import indices
from . import robot,spin,spin_fit,spin_impulse
from .score_protocol import DESIGN,TEST,uncertainty,reference_uncertainty


def controls():
    """Historical event frequencies and constant-width intervals for the V98 point forecasts."""
    s,groups = spin_fit.records()
    fit,calib = groups['fit'],groups['calibration']
    y = spin_fit.errors(s['nominal'],s['actual'],spin.predict(spin.load(),s)[0])
    fixed = spin_fit.calibration({k:s[k][calib] for k in ('layout','horizon')},y[calib])
    return [dict(rate=float((y[fit[:,j],j]>spin.TAIL).mean()),radius_deg=q['quantile'],layouts=q['layouts'])
            for j,q in enumerate(fixed)]


def bin_risk(p,events):
    """Reliability table with fixed probability bins shared across both models."""
    edges = np.array([0.,.025,.05,.1,.2,1.])
    b = np.searchsorted(edges[1:-1],p,side='right')
    return [dict(low=float(x),high=float(y),windows=int((b==i).sum()),
                 expected=float(p[b==i].sum()),events=int(events[b==i].sum()))
            for i,(x,y) in enumerate(zip(edges[:-1],edges[1:],strict=True))]


def compare_risk(rows,draws):
    """Compare both models against the same V98 >30° event and their own errors."""
    if not rows:
        return {}
    old = np.array([r['prior'] for r in rows])
    new = np.array([r['error'] for r in rows])
    a = np.array([r['prior_p'] for r in rows])
    b = np.array([r['p'] for r in rows])
    r = np.array([x['prior_radius'] for x in rows])
    if not (np.all((a>=0.)&(a<=1.)) and np.all((r>=0.)&(r<=180.))):
        raise ValueError('Invalid V95 probabilities or interval')
    index = np.array([row['index'] for row in rows])
    n = draws.shape[1]
    present = np.bincount(index,minlength=n)>0
    covered = present & (np.bincount(index,old>r,minlength=n)==0)
    diff = (a-(new>spin.TAIL))**2-(b-(new>spin.TAIL))**2
    sample = np.bincount(index,weights=diff,minlength=n)[draws].sum(1)
    counts = np.bincount(index,minlength=n)[draws].sum(1)
    ok = counts>0
    return dict(v95=dict(expected=float(a.sum()),covered_layouts=int(covered.sum()),
                         mean_radius_deg=float(r.mean()),brier=float(np.mean((a-(old>spin.TAIL))**2)),
                         brier_on_v98=float(np.mean((a-(new>spin.TAIL))**2)),
                         bins=bin_risk(a,old>spin.TAIL)),
                v98_bins=bin_risk(b,new>spin.TAIL),
                paired_brier_gain=float(diff.mean()),
                paired_ci95=np.percentile(sample[ok]/counts[ok],[2.5,97.5]).tolist())


def add_evidence(root,block,mode,cases,records,checks):
    seen = [0]*4
    skipped = 0
    for i,c in enumerate(cases):
        log = read(root/block/c['split']/f"{mode}-{c['case']:03d}.json")
        for win in c['windows']:
            h = log['plans'][win['push']-1]['horizon']
            if h['tandem'].get('world_skipped',False):
                skipped += 1
                for row in h['lateral']['rows']:
                    if row['radius_deg'] is not None or row['tail_prob'] is not None or row['world_m']!=0.:
                        raise ValueError('Skipped estimate carries a prediction')
            for j,s in enumerate(win['steps']):
                r = records[j][seen[j]]
                if (r['index'],r['push'])!=(i,win['push']):
                    raise ValueError('Mismatched V95 prediction')
                r.update(prior_radius=s['radius_reference_deg'],prior_p=s['tail_reference_prob'])
                seen[j] += 1
    checks.update(skipped=skipped,issued=seen[0])


def panel(root,block,mode,source,archive,baseline):
    cases = source['cases']
    compare(uncertainty(cases),source['uncertainty'],'Uncertainty')
    compare(reference_uncertainty(cases),source['uncertainty_reference'],'Reference uncertainty')
    records,checks = extract(root,block,mode,cases,archive)
    add_evidence(root,block,mode,cases,records,checks)
    draws = indices(cases)
    report = dict(verification=checks,all=[],repeat=[])
    for h,(rows,old) in enumerate(zip(records,baseline,strict=True),1):
        info = measure(rows,old,draws)
        archived = source['reference']['all'][str(h)]
        if info['windows']!=archived['windows']:
            raise ValueError('Window count changed')
        if rows:
            ref = archived['rotation_deg']
            np.testing.assert_allclose([info['current']['mean'],info['earlier']['mean']],
                                       [ref['after'],ref['before']],atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(info['improvement']['ci95'],ref['ci95'],atol=1.e-8,rtol=0.)
            info['comparison'] = compare_risk(rows,draws)
        report['all'].append(info)
        report['repeat'].append(measure([r for r in rows if r['repeated']],old,draws))
    return report,records[-1]


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v95']!=digest(robot.FROZEN):
        raise ValueError('Wrong angular model')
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
            result[block][mode] = report
            if block=='paired':
                result['four_steps'] = last
                result['by_action'] = by_action(root,last)
                cases = source['cases']
                result['momentum'] = spin_impulse.audit(root,cases,indices(cases))
                for m,r in zip(result['momentum']['all'],report['all'],strict=True):
                    if m['windows']!=r['windows']:
                        raise ValueError('Missing momentum measurements')
    return result


def main(root=robot.ROOT,publish=False,figure=None):
    target = root/'uncertainty.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'V98 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3].get('current'))
    print('Spin profile',result['momentum']['all'][3].get('spin_profile'))
    if figure:
        from .spin_figure import draw
        draw(result,figure)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--figure',type=Path)
    main(**vars(parser.parse_args()))
