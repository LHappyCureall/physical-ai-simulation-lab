"""Independent layout-level validation of V95 tail scores and angular intervals."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from continual_lab.score_events import contact_count
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import BOOTSTRAP,SEED
from pose_lab.audit import read,compare
from refine_lab.score_metrics import indices
from . import robot,spin,spin_fit
from .score_protocol import DESIGN,TEST,roster,uncertainty


def controls():
    """An event frequency and a constant radius per horizon using only older episodes."""
    data = spin_fit.records()
    net = spin.load()
    risks = []
    for name in ('fit','calibration'):
        x = data[name]
        shift,risk = spin.basis(net,x['odd'],x['even'])
        correction,_,_ = spin.update(net,shift,risk,x['horizon'])
        errors = spin_fit.errors(x['nominal'],x['truth'],correction)
        if name=='fit':
            for h in range(4):
                y = errors[x['horizon']==h]
                risks.append(float((y>spin.TAIL).mean()))
        else:
            calib = spin_fit.calibration(x,errors)
    return [dict(rate=p,radius_deg=r['quantile'],layouts=r['layouts'])
            for p,r in zip(risks,calib,strict=True)]


def extract(root,block,mode,cases,sources):
    """Link each horizon to measured contact windows and pre-dispatch forecasts."""
    if [(c['split'],c['case']) for c in cases]!=roster(block):
        raise ValueError('Incomplete or reordered angular study')
    records = [[] for _ in range(4)]
    matched,discrepancy = 0,np.zeros(2)
    for i,c in enumerate(cases):
        stem = root/block/c['split']/f"{mode}-{c['case']:03d}"
        for ext in ('.json','.npz'):
            path = stem.with_suffix(ext)
            if digest(path)!=sources[path.relative_to(root).as_posix()]:
                raise ValueError('Changed trajectory')
        log = read(stem.with_suffix('.json'))
        if (log['case'],log['split'],log['mode'])!=(c['case'],c['split'],mode):
            raise ValueError('Wrong trial')
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            t,contact = z['ticks'],z['contact']
            onsets = [contact_count(contact[a:b]) for a,b in zip(t[:-1],t[1:],strict=True)]
            np.testing.assert_array_equal(t,log['ticks'])
            np.testing.assert_array_equal(z['actions'],log['actions'])
        if [w['push'] for w in c['windows']]!=list(range(2,len(onsets)+1)):
            raise ValueError('Wrong sequence origins')
        for win in c['windows']:
            j = win['push']-1
            h = log['plans'][j]['horizon']
            fees = h['lateral']['rows'][h['selected']]
            if len(win['steps'])!=len(onsets)-j:
                raise ValueError('Wrong forecast length')
            for k,r in enumerate(win['steps']):
                contacts = onsets[j:j+k+1]
                if (r['horizon']!=k+1 or r['contact_strokes']!=sum(n>0 for n in contacts)
                        or r['onsets']!=sum(contacts)):
                    raise ValueError('Wrong contact membership')
                if not k and fees['radius_deg'] is not None:
                    # MPC evaluates an entire queue. The offline suffix often
                    # diverges after its first command, which must not change
                    # the uncertainty of the shared first step.
                    a,b = [[row[key] for key in ('radius_deg','tail_prob')] for row in (fees,r)]
                    np.testing.assert_allclose(a,b,rtol=0.,atol=1.e-5)
                    discrepancy = np.maximum(discrepancy,np.abs(np.subtract(a,b)))
                    matched += 1
                records[k].append(dict(index=i,split=c['split'],case=c['case'],push=j+1,
                                        repeated=r['contact_strokes']>=2,prior=r['rotation_reference_deg'],
                                        error=r['rotation_after_deg'],radius=r['radius_deg'],p=r['tail_prob']))
    return records,dict(online_matches=matched,max_abs_radius_deg=float(discrepancy[0]),
                        max_abs_tail_prob=float(discrepancy[1]))


def interval(values):
    valid = np.asarray(values)
    return np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None


def measure(records,control,draws):
    if not records:
        return dict(windows=0,layouts=0)
    rows = np.array([[x[k] for k in ('prior','error','radius','p')] for x in records])
    if not np.isfinite(rows).all() or np.any(rows<0) or (rows[:,:3]>180.00001).any() or (rows[:,3]>1.).any():
        raise ValueError('Invalid angular uncertainty or error')
    a,b,r,p = rows.T
    extreme = b>spin.TAIL
    brier = (p-extreme)**2
    brier0 = (control['rate']-extreme)**2
    idx = np.array([z['index'] for z in records])
    n = draws.shape[1]
    counts = np.bincount(idx,minlength=n)
    present = counts>0
    def bootstrap(values,den):
        totals = den[draws].sum(1)
        valid = totals>0
        return interval(values[draws].sum(1)[valid]/totals[valid])
    def angular_band(radius):
        covered = b<=radius
        complete = present & (np.bincount(idx,~covered,minlength=n)==0)
        return dict(mean_radius_deg=float(np.mean(radius)),covered_windows=int(covered.sum()),
                    covered_layouts=int(complete.sum()),layout_rate=float(complete.sum()/present.sum()),
                    layout_ci95=bootstrap(complete,present),extreme_inside=int((covered & extreme).sum()))
    def metric(x):
        by_layout = np.bincount(idx,weights=x,minlength=n)
        return dict(mean=float(x.mean()),ci95=bootstrap(by_layout,counts))
    # Intervals evaluate the same SO(3) point estimate. Only their radii change.
    return dict(windows=len(a),layouts=int(present.sum()),radius=angular_band(r),
                constant=angular_band(np.full_like(r,control['radius_deg'])),
                earlier=metric(a),current=metric(b),improvement=metric(a-b),
                prior_tail=int((a>spin.TAIL).sum()),extreme=int(extreme.sum()),
                caught=int(((a>spin.TAIL)&~extreme).sum()),introduced=int(((a<=spin.TAIL)&extreme).sum()),
                expected=float(p.sum()),brier=metric(brier),baseline_brier=metric(brier0),
                brier_gain=metric(brier0-brier),p95_deg=float(np.percentile(b,95)))


def by_action(root,rows):
    """Exploratory groups only. The controller chose its own actions on each layout."""
    groups = {k:[] for k in ('second_target','second_neighbor','side_used','side_unused')}
    for r in rows:
        f = root/'paired'/r['split']/f"full-{r['case']:03d}.json"
        queues = [p['horizon'] for p in read(f)['plans'][1:5]]
        if r['push']!=2 or len(queues)!=4:
            raise ValueError('Expected a complete four-command suffix')
        chosen = [h['finalists'][h['selected']] for h in queues]
        groups['second_neighbor' if chosen[0]['body'] else 'second_target'].append(r)
        side = any(f.get('side') for f in chosen[1:])
        groups['side_used' if side else 'side_unused'].append(r)
    return {k:dict(indices=[r['index'] for r in g],layouts=len(g),
                   mean_deg=float(np.mean([r['error'] for r in g])) if g else None,
                   extreme=sum(r['error']>spin.TAIL for r in g),
                   expected=sum(r['p'] for r in g),
                   covered=sum(r['error']<=r['radius'] for r in g)) for k,g in groups.items()}


def score(root):
    rollout = read(root/'rollout.json')
    archive = read(root/'scores/sources.json')
    if rollout['weights']!=digest(robot.WORLD) or rollout['v90']!=digest(robot.FROZEN):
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
            cases = source['cases']
            compare(uncertainty(cases),source['uncertainty'],'Uncertainty')
            records,checks = extract(root,block,mode,cases,archive)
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
                report['all'].append(info)
                report['repeat'].append(measure([r for r in rows if r['repeated']],old,draws))
            result[block][mode] = report
            if block=='paired':
                result['four_steps'] = records[-1]
                result['exploratory'] = by_action(root,records[-1])
    return result


def main(root=robot.ROOT,publish=False,figure=None):
    target = root/'uncertainty.json'
    if publish and target.exists():
        raise FileExistsError(target)
    result = score(root)
    if publish:
        save(target,result)
    else:
        compare(result,read(target),'V95 uncertainty')
    print('Matched online forecasts',result['paired']['full']['verification'])
    print('Four steps',result['paired']['full']['all'][3])
    if figure:
        from .spin_figure import draw
        draw(result,figure)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    parser.add_argument('--figure',type=Path)
    main(**vars(parser.parse_args()))
