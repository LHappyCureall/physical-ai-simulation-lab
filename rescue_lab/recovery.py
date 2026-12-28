"""Count what happens after an empty contact search, using measured poses at 240 Hz."""
from argparse import ArgumentParser
from copy import deepcopy

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from passage_lab import servo
from pose_lab.audit import read,compare
from . import robot
from .score_protocol import verify_cases

ROOT = robot.ROOT


def fast(w):
    return w.get('radius_deg',0.)>=20. or w.get('tail_prob',0.)>=.15


def record(case,archive,root=ROOT):
    s,i,row = case['split'],case['case'],case['full']
    name = f'paired/{s}/full-{i:03d}'
    for ext in ('.npz','.json'):
        if digest(root/(name+ext))!=archive[name+ext]:
            raise ValueError('Wrong source trial')
    plans = read(root/(name+'.json'))['plans']
    with np.load(root/(name+'.npz'),allow_pickle=False) as z:
        ticks = z['ticks']
        points = z['state'][ticks,0,:2]
        mm = np.linalg.norm(points-z['goal'],axis=1)*1000.
        drift = np.linalg.norm(z['state'][:,1:,:2]-z['state'][0,1:,:2],axis=-1)
        peak = 1000.*np.maximum.accumulate(drift.max(axis=1))[ticks]
    np.testing.assert_allclose([mm[-1],peak[-1]],[row['final_mm'],row['peak_mm']],rtol=0.,atol=.002)
    calls = []
    for search in row['searches']:
        k = search['stroke']
        p = plans[k]
        h = p['horizon']
        w = h.get('warning',{})
        r = h.get('rescue',{})
        ok = bool(p['commands'])
        if bool(w)!=ok or bool(search.get('rescue'))!=bool(r) or ok!=bool(search['queue_length']):
            raise ValueError('Inconsistent recovery or risk log')
        if r and (any(a['feasible'] for a in r['primary']['finalists']) or r['success']!=ok):
            raise ValueError('Invalid recovery')
        if r and ok and (len(p['commands'])!=1 or h['body']!=0 or h['peak_mm']>20.):
            raise ValueError('Unchecked retry command')
        rate = servo.select('full',k,p)
        hz = 0. if rate is None else 7.5 if rate is servo.Sparse else 15.
        if p['requested_hz']!=hz:
            raise ValueError('Changed servo selection')
        # This fixed-plan contrast concerns the requested refresh rate alone.
        prior = deepcopy(p)
        prior['horizon'].pop('warning',None)
        prior['horizon'].pop('rescue',None)
        prior['horizon']['vector']['cautious'] = False
        extra = hz==15. and servo.select('full',k,prior) is servo.Sparse
        calls.append(dict(push=k+1,retry=bool(r),proposed=r.get('proposed',0),
                          retained=r.get('retained',0),issued=ok,requested_hz=hz,
                          accelerated=extra,prior_risk=h['vector']['cautious'],current_risk=fast(w),
                          source=w.get('source'),from_mm=float(mm[k]),to_mm=float(mm[k+int(ok)]),
                          before_drift_mm=float(peak[k]),after_drift_mm=float(peak[k+int(ok)])))
    return dict(split=s,case=i,calls=calls,final_mm=row['final_mm'],peak_mm=row['peak_mm'],
                joint=row['success'])


def summarize(rows):
    calls = [q for r in rows for q in r['calls']]
    retries = [q for q in calls if q['retry']]
    executed = [q for q in retries if q['issued']]
    changed = [r for r in rows if any(q['retry'] and q['issued'] for q in r['calls'])]
    flag = [q for q in calls if q['current_risk']]
    return dict(retries=len(retries),issued=len(executed),closer=sum(q['to_mm']<q['from_mm'] for q in executed),
                crossed=sum(q['before_drift_mm']<=20.<q['after_drift_mm'] for q in executed),
                mean_progress_mm=float(np.mean([q['from_mm']-q['to_mm'] for q in executed])) if executed else None,
                continued=len(changed),passed=sum(r['joint'] for r in changed),
                breached=sum(r['peak_mm']>20. for r in changed),
                forecasts=sum(q['issued'] for q in calls),warnings=len(flag),
                shortcut_warnings=sum(q['source']=='shortcut' for q in flag),
                single_warnings=sum(q['source']=='single' for q in flag),
                fast_requests=sum(q['requested_hz']==15. for q in calls),
                increased_requests=sum(q['accelerated'] for q in calls))


def audit(publish=False):
    dest = ROOT/'recovery.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    archive = read(ROOT/'scores/sources.json')
    cases = [record(c,archive) for c in study['cases']]
    totals = summarize(cases)
    proof = study['full']['recovery']
    for key,k in [('issued','issued'),('continued','continued'),('passed','passed'),
                  ('breached','breaches'),('retries','calls')]:
        if totals[key]!=proof[k]:
            raise ValueError('Different retry count')
    result = dict(summary=totals,cases=cases,
                  inputs={p:digest(ROOT/p) for p in ('scores/sources.json','scores/paired.json')})
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'Recovery')
    print(totals)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
