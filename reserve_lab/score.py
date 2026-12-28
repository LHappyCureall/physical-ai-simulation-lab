"""V116 audit of fresh V112 and V116 executions, including every lift tick."""
from argparse import ArgumentParser
from functools import partial as bind
import json
from pathlib import Path

import numpy as np

from lateral_lab import learn as late, score as lateral
from passage_lab import score as common
from pose_lab.audit import read
from reach_lab import contact
from rescue_lab import learn, score as old
from tandem_lab import learn as second, score as previous
from unified_lab.arm_score import _scan
from . import reach,robot,servo
from .score_protocol import (DESIGN,FAMILIES,TEST,clocks,deadline,early,interventions,legacy,paired_generation,targets,
                             recovery,release,screening,validate_record,verify_cases,verify_schedule)


def review(s,p,mode,obs,goal,*,net,weights,layout):
    """Recompute proposals, V100 costs and V113 remaining-budget forecasts."""
    h,k = p['horizon'],s['stroke']
    key = legacy(mode)
    shadow = dict(p,horizon=dict(h,vector=dict(h['vector'],mode=key)))
    old.review(s,shadow,key,obs,goal,net=net,weights=weights,layout=layout)
    s['vector'] = h['vector']
    s['requested_hz'] = p['requested_hz']
    if s['queue_length']:
        chosen = h['finalists'][h['selected']]
        s['raw_first_peak_mm'] = max(r[0] for r in chosen['raw_peaks_mm'])
    if 'reserve' in h:
        s['reserve'] = h['reserve']
        for f,r in zip(h['finalists'],s['review'],strict=True):
            r['early'] = f['early']
        if 'rescue' in h:
            if h['rescue']['primary']['reserve']!=h['reserve']:
                raise ValueError('Changed the proactive search record during retry')
            before = h['rescue']['primary']['finalists']
            for f,r in zip(before,s['rescue']['primary']['review'],strict=True):
                r['early'] = f['early']
    validate_record(s,mode)
    if (q:=s.get('reserve')) and q['reach'] is not None:
        # The admission model receives the material estimator's float32 scalar.
        mu = np.float32(p['estimated_friction'])
        prior = reach.predict(weights['reach'],obs[k],obs[0],goal,5-k,mu)
        np.testing.assert_allclose([q['reach'][k] for k in prior],list(prior.values()),atol=1.e-9,rtol=0.)
        if q['active']:
            from .planner import bridges
            rays = bridges(obs[k],goal,contact.frame(obs[k],layout),mu,5-k,prior)
            if any(not np.any(np.all(np.isclose(rays,u,atol=1.e-8,rtol=0.),axis=1)) for u in q['candidates']):
                raise ValueError('Proactive push absent from the measured contact geometry')


def phases(row,z):
    """A phase tick t moves the objects from state t to state t+1."""
    xy = z['state'][:,1:,:2].astype(float)
    drift = 1000*np.linalg.norm(xy-xy[0],axis=-1).max(axis=1)
    phase,ticks = z['phase'],z['ticks']
    for p,lo,hi in zip(row['strokes'],ticks[:-1],ticks[1:],strict=True):
        q = phase[lo:hi]
        if (not len(q) or np.any(q[1:]<q[:-1]) or set(q)!=set(range(6))):
            raise ValueError('Missing or reordered physical phase')
        begin,end = lo+np.flatnonzero(q==3)[[0,-1]]
        p.update(through_push_mm=float(drift[lo:begin+1].max()),
                 lift_mm=float(drift[begin+1:end+2].max()),
                 after_lift_mm=float(drift[end+2:hi+1].max()))
    last = {}
    for f,u in zip(row['servo'],z['servo_delta'],strict=True):
        k = f['stroke']
        delta = float(1000*np.linalg.norm(u-last.get(k,0.)))
        f.update(lift=bool(phase[f['tick']]==3),changed=delta>1.e-6,change_mm=delta)
        last[k] = u


def annotate(row,plans,mode,goal,archive,*,net,inspect):
    lateral.annotate(row,plans,mode,goal,archive,net=net,inspect=inspect)
    with np.load(archive,allow_pickle=False) as z:
        phases(row,z)


def timing(data,rows):
    for clock,times in clocks(data,rows):
        if len(times)!=clock['decisions']:
            raise ValueError('Mismatched clock denominator')
        for k in list(clock):
            if k.startswith(('at_least_','under_','p95_under_')) or k.endswith('_200_ms'):
                del clock[k]
        clock.update(deadline(times))
    # Registration latency is covered by per-frequency frame checks.
    servo_time = data['servo']['registration_and_feedback']
    for name in list(servo_time):
        if name.endswith(('_150_ms','_200_ms')):
            del servo_time[name]


def study(cases,modes):
    out = previous.study(cases,modes)
    for mode in modes:
        rows = [r[mode] for r in cases]
        timing(out[mode],rows)
        out[mode].update(screening=screening(rows,mode),recovery=recovery(rows),
                         early=early(rows),release=release(rows))
    if 'v112' in modes and 'full' in modes:
        out['paired']['v112_vs_full'].update(interventions=interventions(cases),
                                              generation=paired_generation(cases))
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    src = Path(src)
    meta = read(src/'manifest.json')
    if meta['servo_fast_hz']!=30:
        raise ValueError('Wrong guarded cadence')
    layout = _scan(src/'scan.npz',meta['scan_sha256'])[2]
    weights = dict(model=learn.load(robot.MODEL),reach=reach.load(robot.REACH))
    validate = bind(review,net=second.load(robot.SECOND),weights=weights,layout=layout)
    inspect = bind(annotate,net=late.load(robot.SEED),inspect=validate)
    return lateral.evaluate(src,block,split,partial=partial,schedule=schedule,bench=robot,measure=study,
        inspect=inspect,select=servo.select,
        extra=dict(seed=robot.SEED,second=robot.SECOND,control=robot.CONTROL,basegen=robot.BASEGEN,
                   reach_model=robot.REACH,lift=robot.LIFT))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v116']!=120 or counts['v116_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    summary = lateral.summarize(studies,bench=robot,design=DESIGN,counts=independent,
                                baseline='v112',target_fn=targets)
    timing(summary['all_runs'],[r[m] for b in TEST for r in studies[b]['cases'] for m in DESIGN[b][2]])
    return summary


def audit(root,*,publish=False):
    return common.audit(root,publish=publish,evaluate_both=evaluate_both,summarize=summarize,
                        independence=independent)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--block',choices=DESIGN)
    cli.add_argument('--split',choices=FAMILIES)
    cli.add_argument('--partial',action='store_true',help='Inspect a completed shortened capture with a manifest')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if (args.publish and args.block) or (args.split and not args.block) or (args.partial and not args.split):
        cli.error('Choose --block [--split NAME [--partial]] for inspection or --publish for a full run')
    if args.split:
        src = args.root if (args.root/'manifest.json').exists() else args.root/args.block/args.split
        result = evaluate(src,args.block,args.split,partial=args.partial)
    elif args.block:
        result = evaluate_both(args.root,args.block)
    else:
        result = audit(args.root,publish=args.publish)
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases','cohorts')},allow_nan=False))
