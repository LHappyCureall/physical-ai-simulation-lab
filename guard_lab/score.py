"""V124 all-tick drift, early risk and matched physical interventions."""
from argparse import ArgumentParser
from functools import partial as bind
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from finale_lab import tip as guard,value
from finale_lab.score import annotate as parent_annotate,confirmed
from lateral_lab import learn as late, score as lateral
from passage_lab import score as common
from pose_lab.audit import read
from refine_lab.score_metrics import indices
from reach_lab import contact
from rescue_lab import learn, score as old
from reserve_lab import reach
from reserve_lab.score import timing
from tandem_lab import learn as second, score as previous
from unified_lab.arm_score import _scan
from . import early as risk,robot
from .score_protocol import (
    DESIGN, FAMILIES, TEST, active, attribution, early, early_crossing, effects, exposure, interventions, legacy,
    paired_generation, recovery, release, screening, targets, terminal120,
    tip, validate_record, verify_cases, verify_schedule)


def confirm_guard(finalists,reviewed,k,mode,weights,obs,goal,mu):
    """Rebuild every estimate from the state at planning, including rejected candidates."""
    expected = active(mode,k)
    if any(('early124' in f)!=expected for f in finalists):
        raise ValueError('Wrong early contact policy or push')
    if expected and finalists:
        reconstructed = [dict(f,cost_m=0.) for f in finalists]
        risk.price(reconstructed,weights['early'],obs[k],obs[0],goal,5-k,np.float32(mu),mode)
        for f,check,row in zip(finalists,reconstructed,reviewed,strict=True):
            a = f['early124']
            b = check['early124']
            if set(a)!=set(b) or a['alarm'] is not b['alarm']:
                raise ValueError('Invalid early forecast schema or threshold')
            np.testing.assert_allclose([a[key] for key in b],[b[key] for key in b],
                                       atol=1.e-8,rtol=0.)
            row['early124'] = a


def review(s,p,mode,obs,goal,*,net,weights,layout):
    """Recompute proposals, V100 costs and V113 remaining-budget forecasts."""
    h,k = p['horizon'],s['stroke']
    key = legacy(mode)
    shadow = dict(p,horizon=dict(h,vector=dict(h['vector'],mode=key)))
    retry = h.get('rescue')
    stage = s['stage']
    if retry:
        primary = retry['primary']
        if primary['cap']!=h['cap']:
            # A rejected joint search can fall back to one short push. V112
            # validates its vector budget against the initial horizon.
            if not (k==3 and primary['cap']==2
                    and primary['stage']=='align' and h['cap']==1 and retry['retained']):
                raise ValueError('Unexpected depth change during retry')
            shadow['horizon'].update(stage=primary['stage'],cap=primary['cap'])
            s['stage'] = primary['stage']
    old.review(s,shadow,key,obs,goal,net=net,weights=weights,layout=layout)
    s['stage'] = stage
    if retry:
        s['rescue']['primary'].update(stage=primary['stage'],cap=primary['cap'])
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
    if 'terminal120' in h:
        s['terminal120'] = h['terminal120']
        s['cap'] = h['cap']
        if k==3 and s['queue_length']==2:
            s['continuation'] = p['commands'][1]
        confirmed(h['finalists'],k,mode,weights,obs,goal,p['estimated_friction'])
        for f,r in zip(h['finalists'],s['review'],strict=True):
            r.update(finish120=f['finish120'],depth=len(f['commands']))
        if 'rescue' in h:
            before = h['rescue']['primary']
            s['rescue']['primary']['terminal120'] = before['terminal120']
            confirmed(before['finalists'],k,mode,weights,obs,goal,p['estimated_friction'])
            for f,r in zip(before['finalists'],s['rescue']['primary']['review'],strict=True):
                r.update(finish120=f['finish120'],depth=len(f['commands']))
    confirm_guard(h['finalists'],s['review'],k,mode,weights,obs,goal,p['estimated_friction'])
    if retry:
        confirm_guard(primary['finalists'],s['rescue']['primary']['review'],k,mode,weights,
                      obs,goal,p['estimated_friction'])
    if active(mode,k) and s['queue_length']:
        s['guard124'] = attribution(s,mode)
    validate_record(s,mode)
    if (q:=s.get('reserve')) and q['reach'] is not None:
        # The admission model receives the material estimator's float32 scalar.
        mu = np.float32(p['estimated_friction'])
        prior = reach.predict(weights['reach'],obs[k],obs[0],goal,5-k,mu)
        np.testing.assert_allclose([q['reach'][k] for k in prior],list(prior.values()),atol=1.e-9,rtol=0.)
        if q['active']:
            from reserve_lab.planner import bridges
            rays = bridges(obs[k],goal,contact.frame(obs[k],layout),mu,5-k,prior)
            if any(not np.any(np.all(np.isclose(rays,u,atol=1.e-8,rtol=0.),axis=1)) for u in q['candidates']):
                raise ValueError('Proactive push absent from the measured contact geometry')


def brake_frames(z,row,plans,mode):
    """Substitute the old 30 Hz guard on each alarm frame, holding the previous applied offset fixed."""
    from . import servo
    from reserve_lab.servo import Guard
    for s in row['searches']:
        if 'guard124' not in s:
            continue
        first = s['review'][s['selected_index']]
        if not first['early124']['alarm']:
            continue
        k = s['stroke']
        plan = plans[k]
        actual = servo.select(mode,k,plan)
        base = Guard(True,bool(first['body']))
        cmd = z['actions'][k]
        axis = cmd[2:4]-cmd[:2]
        axis = axis/np.linalg.norm(axis)
        lo,hi = z['ticks'][k:k+2]
        start = int(lo+np.flatnonzero(z['phase'][lo:hi]==2)[0])
        previous = np.zeros(2)
        ids = [i for i,f in enumerate(row['servo']) if f['stroke']==k]
        for i,t in zip(ids,base.schedule(cmd),strict=True):
            frame = row['servo'][i]
            if frame['tick']!=start+t or z['servo_ticks'][i]!=start+t:
                raise ValueError('Missing 30 Hz observation for braking')
            args = (z['servo_pose'][i],z['observed'][k],z['observed'][0],z['goal'],
                    cmd,np.asarray(plan['predicted'][0]),t,previous)
            reference = base.feedback(*args)
            applied = actual.feedback(*args)
            np.testing.assert_allclose(applied,z['servo_delta'][i],atol=1.e-8,rtol=0.)
            # An active clamp can also rescale a lateral component to enforce the norm bound.
            amount = float(1000.*((reference-applied)@axis))
            frame['brake_mm'] = amount if abs(amount)>1.e-6 else 0.
            previous = z['servo_delta'][i]


def annotate(row,plans,mode,goal,archive,*,net,inspect):
    parent_annotate(row,plans,mode,goal,archive,net=net,inspect=inspect)
    if any(s['queue_length'] and 'guard124' in s
           and s['review'][s['selected_index']]['early124']['alarm'] for s in row['searches']):
        with np.load(archive,allow_pickle=False) as data:
            z = {k:data[k] for k in ('phase','ticks','actions','goal','observed','servo_ticks',
                                     'servo_pose','servo_delta')}
        brake_frames(z,row,plans,mode)


def study(cases,modes):
    out = previous.study(cases,modes)
    for mode in modes:
        rows = [r[mode] for r in cases]
        timing(out[mode],rows)
        out[mode].update(screening=screening(rows,mode),recovery=recovery(rows),
                         early=early(rows),guard124=effects(rows),release=release(rows),tip=tip(rows),terminal120=terminal120(rows))
    draws = indices(cases)
    for a,b in combinations(modes,2):
        contrast = exposure(cases,a,b)
        delta = np.array([int(early_crossing(c[a]))-int(early_crossing(c[b])) for c in cases])
        contrast['ci95'] = common._interval(delta[draws].mean(1))
        out['paired'][a+'_vs_'+b]['early_breach'] = contrast
    if 'v120' in modes and 'full' in modes:
        out['paired']['v120_vs_full'].update(interventions=interventions(cases),
                                              generation=paired_generation(cases))
    return out


def evaluate(src,block,split,*,partial=False,schedule=verify_schedule):
    from . import servo
    src = Path(src)
    meta = read(src/'manifest.json')
    if meta['servo_fast_hz']!=30:
        raise ValueError('Wrong guarded cadence')
    layout = _scan(src/'scan.npz',meta['scan_sha256'])[2]
    weights = dict(model=learn.load(robot.MODEL),reach=reach.load(robot.REACH),
                   value=value.load(robot.VALUE),tip=guard.load(robot.TIP),
                   early=risk.load(robot.EARLY))
    validate = bind(review,net=second.load(robot.SECOND),weights=weights,layout=layout)
    inspect = bind(annotate,net=late.load(robot.SEED),inspect=validate)
    return lateral.evaluate(src,block,split,partial=partial,schedule=schedule,bench=robot,measure=study,
        inspect=inspect,select=servo.select,
        extra=dict(seed=robot.SEED,second=robot.SECOND,control=robot.CONTROL,basegen=robot.BASEGEN,
                   reach_model=robot.REACH,lift=robot.LIFT,value=robot.VALUE,tip=robot.TIP,
                   early=robot.EARLY,regress=robot.REGRESS))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v124']!=120 or counts['v124_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    summary = lateral.summarize(studies,bench=robot,design=DESIGN,counts=independent,
                                baseline='v120',target_fn=targets)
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
