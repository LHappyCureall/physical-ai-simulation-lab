"""V120 audit of V116 and V120 terminal decisions and all-body tilt."""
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
from reserve_lab import reach
from reserve_lab.score import phases,timing
from . import robot,tip as guard,value
from .score_protocol import (DESIGN,FAMILIES,TEST,PHASES,early,tip,terminal120,interventions,legacy,paired_generation,targets,
                             recovery,release,screening,validate_record,verify_cases,verify_schedule)


def confirmed(pool,k,mode,weights,obs,goal,mu):
    """Use the verified nominal pose, without exposing the next measurement."""
    if mode=='v116' or not pool:
        return
    cmd = np.array([f['commands'][0] for f in pool])
    after = np.array([f['path'][0] for f in pool])
    risk,odds = guard.predict(weights['tip'],obs[k],cmd,after,np.float32(mu))
    np.testing.assert_allclose([f['finish120']['tip'] for f in pool],risk,atol=1.e-8,rtol=0.)
    np.testing.assert_allclose([f['finish120']['tilt_prob'] for f in pool],odds,atol=1.e-8,rtol=0.)
    if k<3 or mode=='noreturn':
        return
    expected = value.predict(weights['value'],obs[k],obs[0],goal,5-k,np.float32(mu),cmd,after)
    for field,key in [('success','success'),('return_value','return'),('miss_mm','miss_mm')]:
        actual = [f['finish120'][field] for f in pool]
        np.testing.assert_allclose(actual,expected[key],atol=1.e-8,rtol=0.)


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
            if not (k==3 and mode not in ('v116','noreturn') and primary['cap']==2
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


def tipping(row,z):
    """Tilt of each local upward axis. The phase at t-1 commands state t."""
    state,ticks = z['state'],z['ticks']
    quat = state[...,3:7].astype(float)
    norm = np.linalg.norm(quat,axis=-1)
    if not np.isfinite(quat).all() or np.any(abs(norm-1.)>1.e-5):
        raise ValueError('Invalid quaternion in all-tick tip check')
    angle = np.rad2deg(2*np.arctan2(np.hypot(quat[...,0],quat[...,1]),
                                     np.hypot(quat[...,2],quat[...,3])))
    for p,lo,hi in zip(row['strokes'],ticks[:-1],ticks[1:],strict=True):
        p.update(tilt_deg=angle[lo:hi+1].max(0).tolist(),settled_deg=angle[hi].tolist())
    early = np.flatnonzero(angle.max(1)>=45.)
    first = None
    if len(early):
        t = int(early[0])
        if t==0:
            raise ValueError('An object was already tilted at reset')
        body = int(angle[t].argmax())
        displacement = 1000*np.linalg.norm(state[t,:,:2].astype(float)-state[0,:,:2],axis=1)
        first = dict(tick=t,body=body,push=int(np.searchsorted(ticks,t)),phase=PHASES[z['phase'][t-1]],
                     angle_deg=float(angle[t,body]),drift_mm=float(displacement[body]),
                     neighbor_mm=float(displacement[1:].max()))
    row['tip'] = dict(peak_deg=angle.max(0).tolist(),end_deg=angle[-1].tolist(),first=first)


def annotate(row,plans,mode,goal,archive,*,net,inspect):
    lateral.annotate(row,plans,mode,goal,archive,net=net,inspect=inspect)
    with np.load(archive,allow_pickle=False) as data:
        z = {k:data[k] for k in ('state','ticks','phase','servo_delta')}
    phases(row,z)
    tipping(row,z)


def study(cases,modes):
    out = previous.study(cases,modes)
    for mode in modes:
        rows = [r[mode] for r in cases]
        timing(out[mode],rows)
        out[mode].update(screening=screening(rows,mode),recovery=recovery(rows),
                         early=early(rows),release=release(rows),tip=tip(rows),terminal120=terminal120(rows))
    if 'v116' in modes and 'full' in modes:
        out['paired']['v116_vs_full'].update(interventions=interventions(cases),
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
                   value=value.load(robot.VALUE),tip=guard.load(robot.TIP))
    validate = bind(review,net=second.load(robot.SECOND),weights=weights,layout=layout)
    inspect = bind(annotate,net=late.load(robot.SEED),inspect=validate)
    return lateral.evaluate(src,block,split,partial=partial,schedule=schedule,bench=robot,measure=study,
        inspect=inspect,select=servo.select,
        extra=dict(seed=robot.SEED,second=robot.SECOND,control=robot.CONTROL,basegen=robot.BASEGEN,
                   reach_model=robot.REACH,lift=robot.LIFT,value=robot.VALUE,tip=robot.TIP))


def evaluate_both(root,block):
    families,modes,_ = verify_schedule(robot,block)
    groups = {s:evaluate(Path(root)/block/s,block,s) for s in families}
    cases = [r for group in groups.values() for r in group.pop('cases')]
    result = dict(**study(cases,modes),cases=cases,cohorts=groups,stroke_budget=robot.BUDGET)
    verify_cases(result,block)
    return result


def independent():
    counts = robot.independence()
    if counts['v120']!=120 or counts['v120_gate']!=12:
        raise ValueError('Incorrect independent counts')
    return counts


def summarize(studies):
    summary = lateral.summarize(studies,bench=robot,design=DESIGN,counts=independent,
                                baseline='v116',target_fn=targets)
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
