"""Audit neighbor movement and requested servo offsets around paddle release."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot,servo


def tilt(q):
    """Angle of local up against world up for a batch of XYZW quaternions."""
    norm = (q*q).sum(axis=-1)
    if not np.isfinite(q).all() or np.any(abs(norm-1.)>1.e-4):
        raise ValueError('Invalid orientation')
    return np.rad2deg(2.*np.arcsin(np.sqrt(np.clip((q[...,:2]**2).sum(-1)/norm,0.,1.))))


def trajectory(folder,mode,index):
    """Times are relative to the start of lift. Position t precedes setpoint t."""
    stem = folder/f'{mode}-{index:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['split'],log['case'],log['mode'])!=(folder.name,index,mode):
        raise ValueError('Mismatched trace')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as raw:
        z = {k:raw[k] for k in ('ticks','phase','state','observed','actions','goal',
                                  'servo_ticks','servo_delta','servo_pose')}
    pos = z['state'][:,1:,:2].astype(float)
    angles = tilt(z['state'][:,1:,3:7].astype(float))
    by_body = 1000*np.linalg.norm(pos-pos[0],axis=2)
    drift = by_body.max(1)
    goals = 1000*np.linalg.norm(z['state'][:,0,:2].astype(float)-z['goal'],axis=1)
    rows = []
    for k,cmd in enumerate(z['actions']):
        lo,hi = z['ticks'][k:k+2]
        plan = log['plans'][k]
        phase = z['phase'][lo:hi]
        push = np.flatnonzero(phase==2)+lo
        lifting = np.flatnonzero(phase==3)+lo
        cut,end = int(lifting[0]),int(lifting[-1]+1)
        if push[-1]+1!=cut or len(lifting)!=end-cut:
            raise ValueError('Missing push/lift boundary')
        ids = np.where((z['servo_ticks']>=lo)&(z['servo_ticks']<hi))[0]
        policy = servo.select(mode,k,plan)
        guarded = getattr(policy,'include_lift',False)
        expected = [] if policy is None else [push[0]+t for t in policy.schedule(cmd)]
        if (z['servo_ticks'][ids].tolist()!=expected or
                plan.get('requested_hz',0.)!=servo.frequency(policy)):
            raise ValueError('Incorrect camera schedule')
        direction = cmd[2:4]-cmd[:2]
        direction = direction/np.linalg.norm(direction)
        previous = np.zeros(2)
        frames = []
        for i,t in zip(ids,expected,strict=True):
            pose = z['servo_pose'][i]
            reset = z['observed'][0]
            delta = policy.feedback(pose,z['observed'][k],reset,z['goal'],cmd,
                                    np.asarray(plan['predicted'][0]),t-push[0],previous)
            actual = z['servo_delta'][i]
            np.testing.assert_allclose(delta,actual,atol=1.e-8,rtol=0.)
            change = float(1000*np.linalg.norm(actual-previous))
            if t>=cut and (not guarded or (actual-previous)@direction>1.e-8):
                raise ValueError('Unexpected release correction')
            visible = np.isfinite(pose[1:]).all(1)
            obs = 1000*np.linalg.norm(pose[1:,:2]-reset[1:,:2],axis=1)
            frames.append(dict(t=int(t-cut),visible=int(visible.sum()),
                               seen_mm=float(obs[visible].max()) if visible.any() else None,
                               axial_mm=float(1000*actual@direction),change_mm=change))
            previous = actual
        through = float(drift[lo:cut+1].max())
        lift = float(drift[cut+1:end+1].max())
        hits = np.flatnonzero(drift[lo:hi+1]>20.)
        peak_at = int(lo+np.argmax(drift[lo:hi+1]))
        phase_ticks = np.arange(push[0],end+1)
        h = plan.get('horizon',{})
        winner = h['finalists'][h['selected']] if k else None
        q = h.get('reserve',{})
        lost = np.flatnonzero(~np.isfinite(z['observed'][k+1]).all(1)).tolist()
        rows.append(dict(tilt_deg=angles[lo:hi+1].max(0).tolist(),settled_deg=angles[hi].tolist(),
                         missing=lost,push=k+1,body=int(h['body']) if k else 0,guarded=guarded,
                         finish=winner.get("finish120") if winner else None,
                         joint=h.get("terminal120",{}).get("joint",False),
                         active=q.get('active',False),early=q.get('selected',False),
                         retry='rescue' in h,forecast=q.get('reach'),
                         hz=plan.get('requested_hz',0.),frames=frames,
                         first_raw_mm=max(lane[0] for lane in winner['raw_peaks_mm']) if k else None,
                         queue_bound_mm=h['peak_mm'] if k else None,
                         before_mm=float(goals[lo]),after_mm=float(goals[hi]),
                         push_mm=through,lift_mm=lift,growth_mm=max(0.,lift-through),
                         peak_mm=float(drift[peak_at]),peak_tick=int(peak_at-cut),
                         first_crossing=int(lo+hits[0]-cut) if len(hits) and drift[:lo+1].max()<=20. else None,
                         start=int(push[0]-cut),end=int(end-cut),
                         curve=by_body[phase_ticks].round(3).tolist()))
    if sum(len(r['frames']) for r in rows)!=len(z['servo_ticks']):
        raise ValueError('Incomplete feedback trace')
    return dict(status=log['status'],max_tilt_deg=float(angles.max()),
                end_tilt_deg=float(angles[-1].max()),
                ok=bool(goals[-1]<=10. and drift.max()<=20.),steps=rows,
                final_mm=float(goals[-1]),peak_mm=float(drift.max()))


def measure(cases,mode):
    rows = [step for c in cases for step in c[mode]['steps'][1:]]
    release = [f for r in rows for f in r['frames'] if f['t']>=0]
    changed = [r for r in rows if any(f['change_mm']>1.e-6 and f['t']>=0 for f in r['frames'])]
    when = Counter('push_or_before' if r['first_crossing']<=0 else
                    'lift' if r['first_crossing']<=r['end'] else 'after'
                    for c in cases for r in c[mode]['steps'] if r['first_crossing'] is not None)
    if sum(when.values())!=sum(c[mode]['peak_mm']>20. for c in cases):
        raise ValueError('Breach accounting')
    tilted = [c for c in cases if c[mode]['max_tilt_deg']>=45.]
    missing = [c for c in cases if c[mode]['status']=='lost pose']
    return dict(tilted=len(tilted),tilted_passes=sum(c[mode]['ok'] for c in tilted),
                tilted_at_end=sum(c[mode]['end_tilt_deg']>=45. for c in cases),
                pose_stops=len(missing),tilt_and_stop=sum(c[mode]['max_tilt_deg']>=45. for c in missing),
                calls=len(rows),guarded=sum(r['guarded'] for r in rows),
                rates=dict(Counter(str(r['hz']) for r in rows)),crossings=dict(when),
                release_frames=len(release),release_changed=sum(f['change_mm']>1.e-6 for f in release),
                release_changed_actions=len(changed),
                release_both_visible=sum(f['visible']==2 for f in release),
                mean_growth_mm=float(np.mean([r['growth_mm'] for r in rows])),
                p95_growth_mm=float(np.percentile([r['growth_mm'] for r in rows],95)))


def audit(root=robot.ROOT,block='paired'):
    modes,splits,_ = robot.protocol(block)
    cases = []
    for split,(_,n,*_) in splits.items():
        folder = root/block/split
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Incomplete trial block')
        for i in range(n):
            cases.append(dict(split=split,case=i,**{m:trajectory(folder,m,i) for m in modes}))
    summary = {m:measure(cases,m) for m in modes}
    if block!='gate':
        scores = read(root/'scores'/(block+'.json'))
        for r,s in zip(cases,scores['cases'],strict=True):
            if (r['split'],r['case'])!=(s['split'],s['case']):
                raise ValueError('Order differs from scoring')
            for m in modes:
                q = r[m]
                if (q['ok']!=s[m]['success'] or abs(q['peak_mm']-s[m]['peak_mm'])>1.e-5 or
                        len(q['steps'])!=len(s[m]['strokes'])):
                    raise ValueError('Different outcome')
        for m in modes:
            ref = scores[m]['release']
            for a,b in [('release_changed','lift_changed'),('release_frames','lift_frames'),
                        ('calls','post_probe')]:
                if summary[m][a]!=ref[b]:
                    raise ValueError('Release count disagrees with independent scorer')
    return dict(summary=summary,cases=cases)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    dest = args.root/'release.json'
    result = audit(args.root)
    result['ablations'] = audit(args.root,'ablate')['summary']
    if args.publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'Release audit')
    print(result['summary'])
