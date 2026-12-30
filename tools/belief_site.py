"""Rebuild V152's interactive diagrams from the released Isaac Sim recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.audit import read
from belief_lab import robot


def mm(x):
    return (np.asarray(x,dtype=float)*1000).round(2).tolist()


def branches(root):
    """Distance curves start at the shared physical state and stop at the final tick."""
    for row in read(root/'returns/fit.json')['rows']:
        if not row['eligible']:
            continue
        result = dict(split=row['split'],case=row['source'],holdout=row['holdout'],
                      pick=row['actor_pick'],streams=[])
        for j,stats in enumerate(row['alternatives']):
            stem = root/'forks'/row['split']/f"full-{2*row['slot']+j:03d}.npz"
            with np.load(stem) as z:
                xy = z['state'][:,:,:2].astype(float)
                ticks = z['ticks']
                error = np.linalg.norm(xy[:,0]-z['goal'],axis=1)
                drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2).max(axis=1)
                if abs(1000*error[-1]-stats['final_mm'])>1.e-6 or abs(1000*max(drift)-stats['peak_mm'])>1.e-6:
                    raise ValueError('Unmatched branch')
                t = int(ticks[1])
                idx = np.unique(np.r_[np.arange(t,len(xy),8),len(xy)-1,ticks[1:],t+np.argmax(drift[t:])])
                result['streams'].append(dict(**stats,command=mm(z['actions'][1,:4]),
                      t=(idx-t).tolist(),err=mm(error[idx]),peak=mm(np.maximum.accumulate(drift)[idx])))
        yield result


def pose(state):
    rot = Rotation.from_quat(state[:,3:7]).as_matrix()
    return [mm(r[:2])+m[:2,:2].round(4).flatten().tolist() for r,m in zip(state,rot)]


def movement(folder,case,mode,result):
    stem = folder/f'{mode}-{case:03d}'
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz')) as z:
        state,ticks,phases,tool,events,goal = [z[k] for k in ('state','ticks','phase','tcp','servo_ticks','goal')]
        paddle,pair = z['paddle'],z['contact']
    drift = 1000*np.linalg.norm(state[:,1:,:2].astype(float)-state[0,1:,:2],axis=-1).max(axis=1)
    rows = []
    j = 0
    for k,(cmd,updates) in enumerate(zip(log['actions'],log['events'],strict=True)):
        lo,hi = map(int,ticks[k:k+2])
        pushing = np.flatnonzero(phases[lo:hi]==2)+lo
        start,end = int(pushing[0]),int(pushing[-1])+1
        peak = int(lo+np.argmax(drift[lo:hi+1]))
        hit = int(lo+np.argmax(np.max(paddle[lo:hi],axis=1)))
        keys = set(range(start,end+39,8))|{lo,start,hit,end,peak,hi}
        samples = {}
        for e in updates:
            t = int(events[j])
            j += 1
            if t!=start+e['tick']:
                raise ValueError('Shifted feedback')
            keys.add(t)
            samples[t] = [round(e.get(x,0.),7) for x in
                          ('drift_mm','forecast_mm','early_peak_mm','lateral_mm','early_trim_mm','trim_mm',
                           'joint_forward_mm','joint_left_mm','vision_shift_mm','vision_sigma_mm','vision_missing')]
        steps = []
        for t in sorted(keys):
            if not lo<=t<=hi:
                raise ValueError('Invalid time')
            steps.append([t,pose(state[t]),mm(tool[t,:2]),round(float(drift[t]),7),samples.get(t)])
        search = result['searches'][k-1] if k else None
        p = log['plans'][k]
        risk = None
        if k and mode=='full':
            d = p['descent128']
            r = d['rows'][d['selected']]
            risk = dict(fee=1000*r['adaptive_m'],branch=r['rl']['branch']['change'],
                        mass=r['angular_mass'],yaw=r['angular_yaw_deg'],prob=r['prob'])
        rows.append(dict(risk=risk,target=mm(cmd[:4]),start=start,end=end,steps=steps,peak=peak,hit=hit,
                         impulse=round(float(pair[lo:hi].sum(dtype=float)/2),5),
                         budget=search['budget'] if search else None))
    if j!=len(events) or abs(float(drift.max())-result['peak_mm'])>1.e-7:
        raise ValueError('Inconsistent stroke or drift')
    return dict(goal=mm(goal),actions=rows,final=result['final_mm'],peak=result['peak_mm'],
                passed=result['success'],ms=result['profile'],failure=result['failure'])


def build(root):
    cases = []
    for r in read(root/'scores/paired.json')['cases']:
        s,i = r['split'],r['case']
        cases.append(dict(split=s,case=i,first=r['first'],**{
            k:movement(root/'paired'/s,i,k,r[k]) for k in robot.PAIR}))
    forecasts = read(root/'rollout.json')['paired']['full']['reference']['all']
    return dict(scenes={s:[mm(shape) for shape in robot.arm_layout(s)] for s in robot.FAMILIES},
                summary=read(root/'scores/summary.json'),release=read(root/'promotion.json'),
                films=read(root/'film-index.json')['films'],cases=cases,
                rotation=[dict(n=forecasts[str(i)]['windows'],**forecasts[str(i)]['rotation_deg'])
                          for i in range(1,5)],
                forks=list(branches(root)),sensing=read(root/'scores/sensing.json')['all'],
                tails=read(root/'scores/tails.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    dest = Path('web/belief-data.js')
    data = 'window.BELIEF152='+json.dumps(build(robot.ROOT),separators=(',',':'),allow_nan=False)+';\n'
    if parser.parse_args().publish:
        with dest.open('x',encoding='utf8',newline='\n') as file:
            file.write(data)
    elif dest.read_text(encoding='utf8')!=data:
        raise ValueError('Stale site')
    print('Verified diagram data',len(data))
