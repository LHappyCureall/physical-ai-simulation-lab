"""Rebuild V148's interactive diagrams from the released Isaac Sim recordings."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.audit import read
from repeat_lab import robot


def mm(x):
    return (np.asarray(x,dtype=float)*1000).round(2).tolist()


def contact_tapes(root,split,i):
    def states(key):
        with np.load(root/key/split/f"{key.rstrip('s')}-{i:03d}.npz") as z:
            return z['state'][:,:,:,:3].astype(float)
    a,b,c = (states(k) for k in ('tapes','cold','prefix'))
    def gaps(sets):
        return mm(np.max([np.linalg.norm(x-y,axis=-1).max(axis=1) for x,y in sets],axis=0))
    return dict(split=split,case=i,streams=[
        gaps(combinations(a[[1,4,5]],2)),gaps(combinations(a[[2,3,6]],2)),
        gaps(combinations(b,2)),gaps([(b[0],a[0])]),gaps((s,c[0]) for s in c[1:])])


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
                          ('drift_mm','forecast_mm','early_peak_mm','lateral_mm','early_trim_mm','trim_mm')]
        steps = []
        for t in sorted(keys):
            if not lo<=t<=hi:
                raise ValueError('Invalid time')
            steps.append([t,pose(state[t]),mm(tool[t,:2]),round(float(drift[t]),7),samples.get(t)])
        search = result['searches'][k-1] if k else None
        rows.append(dict(target=mm(cmd[:4]),start=start,end=end,steps=steps,peak=peak,hit=hit,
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
                tapes=[contact_tapes(root,s,i) for s in robot.FAMILIES for i in range(3)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    dest = Path('web/repeat-data.js')
    data = 'window.REPEAT148='+json.dumps(build(robot.ROOT),separators=(',',':'),allow_nan=False)+';\n'
    if parser.parse_args().publish:
        with dest.open('x',encoding='utf8',newline='\n') as file:
            file.write(data)
    elif dest.read_text(encoding='utf8')!=data:
        raise ValueError('Stale site')
    print('Verified diagram data',len(data))
