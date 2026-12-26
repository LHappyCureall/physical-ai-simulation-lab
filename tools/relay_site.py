"""Publish the V92 explorer using validated per-push evidence and frozen films."""
from pathlib import Path
import json
import shutil

import numpy as np

from pose_lab.audit import read
from relay_lab import robot
from relay_lab.score_protocol import changes,verify_cases

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v46','full')


def trace(src,mode,index,row):
    stem = src/f'{mode}-{index:03d}'
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        t,state,goal = z['ticks'],z['state'].astype(float),z['goal']
    # Keep individual objects in a common goal-centered world frame.
    def mm(x):
        return ((np.asarray(x)-goal)*1000).round(3)
    xyz = state[t]
    x,y,z,w = np.moveaxis(xyz[:,:,3:7],2,0)
    angle = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    poses = np.concatenate([mm(xyz[:,:,:2]),angle[...,None].round(5)],axis=2)
    xy = mm(state[:,0,:2])
    miss = np.linalg.norm(xy,axis=1)
    drift = 1000*np.linalg.norm(state[:,1:,:2]-state[0,1:,:2],axis=2).max(1)
    if abs(row['final_mm']-miss[-1])>.002 or abs(row['peak_mm']-drift.max())>.002:
        raise ValueError('Display and official physics disagree')
    strokes = []
    for j,(a,b) in enumerate(zip(t[:-1],t[1:],strict=True)):
        ids = np.unique(np.r_[np.arange(a,b,16),a+np.argmax(drift[a:b+1]),b])
        s = row['strokes'][j]
        strokes.append(dict(path=xy[ids].round(2).tolist(),miss=s['miss_mm'],
                            drift=s['cumulative_peak_mm'],contacts=s['contact_onsets'],
                            lateral=s['transverse_mm']))
    summary = dict(poses=poses.tolist(),moves=strokes,status=row['status'],
                   ok=row['success'],miss=row['final_mm'],peak=row['peak_mm'],
                   initial=float(miss[0]),second=row['second'],ms=row['planning_ms'])
    return summary


def record(case,windows,block='paired'):
    s,i = case['split'],case['case']
    src = ROOT/block/s
    arms = [trace(src,m,i,case[m]) for m in ARMS]
    row = case['full']
    searches = {}
    for search in row['searches']:
        k = search['stroke']+1
        chosen = search['selected_index']
        if chosen is None:
            continue
        available = []
        for j,f in enumerate(search['review']):
            if not f['feasible']:
                continue
            available.append(dict(id=j,body=f['body'],command=f['first'],
                                  costs={key:v*1000 for key,v in f['costs'].items()}))
        searches[k] = dict(selected=chosen,prior=search['prior_index'],pool=available,
                           changed=[k for k,v in changes(search).items() if v['command']])
    error = [[a['rotation_reference_deg'],a['rotation_after_deg']] for a in
             windows[0]['steps']] if windows else []
    return dict(split=s,case=i,arms=arms,plans=searches,
                attempts=row['fallback'],errors=error,cross=row['crossing'])


def stats(study,names):
    return {m:dict(wins=study[m]['successes'],breaches=study[m]['breaches'],
                   ms=study[m]['all_calls']['p95_ms']) for m in names}


def export():
    study = read(ROOT/'scores/paired.json')
    controls = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(controls,'ablate')
    forecast = read(ROOT/'rollout.json')['paired']['full']
    layouts = []
    for row,q in zip(study['cases'],forecast['cases'],strict=True):
        if (row['split'],row['case'])!=(q['split'],q['case']):
            raise ValueError('Forecast misalignment')
        layouts.append(record(row,q['windows']))
    picks = {s:next(i for i,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for key in ('action','regression'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        picks[key] = next(j for j,r in enumerate(layouts) if
                          (r['split'],r['case'])==(sel['split'],sel['case']))
    shapes = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    restarts = read(ROOT/'forks/results.json')
    return dict(layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                forks=restarts['cases'],swaps=restarts['policy_swaps'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const relay92 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from relay_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v92-review.zip')
    write(WEB/'relay-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v92-'+name))


if __name__=='__main__':
    main()
