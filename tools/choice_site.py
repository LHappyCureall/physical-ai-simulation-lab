"""Rebuild V160's interactive diagrams from the released Isaac Sim recordings."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_lab.audit import read
from choice_lab import robot


def mm(x):
    return (np.asarray(x,dtype=float)*1000).round(2).tolist()


def branches(root):
    """Distance curves start at the shared physical state and stop at the final tick."""
    choices = {(r['split'],r['source'],r['repeat']):r for r in read(root/'returns/fit.json')['rows']}
    for row in read(root/'branches/audit.json')['rows']:
        if not row['eligible']:
            continue
        source,push = row['source'],row['push']
        split = row['split']
        k = push-1
        pref = choices[split,source,row['repeat']]
        result = dict(split=split,case=source,push=push,stage=pref['stage'],repeat=row['repeat'],margin=pref['margin'],target=pref['target'],holdout=row['holdout'],pick=pref['choice'],
                      gain=pref['mean'],sd=pref['sd'],distance=row['separation_mm'],streams=[])
        for j,arm in enumerate(row['arms']):
            stats = dict(final_mm=arm['final_mm'],peak_mm=arm['peak_mm'],return_value=arm['value'],
                         success=arm['success'])
            stem = root/'branches'/split/f"full-{2*row['index']+j:03d}.npz"
            with np.load(stem) as z:
                xy = z['state'][:,:,:2].astype(float)
                ticks = z['ticks']
                error = np.linalg.norm(xy[:,0]-z['goal'],axis=1)
                drift = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=2).max(axis=1)
                if abs(1000*error[-1]-stats['final_mm'])>1.e-6 or abs(1000*max(drift)-stats['peak_mm'])>1.e-6:
                    raise ValueError('Unmatched branch')
                t = int(ticks[k])
                idx = np.unique(np.r_[np.arange(t,len(xy),8),len(xy)-1,ticks[k:],t+np.argmax(drift[t:])])
                result['streams'].append(dict(**stats,command=mm(z['actions'][k,:4]),
                      t=(idx-t).tolist(),err=mm(error[idx]),peak=mm(np.maximum.accumulate(drift)[idx])))
        yield result


def impact(root,block='impact'):
    info = read(root/f'scores/{block}.json')
    for row in info['rows']:
        for mode in ('full','norl'):
            path = root/block/row['split']/f"{mode}-{row['case']:03d}.npz"
            with np.load(path) as z:
                state = z['state']
                n = int(z['ticks'][2])
                indices = np.unique(np.r_[np.arange(n,len(state),10),z['ticks'][2:],len(state)-1])
                row[mode].update(goal=mm(z['goal']),ticks=(indices-n).tolist(),xy=mm(state[indices,0,:2]))
        if block=='direct':
            row['changed'] = all(row[m]['kept'] for m in ('full','norl'))
    if block=='direct':
        return info['rows']
    return {k:info[k] for k in ('experts','active','counts','rows')}


def movement(folder,case,mode,result):
    from tools.steady_site import movement as inherited
    r = inherited(folder,case,mode,result)
    if mode=='full':
        log = read(folder/f'full-{case:03d}.json')
        for k,item in enumerate(r['actions']):
            if not item['risk']:
                continue
            d = log['plans'][k]['descent128']
            a = d['rows'][d['selected']]
            b = a['rl']['branch']
            item['risk'].update(advantage=b['mean'],margin=b['margin'],confidence=b['confidence'],
                                feedback=[e['expert'] for e in log['events'][k]],
                                visual=a['visual_spread_deg'])
    return r


def build(root):
    cases = []
    for r in read(root/'scores/paired.json')['cases']:
        s,i = r['split'],r['case']
        cases.append(dict(split=s,case=i,first=r['first'],**{
            k:movement(root/'paired'/s,i,k,r[k]) for k in robot.PAIR}))
    uncertainty = read(root/'uncertainty.json')
    forecasts = read(root/'rollout.json')['paired']['full']['reference']['all']
    return dict(scenes={s:[mm(shape) for shape in robot.arm_layout(s)] for s in robot.FAMILIES},
                summary=read(root/'scores/summary.json'),release=read(root/'promotion.json'),
                films=read(root/'film-index.json')['films'],cases=cases,
                impact=impact(root),direct=impact(root,'direct'),confirmed=read(root/'scores/confirm.json')['rows'],
                routes=read(root/'scores/routes.json'),gate=read(root/'eligibility.json')['eligibility'],
                reversals=[r['all'] for r in uncertainty['components']],refresh=uncertainty['refresh'],
                rotation=[dict(n=forecasts[str(i)]['windows'],**forecasts[str(i)]['rotation_deg'])
                          for i in range(1,5)],
                forks=list(branches(root)),sensing=read(root/'scores/sensing.json')['all'],
                tails=read(root/'scores/tails.json'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish',action='store_true')
    dest = Path('web/choice-data.js')
    data = 'window.CHOICE160='+json.dumps(build(robot.ROOT),separators=(',',':'),allow_nan=False)+';\n'
    if parser.parse_args().publish:
        with dest.open('x',encoding='utf8',newline='\n') as file:
            file.write(data)
    elif dest.read_text(encoding='utf8')!=data:
        raise ValueError('Stale site')
    print('Verified diagram data',len(data))
