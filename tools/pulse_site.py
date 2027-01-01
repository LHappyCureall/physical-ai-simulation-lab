"""Export only recorded V169–172 trajectories to the public explorer."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from pose_lab.audit import read
from pulse_lab import robot
from tools.carry_site import branches, impact, mm, movement


def isolated(root):
    archive = read(root/'isolate/audit.json')
    for row in archive['rows']:
        scene = row['split']
        num = row['case']
        with np.load(robot.v168.ROOT/'paired'/scene/f'full-{num:03d}.npz') as old:
            goal = old['goal']
            xy = old['state'][0,1:,:2].astype(float)
            base = int(old['ticks'][1])
        # Keep the 240 Hz samples at and after intervention and 100 ms of context.
        row['start'] = row['onset']-24
        for name in ('original','limited'):
            with np.load(root/'isolate'/scene/f'{name}-{num:03d}.npz') as z:
                state = z['state'][row['start']-base:,:,:2].astype(float)
                drift = np.linalg.norm(state[:,1:]-xy,axis=-1).max(1)
                gap = np.linalg.norm(state[:,0]-goal,axis=-1)
                row[name].update(drift=mm(drift),gap=mm(gap))
                if abs(row[name]['final_mm']-1000*gap[-1])>1.e-4:
                    raise ValueError('Unmatched endpoint')
    return archive['rows']


def subject(root,r):
    s,i = r['split'],r['case']
    folder = root/'paired'/s
    result = dict(split=s,case=i,first=r['first'],**{
              k:movement(folder,i,k,r[k]) for k in robot.TRIO})
    log = read(folder/f'full-{i:03d}.json')
    for k,a in enumerate(result['full']['actions']):
        if not a['risk']:
            continue
        d = log['plans'][k]['descent128']
        row = d['rows'][d['selected']]
        a['risk'].update(threshold=row['trigger_threshold'],brake={
            v['tick']:[v['retimed'],v['stop_latched'],v['stop_body'],v['stop_peak_mm']]
            for v in log['events'][k]})
    return result


def images(root):
    rows = read(root/'images/pairs.json')['rows']
    for r in rows:
        for name in ('mid','timed'):
            with np.load(root/'images'/r['split']/f"{name}-{r['case']:03d}.npz") as z:
                t = int(np.flatnonzero(z['phase']==2)[0])
                first = np.flatnonzero(z['paddle'][t:].sum(1)>.0001)
                r[name]['touch'] = int(first[0]+1) if len(first) else None
    return rows


def build(root):
    report = read(root/'uncertainty.json')
    forecasts = read(root/'rollout.json')['paired']['full']['reference']['all']
    return dict(scenes={s:[mm(shape) for shape in robot.arm_layout(s)] for s in robot.FAMILIES},
                summary=read(root/'scores/summary.json'),release=read(root/'promotion.json'),
                films=read(root/'film-index.json')['films'],
                cases=[subject(root,r) for r in read(root/'scores/paired.json')['cases']],
                isolation=isolated(root),images=images(root),
                effects=read(root/'scores/effects.json')['summary'],
                impact=impact(root),rebuild=read(root/'scores/rebuild.json')['all'],
                routes=read(root/'scores/routes.json'),gate=read(root/'eligibility.json')['eligibility'],
                reversals=[r['all'] for r in report['components']],adaptive=report['adaptive'],
                rotation=[dict(n=forecasts[str(i)]['windows'],**forecasts[str(i)]['rotation_deg'])
                          for i in range(1,5)],
                forks=list(branches(root)),sensing=read(root/'scores/sensing.json')['all'],
                tails=read(root/'scores/tails.json'))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--publish',action='store_true')
    dest = Path('web/pulse-data.js')
    data = 'window.PULSE172='+json.dumps(build(robot.ROOT),separators=(',',':'),allow_nan=False)+';\n'
    if p.parse_args().publish:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(data)
    elif dest.read_text(encoding='utf8')!=data:
        raise ValueError('Outdated interactive data')
    print('Verified',len(data),'characters')
