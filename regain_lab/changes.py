"""Explain differing paired outcomes from the recorded commands and controller events."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import robot


def first_difference(a,b):
    """Keep nominal commands separate from feedback. Count a stop as a difference."""
    for k in range(max(len(a),len(b))):
        if k>=min(len(a),len(b)):
            return dict(push=k+1,kind='stop')
        if not np.allclose(a[k],b[k],rtol=0.,atol=1.e-7):
            return dict(push=k+1,kind='command',
                        delta_mm=float(1000*np.linalg.norm(np.subtract(a[k][:4],b[k][:4]))),
                        duration_ms=float(1000*(b[k][4]-a[k][4])))
    return None


def events(z,log,outcome):
    progress = np.linalg.norm(z['state'][z['ticks'][1:],0,:2]-z['goal'],axis=1)
    rows = []
    j = 0
    for k,group in enumerate(log['events']):
        n = len(group)
        ticks = z['servo_ticks'][j:j+n]
        def first(condition):
            return next((int(t) for t,e in zip(ticks,group,strict=True) if condition(e)),None)
        d = log['plans'][k].get('descent128')
        r = d['rows'][d['selected']] if d else {}
        s = outcome['searches'][k-1] if k else {}
        row = dict(push=k+1,remaining_mm=float(1000*progress[k]),views=n,
                   visible_estimate=first(lambda e:e['vision_shift_mm']>1.e-6),
                   axes=first(lambda e:e['axes_gain_mm']>0.),
                   shadow=first(lambda e:e['shadow_stop']),
                   missing=first(lambda e:e['vision_missing']>0),
                   joint_prediction=first(lambda e:e['predicted_gap_mm'] is not None),
                   joint_action=first(lambda e:e['joint_active']),
                   braking=first(lambda e:e['trim_mm']>1.e-6),
                   warning=first(lambda e:e['alarm'] or e['latched']),
                   body=log['plans'][k]['horizon']['body'] if k else 0,
                   risk_changed=s.get('risk_changed'),rl_changed=s.get('rl_changed'),
                   adaptive_mm=float(1000*r.get('adaptive_m',0.)))
        if row['joint_action']!=outcome['effects'][k]['joint']:
            raise ValueError('Changed controller log')
        rows.append(row)
        j += n
    if j!=len(z['servo_ticks']):
        raise ValueError('Unassigned servo events')
    return rows


def audit(root,publish=False):
    path = root/'scores/paired.json'
    dest = root/'scores/changes.json'
    cases = read(path)['cases']
    if len(cases)!=108:
        raise ValueError('Missing layouts')
    rows = []
    for c in cases:
        a,b = (c[k] for k in robot.PAIR)
        if a['success']==b['success']:
            continue
        s,i = c['split'],c['case']
        folder = root/'paired'/s
        old,new = (read(folder/f'{m}-{i:03d}.json') for m in robot.PAIR)
        diff = first_difference(old['actions'],new['actions'])
        if diff and diff['push']==1 or a['probe']!=b['probe']:
            raise ValueError('Different probe')
        with np.load(folder/f'full-{i:03d}.npz') as z:
            detail = events(z,new,b)
        rows.append(dict(split=s,case=i,gain=b['success'],failure=a['failure'] if b['success'] else b['failure'],
                         nominal_difference=diff,status=new['status'],first_breach=b['first_breach'],
                         v148_goal_mm=a['final_mm'],v176_goal_mm=b['final_mm'],v176_peak_mm=b['peak_mm'],strokes=detail))
    data = dict(pairs=digest(path),changes=rows)
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,data)
    else:
        compare(data,read(dest),'changed outcomes')
    print('Outcomes that changed',len(rows))
    return data


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
