"""Resolve the remaining error in the frame of the last goal-directed approach."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot
from .score_protocol import fifth,pending,verify_cases


def resolve(start,final,goal,breach):
    """Return signed shortfall and lateral offset relative to the fourth endpoint."""
    delta = goal-start
    radius = np.linalg.norm(delta)
    if not np.isfinite([*start,*final,*goal]).all() or radius<=.01:
        raise ValueError('Expected an unresolved fourth position')
    axis = delta/radius
    left = np.array([-axis[1],axis[0]])
    forward = float((goal-final)@axis*1000)
    lateral = float((final-goal)@left*1000)
    outcome = ('breach' if breach else 'recovered' if np.linalg.norm(goal-final)<=.01
               else 'short' if forward>10 else 'long' if forward< -10
               else 'lateral' if abs(lateral)>10 else 'diagonal')
    return dict(forward_mm=forward,lateral_mm=lateral,outcome=outcome)


def diagnose(folder,i,mode,row):
    if not pending(row):
        return None
    before = row['after']['4']
    plan = fifth(row)
    lanes = next((s.get('observed_lanes') for s in row['searches'] if s['stroke']==3),None)
    result = dict(before_mm=before['miss_mm'],after_mm=row['final_mm'],observed_lanes=lanes,
                  best_mm=before['best_queue_mm'],chosen_mm=before['selected_queue_mm'])
    if len(row['strokes'])!=5:
        return dict(**result,outcome='no_search' if plan is None else 'no_action')
    with np.load(folder/f'{mode}-{i:03d}.npz',allow_pickle=False) as z:
        begin,end = z['state'][z['ticks'][4:6],0,:2].astype(float)
        goal = z['goal']
    errors = resolve(begin,end,goal,row['peak_mm']>20.)
    np.testing.assert_allclose([np.linalg.norm(goal-begin)*1000,np.linalg.norm(goal-end)*1000],
                               [result['before_mm'],result['after_mm']],rtol=0,atol=.001)
    if (errors['outcome']=='recovered')!=row['success']:
        raise ValueError('Terminal status mismatch')
    return dict(**result,**errors)


def summarize(items):
    counts = Counter(r['outcome'] for r in items)
    planned = [r for r in items if r['best_mm'] is not None]
    hits = [r for r in planned if r['best_mm']<=10.]
    measured = [r for r in items if r['observed_lanes'] is not None]
    open_rows = [r for r in measured if r['observed_lanes']>0]
    return dict(pending=len(items),outcomes=dict(sorted(counts.items())),
                predicted_hit=len(hits),hit_recovered=sum(r['outcome']=='recovered' for r in hits),
                short_without_hit=sum(r['outcome']=='short' and r['best_mm']>10 for r in planned),
                measured=len(measured),open=len(open_rows) if measured else None,
                open_outcomes=dict(sorted(Counter(r['outcome'] for r in open_rows).items())))


def audit(root,publish=False):
    path = root/'approach.json'
    if publish and path.exists():
        raise FileExistsError(path)
    source = root/'scores/paired.json'
    study = read(source)
    verify_cases(study,'paired')
    arms = ('v46','full')
    cases = []
    for c in study['cases']:
        s,i = c['split'],c['case']
        cases.append(dict(split=s,case=i,**{m:diagnose(root/'paired'/s,i,m,c[m]) for m in arms}))
    summary = {}
    for key in ('all','both',*robot.FAMILIES):
        rows = [c for c in cases if key=='all' or key==c['split'] or
                (key=='both' and all(c[m] is not None for m in arms))]
        summary[key] = {m:summarize([c[m] for c in rows if c[m] is not None]) for m in arms}
    for m in arms:
        rollup = summary['all'][m]
        for key,value in [('pending',rollup['pending']),('pending_with_hit',rollup['predicted_hit']),
                          ('recovered',rollup['outcomes'].get('recovered',0))]:
            if value!=study[m]['last_push'][key]:
                raise ValueError('Mismatch with fifth-action counts')
    result = dict(scores=digest(source),summary=summary,cases=cases)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'last approach')
    print(summary['all'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
