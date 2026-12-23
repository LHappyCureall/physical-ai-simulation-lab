"""Validate the V77 law on executed target strokes and diagnose unrescued goals."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from reach_lab import contact
from stage_lab.approach import diagnose
from stage_lab.access import geometry
from . import backward,robot
from .score_protocol import verify_cases


def measure(weights,layout,state,cmd,mu,mass,final):
    delta = cmd[2:4]-cmd[:2]
    length = np.linalg.norm(delta)
    axis = delta/length
    enter,leave = contact.intervals(contact.frame(state,layout),cmd[None,:2],axis[None])
    start = np.where(leave[0,0]>=0.,enter[0,0],np.inf).min()
    drive = length-start
    if start<.002 or not .002<=drive<=.125:
        return None
    lever = (cmd[:2]-state[0,:2])@np.array([-axis[1],axis[0]])
    expected = backward.predict(weights,state,axis[None],np.array([lever]),np.array([drive]),mu,mass)[0]
    actual = (final-state[0,:2])@axis
    return dict(drive_mm=float(1000*drive),predicted_mm=float(1000*expected),actual_mm=float(1000*actual))


def summary(items):
    evaluated = [x['measurement'] for x in items if x['measurement'] is not None]
    result = dict(target_strokes=len(items),evaluated=len(evaluated))
    if evaluated:
        for name in ('predicted','drive'):
            diff = np.array([r[name+'_mm']-r['actual_mm'] for r in evaluated])
            result[name] = dict(mae_mm=float(abs(diff).mean()),bias_mm=float(diff.mean()),
                                p95_mm=float(np.percentile(abs(diff),95)))
    return result


def audit(root,publish=False):
    src = root/'scores/paired.json'
    dest = root/'travel_eval.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    study = read(src)
    verify_cases(study,'paired')
    weights = backward.load()
    rows,shots = [],[]
    for c in study['cases']:
        split,i = c['split'],c['case']
        folder = root/'paired'/split
        layout = geometry(folder)
        stem = folder/f'full-{i:03d}'
        plans = read(stem.with_suffix('.json'))['plans']
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            states,ticks,obs,actions = z['state'],z['ticks'],z['observed'],z['actions']
            for k in range(1,len(actions)):
                p = plans[k]
                h = p['horizon']
                if h['body']!=0:
                    continue
                np.testing.assert_array_equal(actions[k],h['finalists'][h['selected']]['commands'][0])
                result = measure(weights,layout,obs[k],actions[k],p['estimated_friction'],
                                 p['estimated_mass'],states[ticks[k+1],0,:2].astype(float))
                shots.append(dict(split=split,case=i,push=k+1,measurement=result))
        last = {m:diagnose(folder,i,m,c[m]) for m in ('v46','full')}
        rows.append(dict(split=split,case=i,**last))
    groups = dict(all=summary(shots),**{s:summary([x for x in shots if x['split']==s])
                                      for s in robot.FAMILIES})
    groups['fifth'] = summary([x for x in shots if x['push']==5])
    outcomes = {}
    for m in ('v46','full'):
        pending = [c[m] for c in rows if c[m] is not None]
        counts = dict(Counter(r['outcome'] for r in pending))
        if len(pending)!=study[m]['last_push']['pending'] or counts.get('recovered',0)!=study[m]['last_push']['recovered']:
            raise ValueError('Inconsistent fifth-push outcomes')
        outcomes[m] = counts
    report = dict(scores=digest(src),weights=digest(robot.DRIVE),summary=groups,shots=shots,
                  cases=rows,outcomes=outcomes)
    if publish:
        save(dest,report)
    else:
        compare(report,read(dest),'V77 transport')
    print(groups['all'],groups['fifth'],outcomes)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
