"""Locate the earliest measured differences between independent full-policy continuations."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from focus_lab.score_trace import fingerprint
from . import robot


def first(x,y,t,u):
    """Report a time or sample mismatch on the same global physics clock."""
    if len(x)!=len(t) or len(y)!=len(u):
        raise ValueError('Different number of samples and times')
    for a,b,j,k in zip(x,y,t,u):
        if j!=k or not np.array_equal(a,b,equal_nan=True):
            return int(min(j,k))
    if len(t)!=len(u):
        return int(t[len(u)] if len(t)>len(u) else u[len(t)])
    return None


def earliest(*ticks):
    return min((t for t in ticks if t is not None),default=None)


def trace(a,b):
    if fingerprint(a)!=fingerprint(b):
        raise ValueError('Cannot compare unmatched probes')
    def at(key,when):
        return first(a[key],b[key],when(a),when(b))
    def timed(key,clock):
        return at(key,lambda z:z[clock])
    sensors = {prefix+kind:timed(prefix+kind,prefix+'ticks')
               for prefix in ('','pre_','servo_','aux_') for kind in ('rgb','depth')}
    pose = earliest(timed('pre_pose','pre_ticks'),timed('servo_pose','servo_ticks'),timed('observed','ticks'))
    applied = timed('servo_delta','servo_ticks')
    action = at('actions',lambda z:z['ticks'][:-1])
    body = at('state',lambda z:range(len(z['state'])))
    arm = at('q',lambda z:range(len(z['q'])))
    contact = earliest(*(at(key,lambda z:range(1,len(z['phase'])+1)) for key in ('contact','paddle')))
    change = earliest(arm,body,contact)
    observation = earliest(*sensors.values())
    command = earliest(applied,action)
    camera_first = (observation is not None and command is not None and change is not None
                    and observation<=command<change)
    return dict(probe_end=int(a['ticks'][1]),first_image=observation,sensors=sensors,pose=pose,
                servo=applied,nominal=action,first_command=command,body=body,arm=arm,impulse=contact,
                first_physical=change,image_then_command_then_motion=camera_first,
                final_separation_mm=float(1000*np.linalg.norm(a['state'][-1,0,:2].astype(float)-b['state'][-1,0,:2])))


def audit(root,publish=False):
    results = read(root/'scores/ablate.json')['cases']
    if len(results)!=12:
        raise ValueError('Incomplete repeat panel')
    rows = []
    for c in results:
        split,i = c['split'],c['case']
        folder = root/'ablate'/split
        with np.load(folder/f'full-{i:03d}.npz') as f,np.load(folder/f'twin-{i:03d}.npz') as t:
            evidence = trace(dict(f),dict(t))
        rows.append(dict(split=split,case=i,**evidence,
                         full=c['full']['success'],twin=c['twin']['success']))
    summary = dict(matched_passes=sum(r['full']==r['twin'] for r in rows),
                   image_first=sum(r['image_then_command_then_motion'] for r in rows),
                   first_images_differ=sum(r['first_image'] is not None for r in rows),
                   median_mm=float(np.median([r['final_separation_mm'] for r in rows])),
                   largest_mm=max(r['final_separation_mm'] for r in rows))
    dest = root/'scores/twins.json'
    result = dict(records=digest(root/'scores/ablate.json'),summary=summary,rows=rows)
    if publish:
        if dest.exists():
            raise FileExistsError(dest)
        save(dest,result)
    else:
        compare(result,read(dest),'timing of differences')
    print(summary)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
