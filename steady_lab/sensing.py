"""V156. Evaluate sensor filtering on the full controller's physical trajectories.

The same fused RGB-D measurements go to the raw and recursive error calculations.
Neither learns from the scored trials. Every servo event must agree with a causal
replay of the recorded poses. Use the separate image replay to check registration.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from belief_lab.sensing import FAMILIES,FIELDS,pooled,sample,sensor_event,summary
from . import vision


def replay(z,log):
    ticks,state,events = z['ticks'],z['state'],log['events']
    if (ticks.dtype.kind not in 'iu' or ticks.ndim!=1 or len(ticks)!=len(z['actions'])+1
            or z['observed'].shape!=(len(ticks),3,7) or state.shape[1:]!=(3,13)
            or z['goal'].shape!=(2,) or not np.isfinite(z['goal']).all()
            or not 1<=len(events)==len(z['actions'])<=5 or ticks[0]!=0
            or ticks[-1]>=len(state) or len(state)!=len(z['phase'])+1
            or np.any(ticks[1:]<=ticks[:-1]) or events[0] or not np.isfinite(state).all()):
        raise ValueError('Invalid history')
    for key in ('pre','servo'):
        times = z[key+'_ticks']
        # The recorder saves an empty list as float64 when the planner stops early.
        if ((times.size and times.dtype.kind not in 'iu') or times.ndim!=1 or len(times)!=len(z[key+'_pose'])
                or np.any(times[1:]<=times[:-1])
                or np.any(times<ticks[1]) or np.any(times>=len(state)-1)):
            raise ValueError('Invalid sample clock for '+key)
    pre,servo = [],[]
    for t,y in zip(z['pre_ticks'],z['pre_pose'],strict=True):
        k = np.searchsorted(ticks,t,side='right')-1
        origin = z['observed'][k]
        estimate = vision.preflight(y,origin)
        stale = np.linalg.norm(y[:,:2]-origin[:,:2],axis=1)>.004
        np.testing.assert_array_equal(estimate[stale],y[stale])
        pre.append(sample(y,estimate,state[t,:,:7]))
    j = 0
    for k,cmd in enumerate(z['actions']):
        if not events[k]:
            continue
        tracker = vision.Filter()
        a,b = ticks[k:k+2]
        forward = np.flatnonzero(z['phase'][a:b]==2)
        if not len(forward):
            raise ValueError('No forward motion for servo event')
        onset = int(a+forward[0])
        for event in events[k]:
            if j>=len(z['servo_ticks']):
                raise ValueError('Missing feedback sample')
            t = int(z['servo_ticks'][j])
            if not onset<=t<b or z['phase'][t] not in (2,3):
                raise ValueError('Feedback outside the current push or lift')
            y = z['servo_pose'][j]
            estimate = tracker.update(y,z['observed'][k],cmd,t-onset)
            sensor_event(event,t-onset,tracker.report)
            servo.append(sample(y,estimate,state[t,:,:7],tracker.var))
            j += 1
    if j!=len(z['servo_ticks']):
        raise ValueError('Extra feedback exposure')
    return {name:np.asarray(rows,dtype=float).reshape(-1,3,5)
            for name,rows in [('pre',pre),('servo',servo)]}


def report(root):
    cases,records,files = [],[],{}
    for split in FAMILIES:
        folder = root/'paired'/split
        m = read(folder/'manifest.json')
        if (m['block']!='paired' or m['split']!=split or m['hz']!=240
                or sorted(s for s in m['recordings'] if s.startswith('full-'))!=
                [f'full-{i:03d}' for i in range(27)]
                or (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()):
            raise ValueError('Incomplete paired capture in '+split)
        for i in range(27):
            stem = folder/f'full-{i:03d}'
            raw,meta = stem.with_suffix('.npz'),stem.with_suffix('.json')
            log = read(meta)
            if (log['mode'],log['split'],log['case'])!=('full',split,i):
                raise ValueError('Wrong recording identity')
            files.update({p.relative_to(root).as_posix():digest(p) for p in (raw,meta)})
            with np.load(raw,allow_pickle=False) as f:
                z = {k:f[k] for k in FIELDS}
            rows = replay(z,log)
            xy = z['state'][:,:,:2].astype(float)
            final = float(np.linalg.norm(1000*(z['goal']-xy[-1,0])))
            peak = float(1000*np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max())
            cases.append(dict(split=split,case=i,success=final<=10. and peak<=20.,final_mm=final,
                              peak_mm=peak,**pooled([rows])))
            records.append(rows)

    def group(field,value):
        return pooled([r for c,r in zip(cases,records,strict=True) if c[field]==value])

    return dict(all=pooled(records),passed=group('success',True),failed=group('success',False),
                by_scene={s:group('split',s) for s in FAMILIES},cases=cases,
                weights=digest(vision.WEIGHTS),files=files)


def audit(root,publish=False):
    path = root/'scores/sensing.json'
    if publish and path.exists():
        raise FileExistsError(path)
    result = report(root)
    if publish:
        save(path,result)
    else:
        compare(result,read(path),'V156 recursive estimates')
    print('All layouts',result['all'])
    print('Incomplete goals or neighbor breach',result['failed'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
