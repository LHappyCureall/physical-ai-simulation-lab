"""Independent impulse, full-horizon, collision-window and sensor replays."""
from pathlib import Path
import argparse
import numpy as np
from object_lab.check import validate
from object_lab.score import errors, graph_metrics, save
from object_lab.model import identify, pack
from object_lab.diagnostics import paired
from pose_lab.score import distance, metrics, window
from constrained_lab import model as earlier
from constrained_lab.overlap import measure
from unified_lab.shapes import catalog, offsets
from . import arm_score, vision, numerics
from .model import forecast, push, load


def impacts(pair):
    """Only starts separated by 12 quiet ticks count. Require a full 1 s scoring window."""
    hit = (pair>.001).any((2,3))
    events = []
    for row in hit:
        ticks = np.flatnonzero(row)
        if not len(ticks):
            events.append([])
            continue
        starts = ticks[np.r_[True,np.diff(ticks)>12]]//12
        events.append(starts[starts+10<=len(row)//12])
    return {str(k):[(i,int(ts[k-1])) for i,ts in enumerate(events) if len(ts)>=k]
            for k in (1,2,4,8,12)}


def summarize(pred,truth,layout,first,repeat,events,arm):
    result = metrics(pred,truth,first,repeat,layout)
    xyz,ang = distance(pred,truth)
    if arm:
        result.update(target_deg=float(ang[:,-1,0].mean()),target_mm=float(xyz[:,-1,0].mean()))
    else:
        result['six_second_deg'] = ang.mean((0,2)).reshape(-1,60).mean(-1).tolist()
        result['impacts'] = {}
        for key,windows in events.items():
            if not windows:
                continue
            take = lambda x:np.asarray([x[i,j:j+10].mean() for i,j in windows])
            result['impacts'][key] = dict(worlds=len(windows),angle_deg=float(take(ang).mean()),
                                           xyz_mm=float(take(xyz).mean()),by_world_deg=take(ang).tolist())
    result['pair_overlap'] = measure(pred,layout)
    return result


def dynamics(root,key):
    src = root/'data'
    w = load(root/'model/weights.npz')
    control = load(root/'control/weights.npz')
    base = load(Path(__file__).resolve().parents[1]/'reference/constrained/model/weights.npz')
    meta = validate(src,key)
    d = pack(src,key)
    with np.load(src/f'{key}.npz') as a:
        s,f,state,cmd,pair = a['state0'],a['force'],a['state'][:,12::12],a['cmd'],a['pair']
    arm = key.startswith('arm')
    layout = [offsets(catalog()[i]) for i in d['ids'][0]]
    z = identify(d['p'],w,len(layout))
    first,repeat,events = window(pair),window(pair,True),impacts(pair)
    truth = state[...,:7]
    rows = {}
    result = dict(capture=meta,methods=rows,repeat_worlds=len(repeat[0]))
    ref = (earlier.push(s[...,:7],cmd,layout,base,z,endpoint=False)[0] if arm else
           earlier.forecast(s,f,layout,base,z)[0])
    rows['v19'] = summarize(ref,truth,layout,first,repeat,events,arm)
    for name,net,opts in [('control',control,dict(impulse=False)),('neural',w,dict(impulse=False)),
                          ('no_torque',w,dict(torque=False)),('no_friction',w,dict(friction=False)),
                          ('ground_only',w,dict(pairs=False)),('full',w,{})]:
        if arm:
            pred,e = push(s[...,:7],cmd,layout,net,z,endpoint=False,branches=False,**opts)
        else:
            pred,e = forecast(s,f,layout,net,z,**opts)
        row = summarize(pred,truth,layout,first,repeat,events,arm)
        row['twist'] = dict(omega_rad_s=float(np.linalg.norm(e['omega']-state[...,10:],axis=-1).mean()),
                            velocity_m_s=float(np.linalg.norm(e['velocity']-state[...,7:10],axis=-1).mean()))
        rows[name] = row
        if name=='full':
            xy = np.linalg.norm(pred[...,:2]-truth[...,:2],axis=-1)
            rms = e['rms']
            result['uncertainty'] = errors(xy[:,-1,0],rms[:,-1,0]) if arm else errors(xy,rms)
            result['graph'] = graph_metrics(e['prob'],d['hit'])
        del pred,e
    new = rows['full']
    comparisons = {}
    for name,old in rows.items():
        if name=='full':
            continue
        diff = {k:paired(old[k]['per_world'],new[k]['per_world']) for k in ('angle_deg','xyz_mm')}
        if not arm and '2' in new['impacts']:
            diff['repeat_deg'] = paired(old['impacts']['2']['by_world_deg'],new['impacts']['2']['by_world_deg'])
        comparisons[name] = diff
    result['gain'] = comparisons
    return result


KEYS = ('s21five','s21eight','arm22test','numerics','vision','robot','engine','budget')


def evaluate(root,key):
    if key=='budget':
        from .budget import evaluate as sensitivity
        return sensitivity(root)
    if key=='engine':
        from .engine import evaluate as replay
        return replay(root)
    if key=='vision':
        w = load(root/'model/weights.npz')
        return vision.evaluate(root/'data',w,identify(pack(root/'data','s21five')['p'][:8],w,5))
    if key=='robot':
        return arm_score.evaluate_both(root/'robot',root/'model/weights.npz')
    if key=='numerics':
        return numerics.evaluate(root)
    return dynamics(root,key)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json',evaluate(args.root,key))
        print(key,'complete',flush=True)
