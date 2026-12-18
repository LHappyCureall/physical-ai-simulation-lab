"""Recompute V16 forecasts, accepted markerless updates and paired actions."""
import argparse
import json
from pathlib import Path
import numpy as np

from pose_lab.score import archive, distance, window, metrics, project
from .inertial import stabilize
from pose_lab.representation import STRIDE
from pose_lab.geometry import HZ
from . import protocol
from .arm_score import evaluate as robot_score, _scan_errors
from .model import load, forecast, push
from .observations import observe, digest


def refreshed(initial, force, layout, model, updates, hz, inertial=False):
    """Batch segments between reliable observations. All corrections take effect later."""
    b,steps = force.shape[:2]
    period = HZ//hz
    if steps%period or period%STRIDE or updates.shape!=(b,steps//period-1,3,13):
        raise ValueError('Incomplete burst schedule')
    target = np.empty((b,steps//STRIDE,3,7))
    hold = np.empty_like(target)
    groups = {}
    for i in range(b):
        valid = np.flatnonzero(np.isfinite(updates[i]).all((1,2)))
        edges = np.r_[0,(valid+1)*period,steps]
        for start,end in zip(edges[:-1],edges[1:]):
            state = initial[i] if start==0 else updates[i,start//period-1]
            groups.setdefault(end-start,[]).append((i,start,end,state))
    for records in groups.values():
        s = np.stack([entry[3] for entry in records])
        f = np.stack([force[i,start:end] for i,start,end,_ in records])
        poses = forecast(s,f,layout,model)
        if inertial:
            poses = stabilize(s,poses,layout)
        for (i,start,end,state),seq in zip(records,poses):
            target[i,start//STRIDE:end//STRIDE] = seq
            hold[i,start//STRIDE:end//STRIDE] = state[:,:7]
    return project(target,layout),hold


def group(poses, truth, pair, layout):
    first, second = window(pair),window(pair,True)
    methods = {k:metrics(p,truth,first,second,layout) for k,p in poses.items()}
    for entry in methods.values():
        for k in ('xyz_mm','angle_deg'):
            curve = np.asarray(entry[k]['curve'])
            entry[k]['blocks_6s'] = curve.reshape(-1,60).mean(1).tolist()
    return dict(worlds=len(pair),post_worlds=len(first[0]),repeat_worlds=len(second[0]),methods=methods)


def motion(data, key, model, out=None):
    s,f,pair,_,sha = archive(data,key,experiment=protocol)
    atlas = json.loads((data/'atlas.json').read_text())
    filename = f'{key}_camera.npz'
    if (atlas['smoke'] or atlas['scan_only'] or atlas['worlds']!=list(range(8))
            or digest(data/filename)!=atlas['files'][filename]['sha256']):
        raise ValueError('Invalid camera archive')
    layout,ticks,samples,obs = observe(data/filename,sha,len(f[0]))
    print(key,'camera decoded',flush=True)
    truth = s[:,STRIDE::STRIDE,:,:7]
    raw = forecast(s[:,0],f,layout,model)
    pred = project(raw,layout)
    hold = np.broadcast_to(s[:,:1,:,:7],truth.shape)
    score = group(dict(hold=hold,raw=raw,forecast=pred),truth,pair,layout)
    n = len(obs)
    exact,_ = refreshed(s[:n,0],f[:n],layout,model,s[:n,HZ//5:-1:HZ//5],5)
    slow,_ = refreshed(s[:n,0],f[:n],layout,model,obs[:,4::5],1)
    optical,stick = refreshed(s[:n,0],f[:n],layout,model,obs,5)
    methods = dict(open=pred[:n],slow=slow,optical=optical,reset=exact,hold=stick)
    if key=='spincheck':
        methods['stabilized'],_ = refreshed(s[:n,0],f[:n],layout,model,obs,5,inertial=True)
    camera = group(methods,truth[:n],pair[:n],layout)
    valid = np.isfinite(samples).all(-1)
    xyz,angle = distance(samples[valid],s[:n,ticks][valid])
    ok = np.isfinite(obs).all((2,3))
    camera.update(accepted=int(ok.sum()),scheduled=int(ok.size),accepted_1hz=int(ok[:,4::5].sum()),
                  observed=int(valid.sum()),total=int(valid.size),xyz_mm=float(xyz.mean()),
                  angle_deg=float(angle.mean()),within_3mm_5deg=int(((xyz<3)&(angle<5)).sum()),
                  scan=_scan_errors(layout,protocol.layouts(key,0,1)[0]))
    score['camera'] = camera
    if out is not None:
        for i in range(n):
            events = np.r_[False,(pair[i]>.001).reshape(truth.shape[1],-1).any(1)]
            updates = np.zeros_like(events)
            updates[2:-1:2] = ok[i]
            values = dict(events=events,updates=updates,truth=s[i,::STRIDE,:,:7])
            for j,a in enumerate(layout):
                values[f'cells_{j}'] = a
            for label,seq in [('forecast',pred),('reset',exact),('optical',optical)]:
                values[label] = np.concatenate((s[i,:1,:,:7],seq[i]))
            np.savez_compressed(out/f'rgbd-{key}-{i:03}.npz',**values)
    for k,v in camera['methods'].items():
        print(key,k,[round(v[m][stat],3) if v[m][stat]!=None else None
                     for stat in ('mean','repeat') for m in ('xyz_mm','angle_deg')],flush=True)
    return score,layout


def paddle(data, model, layout):
    s,_,pair,contact,_ = archive(data,'armtest',experiment=protocol)
    initial,cmd = protocol.tabletop('armtest')
    pred = push(initial[:,:,:7],cmd,layout,model,False)
    shuffled = push(initial[:,:,:7],np.roll(cmd,1,axis=0),layout,model,False)
    fut = s[:,STRIDE::STRIDE,:,:7]
    scores = {}
    for name,p in [('hold',np.broadcast_to(initial[:,None,:,:7],fut.shape)),
                   ('shuffled',shuffled),('model',pred)]:
        pos,rot = distance(p,fut)
        scores[name] = dict(target_mm=float(pos[:,-1,0].mean()),target_deg=float(rot[:,-1,0].mean()),
                            all_mm=float(pos.mean()),all_deg=float(rot.mean()))
    return dict(worlds=len(s),tool_contact=int((contact>.001).any((1,2)).sum()),
                object_contact=int((pair>.001).any((1,2,3)).sum()),methods=scores)


def evaluate(root,data,robot,out=None):
    weights = root/'model/weights.npz'
    model = load(weights)
    examples = out/'examples' if out else None
    if out:
        examples.mkdir(parents=True,exist_ok=False)
    results = {}
    for key in ('test','long'):
        results[key],layout = motion(data,key,model,examples)
        if key=='test':
            results['paddle'] = paddle(data,model,layout)
    results['robot'] = robot_score(robot,weights,'test')
    if out:
        for k,row in results.items():
            (out/f'{k}.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n',
                                        encoding='utf8',newline='\n')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','data','robot','out'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    evaluate(args.root,args.data,args.robot,args.out)
