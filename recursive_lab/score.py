"""Evaluate fixed open-loop, contact, visual, paddle and closed-loop test protocols."""
import argparse
from pathlib import Path
import numpy as np
import torch
from object_lab.model import free_sensor, identify, pack
from object_lab.check import validate
from object_lab.score import save
from object_lab.diagnostics import paired
from pose_lab.score import window, distance
from spatial_lab import model as prior
from spatial_lab.score import impacts, summarize
from unified_lab.shapes import catalog, offsets
from . import model, paddle, arm_score, vision
from .pack import WEIGHTS

KEYS = ('r23five','r23eight','arm24test','vision','local','robot')


def _sources(root,key):
    w = prior.load(WEIGHTS)
    data = root/('check' if key=='r24check' else 'data')
    meta = validate(data,key)
    arm = key.startswith('arm')
    with np.load(data/f'{key}.npz') as d:
        s,f,cmd,truth,pair = d['state0'],d['force'],d['cmd'],d['state'][:,12::12],d['pair']
        layout = [offsets(catalog()[i]) for i in d['ids'][0]]
        sensors = pack(data,key)['p'] if arm else free_sensor(d['probe_state'],d['probe_force'])
    return w,meta,s,f,cmd,truth,pair,layout,identify(sensors,w,len(layout))


def test(root,key):
    w,meta,s,f,cmd,truth,pair,layout,z = _sources(root,key)
    full = prior.load(root/'model/weights.npz')
    reset = prior.load(root/'control/weights.npz')
    arm = key.startswith('arm')
    rows = {}
    if arm:
        reference = prior.push(s[...,:7],cmd,layout,w,z,branches=False)[0][:,-1]
        def score(pred):
            mm,angle = distance(pred,truth[:,-1,:,:7])
            return dict(target_mm=float(mm[:,0].mean()),target_deg=float(angle[:,0].mean()),
                        xyz_mm=float(mm.mean()),angle_deg=float(angle.mean()),
                        per_world_mm=mm[:,0].tolist(),per_world_deg=angle[:,0].tolist())
        rows['v21'] = score(reference)
        for mode in ('single','multi','reset','residual'):
            pred = paddle.predict(s[...,:7],cmd,layout,z,reset if mode=='reset' else full,
                                  'residual' if mode=='reset' else mode)
            rows[mode] = score(pred)
        gain = {k:paired(v['per_world_deg'],rows['residual']['per_world_deg'])
                for k,v in rows.items() if k!='residual'}
        return dict(capture=meta,methods=rows,target_gain_deg=gain)
    first,second,events = window(pair),window(pair,True),impacts(pair)
    def score(pred):
        return summarize(pred,truth[...,:7],layout,first,second,events,False)
    rows['v21'] = score(prior.forecast(s,f,layout,w,z)[0])
    for mode in ('single','multi','reset','no_spin','residual'):
        pred,twist,counts = model.forecast(s,f,layout,reset if mode=='reset' else full,
                                          z,'residual' if mode=='reset' else mode,stats=True)
        row = score(pred)
        row['contact_counts'] = counts
        row['twist'] = dict(velocity_m_s=float(np.linalg.norm(twist[...,:3]-truth[...,7:10],axis=-1).mean()),
                            omega_rad_s=float(np.linalg.norm(twist[...,3:]-truth[...,10:],axis=-1).mean()))
        rows[mode] = row
        print(key,mode,round(row['xyz_mm']['mean'],3),round(row['angle_deg']['mean'],3),flush=True)
    new = rows['residual']
    gain = {}
    for name,old in rows.items():
        if name=='residual':
            continue
        diff = {k:paired(old[k]['per_world'],new[k]['per_world']) for k in ('angle_deg','xyz_mm')}
        diff['second_deg'] = paired(old['impacts']['2']['by_world_deg'],new['impacts']['2']['by_world_deg'])
        gain[name] = diff
    return dict(capture=meta,methods=rows,gain=gain,repeat_worlds=len(second[0]))


def evaluate(root,key):
    torch.set_num_threads(1)
    if key=='vision':
        with np.load(root/'data/r23five.npz') as d:
            z = identify(free_sensor(d['probe_state'][:8],d['probe_force'][:8]),prior.load(WEIGHTS),5)
        return vision.evaluate(root/'data',prior.load(root/'model/weights.npz'),z)
    if key=='local':
        from .local import evaluate as local
        return local(root)
    if key=='robot':
        return arm_score.evaluate_both(root/'robot',root/'model/weights.npz')
    return test(root,key)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--keys',nargs='+',choices=KEYS,default=KEYS)
    args = cli.parse_args()
    for key in args.keys:
        save(args.root/f'scores/{key}.json',evaluate(args.root,key))
        print(key,'complete',flush=True)
