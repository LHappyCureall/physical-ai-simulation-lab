"""Calibrate two readout decay constants on development worlds, confirm on a fresh split."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from object_lab.check import validate
from object_lab.diagnostics import paired
from object_lab.model import identify, free_sensor, CENTER, WIDTH
from object_lab.score import save
from pose_lab.score import distance, window, project
from constrained_lab.separate import repair
from constrained_lab.overlap import measure
from spatial_lab import model as prior
from spatial_lab.score import impacts, summarize
from unified_lab.shapes import catalog, offsets
from .model import forecast
from .pack import WEIGHTS, load


DECAYS = ('0','1','3','6','12','24','48','always')


def weight(key,steps):
    if key=='0' or key=='always':
        return np.full((1,steps,1,1),float(key=='always'))
    return np.exp(-np.arange(1,steps+1)/(10.*float(key)))[None,:,None,None]


def blend(old,recurrent,position,rotation):
    """Blend positions and interpolate along the shorter SO(3) arc."""
    n = old.shape[1]
    if old.shape!=recurrent.shape or old.shape[-1]!=7:
        raise ValueError('Inconsistent forecasts')
    def rot(x):
        return Rotation.from_quat(x[...,3:7].reshape(-1,4))
    a,b = rot(old),rot(recurrent)
    rv = (b*a.inv()).as_rotvec().reshape(*old.shape[:-1],3)
    dq = Rotation.from_rotvec((rv*weight(rotation,n)).reshape(-1,3))
    p = old[...,:3]+(recurrent[...,:3]-old[...,:3])*weight(position,n)
    return np.concatenate((p,(dq*a).as_quat().reshape(*old.shape[:-1],4)),axis=-1)


def predict(x,f,ids,z,w,base):
    if not np.all(ids==ids[:1]):
        raise ValueError('Expected a shared layout')
    layout = [offsets(catalog()[i]) for i in ids[0]]
    old = prior.forecast(x,f,layout,base,z)[0]
    rec = forecast(x,f,layout,w,z)
    return old,rec,layout


def calibrate(root,w,base):
    d = load(root/'training','r23val')
    s = d['state']
    old,rec,_ = predict(s[:,0],np.repeat(d['force'],2,axis=1),d['ids'],d['z'],w,base)
    rows = {}
    for key in DECAYS:
        xyz,angle = distance(blend(old,rec,key,key),s[:,6::6,:,:7])
        rows[key] = dict(mm=float(xyz.mean()),deg=float(angle.mean()))
    return dict(split='r23val',worlds=len(s),seconds=48,candidates=rows,
                position=min(rows,key=lambda k:rows[k]['mm']),rotation=min(rows,key=lambda k:rows[k]['deg']))


def evaluate(root):
    torch.set_num_threads(1)
    w,base = prior.load(root/'model/weights.npz'),prior.load(WEIGHTS)
    choice = calibrate(root,w,base)
    print('Validation',choice,flush=True)
    key = 'r24blend'
    src = root/'confirm'
    meta = validate(src,key)
    with np.load(src/f'{key}.npz') as d:
        code = identify(free_sensor(d['probe_state'],d['probe_force']),base,8)
        old,rec,layout = predict(d['state0'],d['force'],d['ids'],code,w,base)
        mixed = blend(old,rec,choice['position'],choice['rotation'])
        truth,pair = d['state'][:,12::12,:,:7],d['pair']
    events = impacts(pair)
    first,second = window(pair),window(pair,True)
    methods = {k:summarize(x,truth,layout,first,second,events,False)
               for k,x in [('v21',old),('residual',rec),('blend',mixed)]}
    # Exploratory geometry check after observing raw interpolation artifacts.
    # No new fitted parameters. Freeze rotations, clip arena bounds and run
    # the archived V19 tile separation rule, independently at each endpoint.
    mass = CENTER[0]+WIDTH[0]*code[...,0].clip(-1.,1.)
    feasible = repair(project(mixed,layout),layout,mass)
    np.testing.assert_array_equal(feasible[...,3:],mixed[...,3:])
    methods['projected'] = summarize(feasible,truth,layout,first,second,events,False)
    for key,pred in [('blend',mixed),('projected',feasible)]:
        methods[key]['every_pair'] = measure(pred,layout,stride=1)
    gains = {}
    for name in ('v21','residual'):
        gains[name] = {k:paired(methods[name][k]['per_world'],methods['blend'][k]['per_world'])
                       for k in ('xyz_mm','angle_deg')}
    gains['v21_vs_projected'] = paired(methods['v21']['xyz_mm']['per_world'],
                                       methods['projected']['xyz_mm']['per_world'])
    return dict(validation=choice,capture=meta,methods=methods,gain=gains)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    save(args.root/'scores/blend.json',evaluate(args.root))
