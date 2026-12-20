"""Fixed chronological replay stream. No access to the V52 test recordings."""
import json
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from reach_lab.residual import wrap, yaw
from . import response, robot


def inventory():
    ref = robot.ROOT.parent
    for study,mode in [('passage','full'),('return','v46')]:
        for s in ('low','high'):
            for i in range(52):
                yield ('archive' if i<42 else 'retention'),ref/study/'paired'/s/f'{mode}-{i:03d}'
    for s in ('low','high'):
        for folder in [ref/'discovery',ref/'discovery/passive']:
            for i in range(8):
                yield 'v49_'+s,folder/s/f'explore-{i:03d}'
    for s in ('low','high'):
        for i in range(8):
            yield 'v50_'+s,robot.ROOT/'explore'/s/f'explore-{i:03d}'
        for i in range(4):
            yield 'validation',robot.ROOT/'explore'/s/f'test-{i:03d}'


def records(stem):
    plans = json.loads(stem.with_suffix('.json').read_bytes())
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        t,observed,contacts = z['ticks'],z['observed'],z['contact']
        actions = z['actions']
    if len(t)!=len(actions)+1 or len(observed)!=len(t) or t[-1]!=len(contacts):
        raise ValueError('Incomplete observation history')
    for k in range(1,len(actions)):
        p = plans['plans'][k]
        if p['horizon']['body']!=0 or not np.isfinite(observed[k+1,0]).all():
            continue
        cmd = np.array(p['commands'][0])
        np.testing.assert_allclose(actions[k],cmd,atol=1.e-7)
        forecast = np.array(p['predicted'][0])
        x,basis = response.features(observed[k],cmd[None],forecast[None],p['estimated_friction'],
                                     p['estimated_mass'],plans['hand_impulse_Ns'][k-1])
        xy = basis[0]@(observed[k+1,0,:2]-forecast[0,:2])
        y = np.r_[xy,wrap(yaw(observed[k+1,0])-yaw(forecast[0]))]
        event = response.events(contacts[t[k]:t[k+1]])
        yield k,x[0],y,event


def build(*,historical=False):
    rows,inputs = [],{}
    for role,stem in inventory():
        if historical and role.startswith(('v50','validation')):
            continue
        key = stem.relative_to(robot.ROOT.parent).as_posix()
        inputs[key] = [digest(stem.with_suffix(ext)) for ext in ('.npz','.json')]
        for k,x,y,event in records(stem):
            rows.append((role,key,k,x,y,event))
    names = ('role','source','stroke','x','y','event')
    return dict(zip(names,map(np.array,zip(*rows)))),inputs
