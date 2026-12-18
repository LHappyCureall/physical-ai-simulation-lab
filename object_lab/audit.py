"""Recompute checkpoint selection, validation calibration and all V17/V18 results."""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.audit import read, compare
from pose_lab.representation import matrices
from .model import FREE, TOOL, WIDTH, identify, run
from .protocol import POOL, DEV, TEST, SPLITS
from .planner import load_models
from .score import KEYS, evaluate
from .observations import digest
from .diagnostics import diagnostics


def validate(root):
    trace = read(root/'model/train.json')
    best = min(trace['history'],key=lambda r:r['score'])
    w = load_models(root/'model/weights.npz')
    if (trace['selected']!=best['step'] or trace['steps']!=36000
            or trace['history'][-1]['step']!=trace['steps']
            or sum(v.size for k,v in w.items() if k!='gain')!=trace['parameters']):
        raise ValueError('Wrong selection, step count or parameter count')
    if len(set(POOL+DEV+TEST))!=71 or len(POOL)!=58 or set(DEV)&set(TEST):
        raise ValueError('Unexpected shape split')
    source = root/'training'
    manifest = read(source/'packed.json')
    for key in ('train2','train3','train4','armtrain','val3','armval'):
        p = source/f'{key}.npz'
        if digest(p)!=manifest[key]:
            raise ValueError(f'Packed data changed for {key}')
        b,n,t,_ = SPLITS[key]
        with np.load(p) as d:
            if (d['x'].shape!=(b,t*10+1,n,15) or d['hit'].shape!=(b,t*10,n,n)
                    or not all(len(v)==b and np.isfinite(v).all() for v in d.values())):
                raise ValueError(f'Missing or invalid arrays for {key}')
            ids = POOL if 'train' in key else DEV[:n]
            if set(d['ids'].ravel())!=set(ids):
                raise ValueError(f'Shape overlap for {key}')
    calibration = read(root/'model/calibration.json')
    score = 0.
    for hand,key in enumerate(('val3','armval')):
        with np.load(source/f'{key}.npz') as d:
            x = d['x']
            z = identify(d['p'],w,x.shape[2])
            mae = abs((z[...,:2]-d['y'])*WIDTH)
            delta,log,_ = run(x[:,0],d['g'],d['a'],z,d['u'],w,hand)
        scale = TOOL if hand else FREE
        err = delta[...,:3]*scale[:3]-(x[:,1:,:,:3]-x[:,:1,:,:3])*FREE[:3]
        sigma = np.exp(log)*scale[0]
        if hand:
            err,sigma,mae = err[:,-1,0],sigma[:,-1,0],mae[:,0]
        prop = mae.reshape(-1,2).mean(0)
        dist = np.linalg.norm(err,axis=-1).mean()*1000
        actual = np.sqrt(np.mean(np.sum(err[...,:2]**2,-1)))
        predicted = np.sqrt(np.mean(sigma**2))
        compare(dict(observed_mm=float(actual*1000),predicted_mm=float(predicted*1000),
                     multiplier=float(actual/predicted)),calibration[key],key)
        np.testing.assert_allclose(w['gain'][hand],actual/predicted,atol=1.e-5)
        if hand:
            np.testing.assert_allclose([dist,*prop],[best[k] for k in ('target_mm','hand_mass','hand_friction')],
                                       atol=.0002)
            score += 4.*dist+60.*prop.sum()
        else:
            r = matrices(x[...,3:9].astype(float))
            rel = r[:,1:]@r[:,:1].swapaxes(-2,-1)
            angle = (Rotation.from_rotvec(delta[...,3:].reshape(-1,3))*
                     Rotation.from_matrix(rel.reshape(-1,3,3)).inv()).magnitude()
            deg = np.rad2deg(angle).mean()
            # FP32 accumulation differs between cuDNN and NumPy over 120 GRU steps.
            np.testing.assert_allclose([dist,deg],[best['xyz_mm'],best['angle_deg']],atol=.01)
            np.testing.assert_allclose(prop,[best['mass'],best['friction']],atol=1.e-5)
            score += dist+.6*deg+100.*prop.sum()
    np.testing.assert_allclose(score,best['score'],atol=.02)


def audit(root):
    validate(root)
    for key in KEYS:
        result = evaluate(root,key)
        compare(result,read(root/f'scores/{key}.json'),key)
        print('Replayed',key,flush=True)
    compare(diagnostics(root),read(root/'scores/diagnostics.json'),'diagnostics')
    print('V17/V18 verified. Shared checkpoint, 208 tumbling worlds, 288 paddle actions, '
          '8 RGB-D sequences and 48 Franka trials.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    audit(parser.parse_args().root)
