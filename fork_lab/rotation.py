"""V66. A reflection-odd angular innovation fitted to measured executed contacts."""
from argparse import ArgumentParser

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from reach_lab import residual
from . import robot


def yaw(s):
    x,y,z,w = np.moveaxis(np.asarray(s)[...,3:7],-1,0)
    return np.arctan2(2*(x*y+w*z),1-2*(y*y+z*z))


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def features(observed,commands,path,mu,mass,impulse):
    u,p = np.array(commands,float),np.array(path,float)
    if u.ndim!=2 or u.shape[1]!=5 or p.shape!=(len(u),3,7) or not len(u):
        raise ValueError('Need one three-body pose per action')
    old = np.concatenate((np.asarray(observed)[None],p[:-1]))
    d = u[:,2:4]-u[:,:2]
    length = np.linalg.norm(d,axis=1)
    axis = d/np.maximum(length[:,None],1.e-8)
    cross = np.column_stack((-axis[:,1],axis[:,0]))
    advance = p[:,0,:2]-old[:,0,:2]
    lever = ((u[:,:2]-old[:,0,:2])*cross).sum(1)/.025
    lateral = (advance*cross).sum(1)/.010
    drift = np.linalg.norm(p[:,1:,:2]-old[:,1:,:2],axis=-1).max(1)/.010
    angle = wrap(yaw(p[:,0])-yaw(old[:,0]))/.3
    odd = np.column_stack((angle,lever,lateral)).clip(-4.,4.)
    scale = np.ones(len(u))
    even = np.column_stack((scale,abs(angle),abs(lever),np.linalg.norm(advance,axis=1)/.04,
                            drift,(mu-.3)*5*scale,(mass-.22)*10*scale,
                            length/np.maximum(u[:,4],.05)/.2,impulse*scale)).clip(-3.,3.)
    result = (odd[:,:,None]*even[:,None,:]).reshape(len(u),-1)
    if not np.all(np.isfinite(result)):
        raise ValueError('Nonfinite angular features')
    return result


def apply(weights,observed,commands,path,mu,mass,impulse):
    x = features(observed,commands,path,mu,mass,impulse)
    # A forecast only has the last measured hand impulse. Keep it frozen.
    change = np.clip(x@weights,-.14,.14)
    total = np.clip(np.cumsum(change),-.24,.24)
    corrected = np.array(path,float)
    delta = np.zeros((len(total),3))
    delta[:,2] = total
    corrected[:,0] = residual.apply(corrected[:,0],delta)
    return corrected,total


def load(path=robot.ROTATION):
    with np.load(path,allow_pickle=False) as z:
        weights = z['weights']
    if weights.shape!=(27,) or not np.isfinite(weights).all():
        raise ValueError('Invalid angular weights')
    return weights


def data():
    rows,files = [],{}
    for archive,n,cut in [('terminal',54,46),('budget',27,22),('clearance',27,22)]:
        for split in robot.FAMILIES[:2 if n==54 else 4]:
            for i in range(n):
                stem = robot.ROOT.parent/archive/'paired'/split/f'full-{i:03d}'
                for ext in ('.json','.npz'):
                    f = stem.with_suffix(ext)
                    files[f.relative_to(robot.ROOT.parent).as_posix()] = digest(f)
                plans = read(stem.with_suffix('.json'))['plans']
                with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                    s,u,t,hand,states = (z[k] for k in ('observed','actions','ticks','paddle','state'))
                for k in range(1,len(u)):
                    r = plans[k]
                    x = features(s[k],u[k:k+1],r['predicted'][:1],r['estimated_friction'],
                                 r['estimated_mass'],float(hand[t[k-1]:t[k]].sum(dtype=float)))[0]
                    target = wrap(yaw(states[t[k+1],0])-yaw(r['predicted'][0][0]))
                    rows.append((x,target,i<cut))
    x,y,fit = zip(*rows)
    return np.stack(x),np.array(y),np.array(fit),files


def train(publish=False):
    dst = robot.ROTATION
    log = dst.with_name('fit.json')
    if publish and (dst.exists() or log.exists()):
        raise FileExistsError('Refusing to overwrite rotation model')
    x,y,fit,files = data()
    a,b = x[fit],y[fit]
    weights = np.zeros(a.shape[1])
    for _ in range(12):
        w = .09/np.maximum(.09,np.abs(a@weights-b))
        weights = np.linalg.solve(a.T@(a*w[:,None])+20.*np.eye(a.shape[1]),a.T@(w*b))
    def metrics(mask):
        e = y[mask]
        corrected = wrap(e-np.clip(x[mask]@weights,-.14,.14))
        return dict(n=len(e),before_deg=float(np.rad2deg(abs(e)).mean()),
                    after_deg=float(np.rad2deg(abs(corrected)).mean()))
    record = dict(train=metrics(fit),held=metrics(~fit),sources=files)
    if publish:
        dst.parent.mkdir(parents=True,exist_ok=True)
        np.savez(dst,weights=weights)
        save(log,record)
    else:
        np.testing.assert_allclose(weights,load(),atol=1.e-12,rtol=0.)
        compare(record,read(log),'angular fit')
    print(record['train'],record['held'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    train(**vars(cli.parse_args()))
