"""V119. Predict peak out-of-plane excursions during a commanded stroke."""
import numpy as np

from . import robot


def inclination(q):
    # XYZW. Angle of object-local +Z relative to the table normal.
    sq = (q*q).sum(-1)
    if not np.isfinite(sq).all() or (abs(sq-1.)>1.e-3).any():
        raise ValueError('Invalid orientation')
    return np.degrees(2*np.arcsin(np.sqrt(np.clip((q[...,:2]**2).sum(-1)/sq,0,1))))


def features(state,cmd,after,mu):
    """One row per object and verified first stroke, with no privileged measurements."""
    start,stop = cmd[:,None,:2],cmd[:,None,2:4]
    xyz = state[None,:,:3]
    p = xyz[:,:,:2]
    ray = stop-start
    length = np.linalg.norm(ray,axis=-1)
    unit = ray/length.clip(1.e-8)[:,:,None]
    t = np.clip(((p-start)*unit).sum(-1),0.,length)
    delta = after[:,:,:3]-xyz
    approach = np.linalg.norm(p-start-t[:,:,None]*unit,axis=-1)
    travel = np.linalg.norm(delta[:,:,:2],axis=-1)
    near = np.linalg.norm(after[:,:,None,:2]-after[:,None,:,:2],axis=-1)
    nearest = (near+np.eye(3)).min(-1)
    speed = length/cmd[:,4:5]
    x = np.broadcast_arrays(np.arange(3)[None,:]==0,(float(mu)-.34)/.12,length/.10,speed/.20,
           (approach-.05)/.03,(np.linalg.norm(p-stop,axis=-1)-.05)/.04,
           (nearest-.065)/.03,travel/.03,np.minimum(travel/.004,1.),
           abs(delta[:,:,2])/.002,inclination(state[None,:,3:7])/2.,
           inclination(after[:,:,3:7])/2.,travel.max(1,keepdims=True)/.08,
           abs((delta[:,:,:2]*unit).sum(-1))/.03,
           abs(unit[:,:,0]*delta[:,:,1]-unit[:,:,1]*delta[:,:,0])/.01,
           1.-np.abs((state[None,:,3:7]*after[:,:,3:7]).sum(-1)))
    out = np.stack(x,axis=-1).clip(-5.,5.)
    if not np.isfinite(out).all():
        raise ValueError('Bad tilt features')
    return out


def load(path=robot.TIP):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in ('mean','scale','weights','bias')}


def probabilities(net,x):
    logits = ((x-net['mean'])/net['scale'])@net['weights']+net['bias']
    p = 1./(1.+np.exp(-logits.clip(-30.,30.)))
    return np.minimum.accumulate(p,axis=-1)


def predict(net,state,cmd,after,mu):
    p = probabilities(net,features(state,cmd,after,mu))
    # Warning score, not a calibrated probability of tipping. Stronger weight on the severe tail.
    score = (p@np.array([.35,.65,3.])).max(axis=1)
    # Expand the sparse-event tail. A weighted severity of .0074 triggers faster imaging.
    return ((score-.0065)/.006).clip(0.,1.),p
