"""V81. Predict reachable target motion under neighbor drift and contact constraints."""
import numpy as np
from drive_lab import backward as base
from drive_lab.backward import margins, steering
from reach_lab import contact
from . import robot

RISK_LIMIT = .20
DRIFT = .020


def load(path=robot.DRIVE):
    with np.load(path,allow_pickle=False) as z:
        beta, risk = z['weights'], z['risk']
    if beta.shape!=(14,) or risk.shape!=(10,) or not np.isfinite(np.r_[beta,risk]).all():
        raise ValueError('Invalid bound model')
    return beta, risk


def encounter(geometry,axis):
    """Earliest positive ray hit of each neighboring tile cloud by a moving target.

    A tile pair is approximated by two disks of combined radius 28 mm. Drop
    separating pairs. The ray direction is fixed during each continuous solve.
    """
    tiles = geometry[0]
    d = (tiles[1:,:,None]-tiles[0]).reshape(2,-1,2)
    along = (axis@d.reshape(-1,2).T).reshape(len(axis),2,-1)
    chord = .028**2 - (d*d).sum(-1)[None] + along**2
    hit = np.maximum(0.,along-np.sqrt(chord.clip(min=0.)))
    return np.where((along>0.) & (chord>=0.),hit,.25).min(-1)


def impulse(progress,entry):
    """Smoothed normal displacement complementarity, with its implicit derivative.

    Solve lambda*(lambda + gap) = epsilon^2 for the positive root, where
    gap = entry - progress. Equal effective masses share the compression.
    """
    gap = entry-progress[:,None]
    scale = np.sqrt(gap*gap+4*.001**2)
    force = .5*(scale-gap)
    return .5*force,.5*force/scale


def drift(state,origin,axis,advance,entry):
    push,jac = impulse(advance,entry)
    start = state[1:,:2]-origin[1:,:2]
    delta = start[None]+push[:,:,None]*axis[:,None]
    final = np.sqrt((delta*delta).sum(-1)+1.e-12)
    slope = (delta*axis[:,None]).sum(-1)*jac/final
    # Max over the start and end of each monotone proxy contact segment.
    prior = np.linalg.norm(start,axis=1)
    return np.maximum(prior,final),np.where(prior>final,0.,slope)


def features(state,origin,axis,lever,drive,advance,entry,mu,mass):
    peak,_ = drift(state,origin,axis,advance,entry)
    prior = np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()
    gap = entry.min(-1)-advance
    d = np.minimum(1.5,drive/.08)
    x = np.clip(-gap/.030,-1.,2.)
    l = abs(lever)/.03
    y = peak.max(1)/.020
    one = np.ones(len(axis))
    return np.stack([one,d,x,x.clip(min=0.),l,d*l,y,one*prior/.02,
                     one*(mu-.3)/.2,one*(mass-.23)/.1],1)


def predict(weights,state,origin,axis,lever,drive,entry,mu,mass):
    travel = base.predict(weights[0],state,axis,lever,drive,mu,mass)
    x = features(state,origin,axis,lever,drive,travel,entry,mu,mass)
    risk = 1./(1.+np.exp(-(x@weights[1]).clip(-32.,32.)))
    return travel,risk


def optimize(state,origin,axis,wanted,entry):
    """Two diagonal Gauss–Newton updates on 35 target translations in parallel."""
    p = wanted.copy()
    for _ in range(2):
        peak,J = drift(state,origin,axis,p,entry)
        active = np.maximum(0.,peak-.016)
        grad = p-wanted+24.*(J*active).sum(1)
        H = 1.+24.*(J**2*(active>0.)).sum(1)
        p = np.clip(p-grad/H,.003,.116)
    return p


def invert(weights,state,goal,mu,mass,geometry,origin):
    delta,angles,axis,lever = steering(state,goal)
    entry = encounter(geometry,axis)
    desired = optimize(state,origin,axis,np.clip(axis@delta,.004,.116),entry)
    drive = desired.copy()
    for _ in range(2):
        move = base.predict(weights[0],state,axis,lever,drive,mu,mass)
        drive = np.clip(drive+desired-move,.005,.124)
    request = np.clip(np.concatenate((drive,.87*drive,1.10*drive+.002)),.004,.124)
    a,l = np.tile(axis,(3,1)),np.tile(lever,3)
    cmd,ok = contact.rays(geometry,state[0,:2],np.tile(angles,3),l,request)
    pred,risk = predict(weights,state,origin,a,l,request,np.tile(entry,(3,1)),mu,mass)
    err = np.linalg.norm(pred[:,None]*a-delta,axis=1)
    ids = np.flatnonzero(ok)
    return cmd[ids[np.argsort((err+.045*risk)[ids],kind='stable')[:12]]]


def envelope(weights,state,goal,layout,mu,mass,origin):
    delta,angles,axis,lever = steering(state,goal)
    distance = np.linalg.norm(delta)
    if distance<1.e-8:
        return 0.,0.,0
    if np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()>DRIFT:
        return 0.,float(distance),0
    geometry = contact.frame(state,layout)
    entry = encounter(geometry,axis)
    # Include a contact-limited drive and a near-finish drive at each heading.
    target = np.clip(axis@delta+.005,.006,.116)
    drive = np.r_[np.repeat([.012,.025,.044,.070,.112],35),target,
                  np.clip(entry.min(-1)+.021,.006,.112)]
    a,l,e = np.tile(axis,(7,1)),np.tile(lever,7),np.tile(entry,(7,1))
    _,ok = contact.rays(geometry,state[0,:2],np.tile(angles,7),l,drive,margin=.006)
    move,risk = predict(weights,state,origin,a,l,drive,e,mu,mass)
    peak,_ = drift(state,origin,a,move,e)
    keep = ok & (risk<=RISK_LIMIT) & (peak.max(1)<=DRIFT)
    if not keep.any():
        return 0.,float(distance),0
    endpoint = move[keep,None]*a[keep]
    limit = (endpoint@delta).max()/distance
    error = min(distance,np.linalg.norm(endpoint-delta,axis=1).min())
    return float(limit),float(error),int(keep.sum())


def evaluate(weights,state,goal,layout,mu,mass,remaining,origin):
    limit,residual,_ = envelope(weights,state,goal,layout,mu,mass,origin)
    if remaining==3:
        residual = max(0.,residual-.5*limit)
    return limit,residual
