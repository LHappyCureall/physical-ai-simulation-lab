"""V77. Invert an observed drive-to-travel law and back up from reachable finishes."""
import numpy as np

from reach_lab import contact
from . import robot


def features(state,axis,lever,travel,mu,mass):
    """Condition on stroke geometry and inferred properties, before the push."""
    side = np.stack((-axis[:,1],axis[:,0]),axis=1)
    others = state[1:,:2]-state[0,:2]
    ahead = axis@others.T
    gap = np.hypot(np.maximum(0.,ahead-travel[:,None]),side@others.T)
    clearance = np.where(ahead>0,gap,.19).min(axis=1)
    block = np.clip((.10-clearance)/.06,0.,1.)
    x = np.clip(travel/.08,0.,1.6)
    l = np.minimum(abs(lever)/.03,1.6)
    m = (mass-.23)/.10
    f = (mu-.32)/.20
    unit = np.ones_like(l)
    return np.stack([unit,x,x*x,l,l*l,x*l,unit*f,x*f,l*f,unit*m,x*m,block,block*x,block*l],1)


def load(path=robot.DRIVE):
    with np.load(path,allow_pickle=False) as z:
        w = z['weights']
    if w.shape!=(14,) or not np.isfinite(w).all():
        raise ValueError('Invalid travel model')
    return w


def predict(weights,state,axis,lever,travel,mu,mass):
    """Robust regression of the residual relative to requested post-contact drive."""
    correction = features(state,axis,lever,travel,mu,mass)@weights
    return np.clip(travel+correction,0.,1.30*travel+.004)


def steering(state,goal):
    delta = goal-state[0,:2]
    angle = np.arctan2(delta[1],delta[0])
    turn = np.deg2rad(np.repeat([0.,-7.,7.,-17.,17.,-29.,29.],5))
    lever = np.tile([0.,-.011,.011,-.024,.024],7)
    headings = turn+angle
    axis = np.stack((np.cos(headings),np.sin(headings)),axis=1)
    return delta,headings,axis,lever


def invert(weights,state,goal,mu,mass,geometry):
    """Estimate paddle drive for a desired displacement, then trace admissible rays."""
    delta,angles,axis,lever = steering(state,goal)
    desired = np.clip(axis@delta,.004,.116)
    drive = desired.copy()
    for _ in range(2):
        move = predict(weights,state,axis,lever,drive,mu,mass)
        drive = np.clip(drive+desired-move,.005,.124)
    # Include shorter and longer chords to bracket response uncertainty.
    request = np.clip(np.concatenate((drive,.87*drive,1.10*drive+.002)),.004,.124)
    cmd,ok = contact.rays(geometry,state[0,:2],np.tile(angles,3),np.tile(lever,3),request)
    predicted = predict(weights,state,np.tile(axis,(3,1)),np.tile(lever,3),request,mu,mass)
    error = np.linalg.norm(predicted[:,None]*np.tile(axis,(3,1))-delta,axis=1)
    ids = np.flatnonzero(ok)
    return cmd[ids[np.argsort(error[ids],kind='stable')[:12]]]


def capacity(weights,state,goal,layout,mu,mass):
    """Maximum predicted progress over the finite admissible follow-up set."""
    delta,angles,axis,lever = steering(state,goal)
    dist = np.linalg.norm(delta)
    if dist<1.e-8:
        return 0.,0.
    # Four budgets include a short fallback when the full line is obstructed.
    drive = np.repeat([.014,.032,.063,.112],35)
    axis,lever = np.tile(axis,(4,1)),np.tile(lever,4)
    _,ok = contact.rays(contact.frame(state,layout),state[0,:2],np.tile(angles,4),lever,drive)
    if not ok.any():
        return 0.,float(dist)
    move = predict(weights,state,axis[ok],lever[ok],drive[ok],mu,mass)
    a = axis[ok]
    along = a@delta
    # Interpolate along each admissible direction up to its learned limit.
    error = np.linalg.norm(delta-a*np.minimum(move,along)[:,None],axis=1)
    return float(np.max(move*along/dist)),float(error.min())


def evaluate(weights,state,goal,layout,mu,mass,remaining):
    """Back up one physical reach envelope through the remaining action budget."""
    dist = float(np.linalg.norm(goal-state[0,:2]))
    if remaining==1:
        return 0.,dist
    limit,residual = capacity(weights,state,goal,layout,mu,mass)
    # The third push leaves two successors. Discount repeated travel since it
    # would require an equally good contact after the first of them.
    residual = max(0.,residual-.65*limit*(remaining-2))
    return limit,residual


def margins(geometry,starts):
    tiles,normals,half = geometry
    delta = starts[:,None,None,:]-tiles[None]
    return (abs(np.einsum('rbta,bja->rbtj',delta,normals))-half[None,:,None,:]).max(-1).min((1,2))
