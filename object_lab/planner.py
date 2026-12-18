"""Finite-budget information gathering followed by posterior receding-horizon control."""
from itertools import product
import numpy as np
from pose_lab.protocol import commands_for
from unified_lab.model import geometry
from .model import WIDTH, CENTER, probe_features, response, identify, mlp, push

PROBES = np.array(list(product([-.023,-.014,-.005,.004,.013],[-.012,0.,.012],
                               [-.012,0.,.012],[.34,.46])))
HYPOTHESES = np.array(list(product([-.85,0.,.85],repeat=2)),'f')
ACTIONS = np.array(list(product(np.linspace(-.026,.045,10),[-.015,0.,.015],
                                [-.026,-.013,0.,.013,.026],[.34,.46])))


def load_models(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def context(s,cmd,layout):
    g = np.broadcast_to(geometry(layout).reshape(len(layout),12),(len(s),len(layout),12))
    return probe_features(s,cmd,g,[layout]*len(s))


def posterior(history,layout,w,mode):
    if mode=='blind' or not history:
        return np.zeros((1,len(layout),8),'f')
    old,c,new,j = history[0]
    probe = context(old[None],c[None],layout)
    obs = response(old[None],new[None],np.array([j]))
    return identify(np.column_stack((probe,obs)),w,len(layout))


def information(x,w):
    """Spread of possible predicted measurements under a common 3x3 property prior."""
    b,k = len(x),len(HYPOTHESES)
    trials = np.column_stack((np.repeat(x,k,axis=0),np.tile(HYPOTHESES,(b,1))))
    y = mlp(trials,w,'sense').reshape(b,k,4)
    return np.log1p(y.var(1)/np.square([.11,.36,.35,.12])).sum(-1)


def allowed(c):
    return (c[:,0]>=.30)&(c[:,2]<=.643)&(abs(c[:,[1,3]])<=.115).all(1)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if (mode not in ('blind','fixed','active','risk') or remaining not in (1,2,3)
            or not np.isfinite(observed).all()):
        raise ValueError('Invalid decision')
    w = models
    start = observed[0,:2]
    z = posterior(history,inferred,w,mode)
    m,mu = np.clip(z[0,0,:2],-1,1)*WIDTH+CENTER
    attrs = dict(estimated_mass=float(m),estimated_friction=float(mu))
    if np.linalg.norm(start-goal)<.007 or goal[0]<start[0]+.008:
        return dict(commands=[],reason='within tolerance or below minimum forward stroke',**attrs)
    states = observed[None]
    # All four controllers spend one of the same three strokes on probing.
    probing = not history
    if probing:
        options = PROBES if mode in ('active','risk') else np.array([[-.014,0.,0.,.40]])
    else:
        options = ACTIONS
    queue = np.empty((1,0,5))
    poses = np.empty((1,0,len(inferred),7))
    sigma = np.empty((1,0))
    costs = np.zeros(1)
    total = 0
    for level in range(1 if probing else remaining):
        parents = np.repeat(np.arange(len(states)),len(options))
        c = commands_for(states[parents,0],*np.tile(options,(len(states),1)).T)
        keep = allowed(c)
        c,parents = c[keep],parents[keep]
        if not len(c):
            break
        old = states[parents]
        pred,rms,_ = push(old,c,inferred,w,z)
        nxt = pred[:,-1]
        total += len(c)
        aim = start+(goal-start)*(level+1)/remaining
        miss = np.linalg.norm(nxt[:,0,:2]-aim,axis=-1)
        moved = np.linalg.norm(nxt[:,1:,:2]-old[:,1:,:2],axis=-1).sum(-1)
        cost = costs[parents]+.32*moved+.10*abs(c[:,1]-old[:,0,1])+.045*abs(c[:,3]-c[:,1])
        if probing:
            cost += miss-.016*information(context(old,c,inferred),w)
        else:
            risk = .85*rms[:,-1,0] if mode=='risk' else 0.
            cost += (4 if level==remaining-1 else 1)*(miss+risk)
        ids = np.argsort(cost,kind='stable')[:4]
        q = parents[ids]
        queue = np.concatenate((queue[q],c[ids,None]),axis=1)
        poses = np.concatenate((poses[q],nxt[ids,None]),axis=1)
        sigma = np.concatenate((sigma[q],rms[ids,-1,0,None]),axis=1)
        states,costs = nxt[ids],cost[ids]
    if not queue.shape[1]:
        return dict(commands=[],reason='outside workspace',**attrs)
    return dict(commands=queue[0].tolist(),predicted=poses[0].tolist(),cost_m=float(costs[0]),
                evaluated=total,sigma_mm=float(sigma[0,0]*1000),**attrs)
