"""Online material beliefs, information-seeking probes and guarded replanning."""
from pathlib import Path
from itertools import product
import numpy as np

from pose_lab.protocol import commands_for
from object_lab import planner as old
from object_lab.model import CENTER, WIDTH, identify, mlp, response
from .model import load, push

GRID = np.array(list(product(np.linspace(-.95,.95,7),repeat=2)),dtype='f')
NOISE = np.array([.11,.36,.35,.16])
MIX = np.array([.70,.15,.15])
PROBES = np.array(list(product([-.023,-.014,-.005,.004],[-.010,0.,.010],[-.009,0.,.009],[.34,.40,.46])))


def load_models(path):
    prior = Path(__file__).resolve().parents[1]/'reference/objects/model/weights.npz'
    return load(path),load(prior)


def expected(obs,w):
    inputs = np.column_stack((np.repeat(obs,len(GRID),axis=0),np.tile(GRID,(len(obs),1))))
    return mlp(inputs,w,'sense').reshape(len(obs),len(GRID),4)


def update(history,layout,w):
    """Sequential approximate Bayes on a grid. The code tail retains measured responses."""
    ll = np.zeros(len(GRID))
    latent = np.zeros((1,len(layout),8),'f')
    total = 0.
    for s,c,end,j in history:
        x = old.context(s[None],c[None],layout)
        y = response(s[None],end[None],np.asarray([j]))
        code = identify(np.column_stack((x,y)),w,len(layout))
        # The forward probe predictor was trained on small centered strokes.
        # Downweight longer or sideways actions and tiny contact signals.
        side = abs(c[3]-c[1])
        support = 1/(1+max(c[2]-s[0,0]-.021,0.)/.015+max(side-.014,0.)/.01)
        weight = support*np.clip(j/.05,0,1)
        error = (expected(x,w)[0]-y)/NOISE
        error[:,2] = np.angle(np.exp(1j*error[:,2]*NOISE[2]))/NOISE[2]
        resid = (GRID-code[0,0,:2].clip(-1,1)) / [.36,.50]
        # Heavy tails limit how much one collision with a bystander changes the belief.
        ll -= weight*(1.6*np.log1p((error**2).sum(1)/4.)+.45*(resid**2).sum(1))
        latent += code*weight
        total += weight
    post = np.exp(ll-ll.max())
    post /= post.sum()
    if total>0:
        latent /= total
        latent[0,0,:2] = post@GRID
    return latent,post


def information(obs,post,w):
    pred = expected(obs,w)/NOISE
    deviation = pred-(post[None,:,None]*pred).sum(1,keepdims=True)
    cov = (deviation*post[None,:,None]).transpose(0,2,1)@deviation
    return .5*np.linalg.slogdet(np.eye(4)+cov)[1]


def actions(observed,goal,remaining,w,layout,z,post,mode,probing,incumbent=None,
            *,predictor=None,branch_cost=None,rerank=None):
    start = observed[0,:2]
    if np.linalg.norm(start-goal)<.007 or goal[0]<start[0]+.008:
        return dict(commands=[],reason='within tolerance or below minimum forward stroke')
    states = observed[None]
    options = (PROBES if mode!='fixed' else np.array([[-.014,0.,0.,.40]])) if probing else old.ACTIONS
    cost = np.zeros(1)
    queue = np.empty((1,0,5))
    poses = np.empty((1,0,len(layout),7))
    sigmas = np.empty((1,0))
    explored = 0
    info = {}
    for step in range(1 if probing else remaining):
        parent = np.repeat(np.arange(len(states)),len(options))
        cmd = commands_for(states[parent,0],*np.tile(options,(len(states),1)).T)
        reuse = incumbent is not None and remaining==1 and old.allowed(incumbent[None])[0]
        if reuse:
            parent = np.r_[parent,0]
            cmd = np.vstack((cmd,incumbent))
        legal = old.allowed(cmd)
        cmd,parent = cmd[legal],parent[legal]
        if not len(cmd):
            break
        now = states[parent]
        pred,extras = (push if predictor is None else predictor)(now,cmd,layout,w,z)
        nxt = pred[:,-1]
        rms = extras['rms'][:,-1,0]
        branches = extras['hypotheses'][:,-1]
        explored += len(cmd)
        aim = start+(goal-start)*(step+1)/remaining
        miss = np.linalg.norm(branches[:,:,0,:2]-aim,axis=-1)
        moved = np.linalg.norm(branches[:,:,1:,:2]-now[:,None,1:,:2],axis=-1).sum(-1)
        c = cost[parent]+.32*(moved@MIX)+.09*abs(cmd[:,1]-now[:,0,1])+.05*abs(cmd[:,3]-cmd[:,1])
        if probing:
            gain = information(old.context(now,cmd,layout),post,w)
            c += miss@MIX-.012*gain+.18*rms
        else:
            c += (4 if step==remaining-1 else 1)*(miss@MIX)
            if branch_cost is not None:
                c += (4 if step==remaining-1 else 1)*(branch_cost(now,branches)@MIX)
        chosen = np.argsort(c,kind='stable')[:4]
        if probing:
            info['probe_gain'] = float(gain[chosen[0]])
        if reuse:
            # Retain the measured incumbent only if it is also plausible across the branches.
            best = chosen[0]
            regret = miss[-1]-miss[best]
            margin = .30*min(rms[best],rms[-1])
            retain = (c[-1]-c[best]<=4*margin and regret.max()<=.006 and
                      np.linalg.norm(now[-1,0,:2]-cmd[-1,:2]-[.086,0.])<.024)
            info['retained'] = bool(retain)
            if retain:
                chosen = np.array([len(c)-1])
        if rerank is not None and not probing and step == remaining-1:
            # Let later experiments rescore complete candidate queues with a second
            # model. The original V20/V22 search and guard are unchanged by default.
            chosen, c, detail = rerank(chosen, c, parent, queue, poses, cmd, nxt, rms, info)
            info.update(detail)
        q = parent[chosen]
        queue = np.concatenate((queue[q],cmd[chosen,None]),1)
        poses = np.concatenate((poses[q],nxt[chosen,None]),1)
        sigmas = np.concatenate((sigmas[q],rms[chosen,None]),1)
        states,cost = nxt[chosen],c[chosen]
    if not queue.shape[1]:
        return dict(commands=[],reason='outside workspace')
    return dict(commands=queue[0].tolist(),predicted=poses[0].tolist(),cost_m=float(cost[0]),
                evaluated=explored,sigma_mm=float(sigmas[0,0]*1000),**info)


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode=='legacy':
        return old.plan(observed,goal,remaining,models[1],inferred,'risk',history)
    if (mode not in ('fixed','active','guard') or not np.isfinite(observed).all()
            or remaining not in (1,2,3) or len(history)!=3-remaining):
        raise ValueError('Expected visible objects and a consistent stroke budget')
    w = models[0]
    z,post = update(history,inferred,w)
    incumbent = None
    if mode=='guard' and len(history)==2:
        # Rebuild the previously queued third stroke using information available then.
        prev = plan(history[-1][0],goal,2,models,inferred,'active',history[:-1])
        if len(prev['commands'])==2:
            incumbent = np.array(prev['commands'][1])
    result = actions(observed,goal,remaining,w,inferred,z,post,mode,not history,incumbent)
    mass,friction = CENTER+z[0,0,:2]*WIDTH
    result.update(estimated_mass=float(mass),estimated_friction=float(friction),hypotheses=post.tolist())
    return result
