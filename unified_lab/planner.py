"""Model-predictive pushing with a robust option to keep the previous plan."""
import numpy as np
from scipy.spatial.transform import Rotation

from pose_lab.planner import OPTIONS, BEAM
from pose_lab.protocol import commands_for
from .model import push, load as load_models


def robust_score(measured, goal, queues, models, layout):
    """Evaluate identical open sequences under small pose perturbations."""
    scenarios = np.array([[0,0,0],[.003,0,0],[-.003,0,0],[0,.003,0],
                          [0,-.003,0],[0,0,.09],[0,0,-.09]])
    k = len(scenarios)
    s = np.broadcast_to(measured,(k,)+measured.shape).copy()
    s[:,0,:2] += scenarios[:,:2]
    s[:,0,3:] = (Rotation.from_rotvec(scenarios*[0,0,1])*
                  Rotation.from_quat(s[:,0,3:])).as_quat()
    s = np.tile(s,(len(queues),1,1))
    predicted = []
    for command in queues.swapaxes(0,1):
        s = push(s,np.repeat(command,k,axis=0),layout,models)
        predicted.append(s[::k])
    miss = np.linalg.norm(s[:,0,:2]-goal,axis=1).reshape(-1,k)
    disturbance = np.linalg.norm(s[:,1:,:2]-measured[1:,:2],axis=2).sum(1).reshape(-1,k)
    # Preserve a working queue on small or perturbation-sensitive improvements.
    cost = .4*miss[:,0]+.4*miss.mean(1)+.2*miss.max(1)+.18*disturbance.mean(1)
    return cost, np.stack(predicted,1)


def plan(measured, goal, remaining, models, inferred, guarded=False, incumbent=None):
    if models is None or not np.isfinite(measured).all() or remaining not in (1,2,3):
        raise ValueError('Need model, visible objects and a positive stroke budget')
    start = measured[0,:2]
    if np.linalg.norm(start-goal) <= .006 or goal[0] < start[0]-.003:
        return dict(commands=[],reason='within tolerance or passed reachable target')
    states = measured[None]
    history = np.empty((1,0,5))
    costs = np.zeros(1)
    explored = 0
    forecasts = np.empty((1,0,3,7))
    for level in range(remaining):
        parent = np.repeat(np.arange(len(states)),len(OPTIONS))
        opt = np.tile(OPTIONS,(len(states),1))
        cmd = commands_for(states[parent,0],*opt.T)
        allowed = (cmd[:,0]>=.30) & (cmd[:,2]<=.643) & (abs(cmd[:,[1,3]])<=.115).all(1)
        parent,cmd = parent[allowed],cmd[allowed]
        if not len(cmd):
            break
        nxt = push(states[parent],cmd,inferred,models)
        explored += len(cmd)
        aim = start+(goal-start)*(level+1)/remaining
        miss = np.linalg.norm(nxt[:,0,:2]-aim,axis=-1)
        disturbance = np.linalg.norm(nxt[:,1:,:2]-states[parent,1:,:2],axis=-1).sum(-1)
        c = costs[parent]+miss*(4 if level==remaining-1 else 1)+.25*disturbance
        c += .06*abs(cmd[:,1]-states[parent,0,1])+.02*abs(cmd[:,3]-cmd[:,1])
        ids = np.argsort(c,kind='stable')[:BEAM]
        history = np.concatenate((history[parent[ids]],cmd[ids,None]),axis=1)
        forecasts = np.concatenate((forecasts[parent[ids]],nxt[ids,None]),axis=1)
        costs,states = c[ids],nxt[ids]
    if not history.shape[1]:
        return dict(commands=[],reason='outside workspace')
    chosen = 0
    info = {}
    if guarded and incumbent is not None and len(incumbent)==history.shape[1]:
        history = np.concatenate((history,np.asarray(incumbent)[None]))
        costs, forecasts = robust_score(measured,goal,history,models,inferred)
        explored += 7*len(history)*history.shape[1]
        proposal = int(np.argmin(costs[:-1]))
        gain = costs[-1]-costs[proposal]
        # One validation endpoint error for two remaining strokes, half for the last.
        margin = .003175*remaining
        chosen = proposal if gain>margin else len(costs)-1
        info = dict(robust_gain_mm=float(1000*gain),margin_mm=margin*1000,
                    retained=bool(chosen==len(costs)-1))
    return dict(commands=history[chosen].tolist(),predicted=forecasts[chosen].tolist(),
                cost_m=float(costs[chosen]),evaluated=explored,**info)
