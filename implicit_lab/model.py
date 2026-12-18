"""Recursive forecasts with world-local 60/120 Hz scheduling."""
from pathlib import Path
import numpy as np
import torch

from spatial_lab.model import load
from recursive_lab.model import inputs, network, poses
from recursive_lab.engine import Engine as Explicit, mv, transform
from .engine import Engine


V23 = Path(__file__).resolve().parents[1]/'reference/recursive/model/weights.npz'
MODES = ('explicit','fixed','unscaled','tight','adaptive','fine','analytic')


def refine(state,shape,forces):
    """Bound translation plus rotational sweep using only the current state and actions."""
    p,R,v,L = state
    _,_,mass,_,_,inv = shape
    w = mv(transform(R,inv),L)
    speed = v.norm(dim=-1)+.055*w.norm(dim=-1)
    drive = forces.norm(dim=-1).amax(1)/(60*mass[...,0])
    # One world refines as a unit, keeping bodies synchronized.
    return (speed+drive).amax(-1)>.62


def diagnostics(info):
    start,r = info['initial'],info['residual']
    return torch.stack((start,r,(r>.01*start.clamp_min(1.e-6)).to(r.dtype),
                        info['pair_points'],info['multi_pairs']),-1)


@torch.no_grad()
def rollout(s,f,layout,w,z,mode='adaptive',stride=12,stats=False,device='cpu'):
    if (mode not in MODES or stride<2 or stride%2 or f.shape[1]%stride or
            f.shape!=(len(s),f.shape[1],len(layout),3) or not f.shape[1]):
        raise ValueError('Invalid mode, command tensor or output sampling period')
    torch.set_num_threads(1)
    state,shape = inputs(s,layout,z)
    state = tuple(x.to(device) for x in state)
    shape = tuple(x.to(device) for x in shape)
    net = None if mode=='analytic' else network(load(V23) if mode=='explicit' else w).to(device)
    sim = (Explicit if mode=='explicit' else Engine)(len(layout),device,torch.float64)
    batch = len(s)
    force = torch.tensor(f,dtype=torch.float64,device=device).reshape(batch,-1,2,len(layout),3)
    def advance(st,pair):
        mean = pair.mean(1)
        if mode=='explicit':
            return sim.step(st,mean,shape,net),None
        adaptive = mode in ('adaptive','analytic','fine')
        if adaptive:
            choose = (refine(st,shape,pair) if mode!='fine' else
                      torch.ones(batch,dtype=torch.bool,device=device))
            dt = (2.-choose.to(mean.dtype))[:,None,None]/120.
            u = torch.where(choose[:,None,None],pair[:,0],mean)
        else:
            choose = torch.zeros(batch,dtype=torch.bool,device=device)
            dt,u = 1/60,mean
        result = sim.step(st,u,shape,net,dt=dt,mode=mode,diagnostics=stats)
        if stats:
            result,d = result
            a = diagnostics(d)
        if adaptive:
            # Dense GPU batches mask the unused second step. The recorded
            # count describes accepted physical substeps, not kernel launches.
            extra = sim.step(result,pair[:,1],shape,net,dt=1/120,mode=mode,diagnostics=stats)
            if stats:
                extra,d = extra
                a = a+diagnostics(d)*choose[:,None]
            result = tuple(torch.where(choose.reshape(batch,*([1]*(x.ndim-1))),y,x)
                           for x,y in zip(result,extra))
        report = torch.cat((choose[:,None],a),-1) if stats else None
        return result,report

    use_graph = device=='cuda'
    if use_graph:
        buf = tuple(t.clone() for t in state)
        action = force[:,0].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                advance(buf,action)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out,details = advance(buf,action)
    positions,rotations = [],[]
    totals = torch.zeros(6,device=device,dtype=torch.float64)
    for k,pair in enumerate(force.unbind(1)):
        if use_graph:
            for x,y in zip(buf,state):
                x.copy_(y)
            action.copy_(pair)
            graph.replay()
            state = out
        else:
            state,details = advance(state,pair)
        if stats and details is not None:
            totals += details.sum(0)
        if (k+1)%(stride//2)==0:
            positions.append(state[0].clone())
            rotations.append(state[1].clone())
    pred = poses(torch.stack(positions,1).cpu().numpy(),torch.stack(rotations,1).cpu().numpy())
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite forecast')
    if not stats:
        return pred
    if mode=='explicit':
        return pred,{}
    refined,start,err,not_ok,points,multiple = totals.tolist()
    steps = batch*force.shape[1]
    solves = steps+int(refined)
    return pred,dict(steps=steps,refined=int(refined),solves=solves,unconverged=int(not_ok),
                     pair_points=int(points),multi_pairs=int(multiple),
                     residual_mean=err/solves,initial_mean=start/solves)


def forecast(s,f,layout,w,z,mode='adaptive'):
    return rollout(s,f,layout,w,z,mode)
