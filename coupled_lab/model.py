"""V27 open-loop integration at 60 Hz. The nonlinear budget varies by world."""
from pathlib import Path

import numpy as np
import torch
from recursive_lab.model import inputs,network,poses
from spatial_lab.model import load
from .engine import Engine
from .solver import BUDGET

V25 = Path(__file__).resolve().parents[1]/'reference/implicit/model/weights.npz'
MODES = (*BUDGET,'analytic','v25')


def diagnostics(info):
    start,r = info['initial'],info['residual']
    rho = r/start.clamp_min(1.e-6)
    return torch.stack((start,r,rho>.01,info['pair_points'],info['multi_pairs'],
                        info['outer'],info['inner'],rho>.001),-1)


@torch.no_grad()
def rollout(s,f,layout,w,z,mode='adaptive',stride=12,stats=False,device='cpu'):
    if (mode not in MODES or stride<2 or stride%2 or f.shape[1]%stride or
            f.shape!=(len(s),f.shape[1],len(layout),3) or not f.shape[1]):
        raise ValueError('Invalid integration mode, force tensor or output sampling period')
    torch.set_num_threads(1)
    state,shape = inputs(s,layout,z)
    state = tuple(x.to(device) for x in state)
    shape = tuple(x.to(device) for x in shape)
    net = None if mode=='analytic' else network(load(V25) if mode=='v25' else w).to(device)
    solver = {'analytic':'adaptive','v25':'scalar'}.get(mode,mode)
    sim = Engine(len(layout),device,torch.float64)
    force = torch.tensor(f,dtype=torch.float64,device=device)
    forces = .5*(force[:,::2]+force[:,1::2])
    def advance(st,u):
        out = sim.step(st,u,shape,net,mode=solver,diagnostics=stats)
        return (out[0],diagnostics(out[1])) if stats else (out,None)

    use_graph = device=='cuda'
    if use_graph:
        buf = tuple(t.clone() for t in state)
        action = forces[:,0].clone()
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
    totals = torch.zeros(8,device=device,dtype=torch.float64)
    for k,u in enumerate(forces.unbind(1)):
        if use_graph:
            for x,y in zip(buf,state):
                x.copy_(y)
            action.copy_(u)
            graph.replay()
            state = out
        else:
            state,details = advance(state,u)
        if stats:
            totals += details.sum(0)
        if (k+1)%(stride//2)==0:
            positions.append(state[0].clone())
            rotations.append(state[1].clone())
    pred = poses(torch.stack(positions,1).cpu().numpy(),torch.stack(rotations,1).cpu().numpy())
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite trajectory')
    if not stats:
        return pred
    start,err,bad,points,multiple,outer,inner,loose = totals.tolist()
    steps = len(s)*forces.shape[1]
    return pred,dict(steps=steps,refined=0,solves=steps,unconverged=int(bad),
                     pair_points=int(points),multi_pairs=int(multiple),
                     residual_mean=err/steps,initial_mean=start/steps,
                     outer=int(outer),inner=int(inner),loose=int(loose))


def forecast(s,f,layout,w,z,mode='adaptive'):
    return rollout(s,f,layout,w,z,mode)
