"""Translate the kinematic pushing path into external contact patches."""
import numpy as np
import torch
from pose_lab.geometry import CELL, HEIGHT, PADDLE
from pose_lab.protocol import path
from .engine import DT, Engine
from .model import inputs, network, poses


def tool_patch(p,R,cells,valid,tool,single,size=None):
    # Axis-aligned moving paddle vs oriented body tiles. Use the six face
    # axes here, reserving all fifteen axes for body-body interactions.
    center = p.unsqueeze(-2)+cells[...,0:1]*R[...,None,:,0]+cells[...,1:2]*R[...,None,:,1]
    delta = center-tool[:,None,None,:]
    basis = R.transpose(-1,-2)
    axes = torch.cat((basis,torch.eye(3,dtype=p.dtype,device=p.device).expand_as(R)),-2)
    projections = (axes@basis.transpose(-1,-2)).abs()
    tile = .5*(CELL*projections.sum(-1)+(HEIGHT-CELL)*projections[...,2])
    if size is None:
        size = p.new_tensor(PADDLE)*.5
    reach = tile+(axes.abs()*size).sum(-1)
    signed = delta@axes.transpose(-1,-2)
    gaps,direction = (signed.abs()-reach.unsqueeze(-2)).max(-1)
    candidates = gaps.masked_fill(~valid,1.)
    if candidates.shape[-1]<4:
        candidates = torch.nn.functional.pad(candidates,(0,4-candidates.shape[-1]),value=1.)
    g,idx = candidates.topk(4,dim=-1,largest=False)
    idx = idx.clamp_max(cells.shape[-2]-1)
    k = direction.gather(-1,idx)
    n = axes.gather(-2,k.unsqueeze(-1).expand(-1,-1,-1,3))
    side = signed.gather(-1,direction.unsqueeze(-1)).squeeze(-1).gather(-1,idx)
    n = torch.where((side<0).unsqueeze(-1),-n,n)
    # Closest paddle point to each tile center. The point is shared by
    # the driven surface and the body for the angular impulse calculation.
    d = delta.gather(-2,idx.unsqueeze(-1).expand(-1,-1,-1,3))
    point = tool[:,None,None,:]+torch.maximum(-size,torch.minimum(size,d))
    if single:
        g = torch.cat((g[...,:1],torch.ones_like(g[...,1:])),dim=-1)
    return point,n,g


@torch.no_grad()
def predict(s,cmd,layout,z,w,mode):
    if mode not in ('single','multi','residual'):
        raise ValueError(mode)
    state,shape = inputs(s,layout,z)
    curve = torch.tensor(path(cmd[:,None],np.arange(61)[None]*DT),dtype=torch.float64)
    engine = Engine(len(layout),'cpu',torch.float64,hand=True)
    net = network(w) if mode=='residual' else None
    zero = torch.zeros_like(state[0])
    for t in range(60):
        surface = curve[:,t],(curve[:,t+1]-curve[:,t])/DT
        state = engine.step(state,zero,shape,net,single=mode=='single',tool=surface)
    return poses(state[0].numpy(),state[1].numpy())
