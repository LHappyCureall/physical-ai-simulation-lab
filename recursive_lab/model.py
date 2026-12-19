"""Portable CPU rollouts at 60 Hz. Store and report poses at 10 Hz."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .engine import Engine, Residual, material, transform, mv


class SpinResidual(torch.nn.Module):
    """Optional V31 angular correction, initially identical to the base law."""
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.contact = Residual()
        self.spin = nn.Sequential(nn.Linear(22, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(),
                                  nn.Linear(16, 3), nn.Tanh())
        nn.init.zeros_(self.spin[4].weight)
        nn.init.zeros_(self.spin[4].bias)

    def forward(self, features):
        return self.contact(features)


def without_spin(weights):
    """Keep the fine-tuned contact network while disabling angular corrections."""
    if not any(k.startswith('spin.') for k in weights):
        raise ValueError('Expected a checkpoint with a spin branch')
    return {k.removeprefix('contact.'): v for k, v in weights.items() if k.startswith('contact.')}


def network(weights):
    cls = SpinResidual if any(k.startswith('spin.') for k in weights) else Residual
    net = cls().double()
    net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()})
    return net.eval()


def inputs(s,layout,z):
    n = len(layout)
    if s.ndim!=3 or s.shape[1]!=n or s.shape[-1] not in (7,13):
        raise ValueError('Expected one pose or pose and twist per body')
    size = max(map(len,layout))
    coords = np.stack([np.pad(x,((0,size-len(x)),(0,0))) for x in layout])
    cells = torch.tensor(coords,dtype=torch.float64)[None].expand(len(s),-1,-1,-1)
    valid = torch.tensor(np.arange(size)<np.array(list(map(len,layout)))[:,None])[None].expand(len(s),-1,-1)
    props = torch.tensor(np.broadcast_to(z,(len(s),n,8)).copy(),dtype=torch.float64)
    shape = (cells,valid,*material(cells,valid,props))
    x = torch.tensor(s,dtype=torch.float64)
    p = x[...,:3]
    R = torch.from_numpy(Rotation.from_quat(s[...,3:7].reshape(-1,4)).as_matrix().reshape(*p.shape,3))
    v,omega = x[...,7:10],x[...,10:13]
    if s.shape[-1]==7:
        v = omega = torch.zeros_like(p)
    return (p,R,v,mv(transform(R,shape[-2]),omega)),shape


def poses(positions,rotations):
    q = Rotation.from_matrix(rotations.reshape(-1,3,3)).as_quat()
    return np.concatenate((positions,q.reshape(*positions.shape[:-1],4)),axis=-1)


@torch.no_grad()
def forecast(s,f,layout,w,z,mode='residual',*,stats=False):
    if mode not in ('residual','single','multi','no_spin','settle'):
        raise ValueError(mode)
    if f.shape[1]%12 or f.shape[0]!=len(s) or f.shape[2:]!=(len(layout),3):
        raise ValueError('Expected complete 100 ms force bins at 120 Hz')
    state,shape = inputs(s,layout,z)
    engine = Engine(len(layout),'cpu',torch.float64)
    net = network(w) if mode in ('residual','no_spin','settle') else None
    averaged = .5*(f[:,::2]+f[:,1::2])
    force = torch.tensor(averaged,dtype=torch.float64).transpose(0,1)
    positions,rotations,twists = [],[],[]
    counts = torch.zeros(4,dtype=torch.long)
    for tick,u in enumerate(force):
        step = engine.step(state,u,shape,net,single=mode=='single',diagnostics=stats,settle=mode=='settle')
        if stats:
            state,d = step
            loaded = (d['load'].reshape(len(s),-1,4)>1.e-7).sum(-1)
            pair = loaded[:,len(layout):]
            counts += torch.stack(((pair>0).sum(),(pair>1).sum(),(loaded[:,:len(layout)]>1).sum(),
                                   d['quiet'].sum()))
        else:
            state = step
        if mode=='no_spin':
            state = (*state[:3],state[-1]*0.)
        if (tick+1)%6==0:
            p,R,v,L = state
            positions.append(p)
            rotations.append(R)
            if stats:
                twists.append(torch.cat((v,mv(transform(R,shape[-1]),L)),-1))
    pred = poses(torch.stack(positions,1).numpy(),torch.stack(rotations,1).numpy())
    if not stats:
        return pred
    fields = ['pair_steps','multipoint_pair_steps','multipoint_floor_steps','rest_body_steps']
    return pred,torch.stack(twists,1).numpy(),dict(zip(fields,counts.tolist()))
