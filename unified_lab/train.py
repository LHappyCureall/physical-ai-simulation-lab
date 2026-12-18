"""Jointly train one recurrent dynamics model on full-length impacts and tool strokes."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pose_lab.fit import init, optimize
from .model import FREE, TOOL


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(108,128),nn.SiLU(),nn.Linear(128,96),nn.Tanh())
        self.rnn = nn.GRU(117,96,batch_first=True)
        self.head = nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,18))

    def forward(self, x, u):
        start = self.start(x)[None]
        controls = torch.cat((x[:,None].expand(-1,u.shape[1],-1),u),-1)
        h = self.rnn(controls,start)[0]
        return self.head(h).reshape(len(x),u.shape[1],3,6)


def trace_loss(vector, target):
    """3 - tr(Exp(vector)^T target), invariant to quaternion sign and 2pi turns."""
    theta = (vector.square().sum(-1)+1.e-7).sqrt()
    a = torch.sin(theta)/theta
    b = .5*torch.sinc(theta/(2*np.pi)).square()
    cross = torch.stack((target[...,2,1]-target[...,1,2], target[...,0,2]-target[...,2,0],
                         target[...,1,0]-target[...,0,1]), -1)
    trace = (torch.cos(theta)*target.diagonal(dim1=-2,dim2=-1).sum(-1) + a*(vector*cross).sum(-1)
             + b*((target@vector[...,None]).squeeze(-1)*vector).sum(-1))
    return (3.-trace).clamp(min=0.)


def train(src, out, device='cuda', steps=60000):
    init(device, 16017)
    def get(key):
        with np.load(src/f'{key}.npz') as z:
            return {k:torch.as_tensor(a,device=device) for k,a in z.items()}
    def unpack(key):
        d = get(key)
        x = d['x']
        r = x[...,3:9].reshape(*x.shape[:-1],2,3)
        r = torch.cat((r,torch.linalg.cross(r[...,0,:],r[...,1,:])[...,None,:]),-2)
        x = torch.cat((x.flatten(-2),d['g'][:,None].expand(-1,x.shape[1],-1),
                       x.new_zeros((len(x),x.shape[1],27))),-1)
        return x, r, d['u'].flatten(-2)
    x,r,u = unpack('train')
    vx,vr,vu = unpack('val')
    p,vp = get('armtrain'), get('armval')
    model = World().to(device)
    frames = u.shape[1]
    batch, pushes = 48, 128
    clock = torch.arange(frames,device=device)[None]
    weight = 1.+6.*torch.exp(-clock/7.)
    scale = torch.as_tensor(FREE[:3],device=device)
    paddle = torch.as_tensor(TOOL[:3],device=device)
    none = u.new_zeros((pushes,10,9))
    def loss():
        idx = torch.randint(len(x),(batch,1),device=device)
        start = torch.randint(frames-6,(batch,1),device=device)
        start[:batch//2] = 0
        ts = start+clock
        mask = (ts<frames)*weight
        ts = ts.clamp(max=frames-1)
        anchor = x[idx[:,0],start[:,0]]
        delta = model(anchor,u[idx,ts])
        d = (x[idx,ts+1,:45]-anchor[:,None,:45]).reshape(batch,frames,3,15)
        linear = ((delta[...,:3]-d[...,:3]).square()+1.e-4).sqrt().mean((-1,-2))
        relative = r[idx,ts+1]@r[idx,start].transpose(-1,-2)
        rot = trace_loss(delta[...,3:],relative)
        angular = ((rot+.0025).sqrt()+.01*delta[...,3:].square().sum(-1)).mean(-1)
        free = ((linear+.16*angular)*mask).sum()/mask.sum()
        ids = torch.randint(len(p['x']),(pushes,),device=device)
        diff = model(p['x'][ids],none)-p['y'][ids]
        penalty = (diff.square()+1.e-4).sqrt()
        push = penalty.mean()+penalty[:,-1,0].mean()+penalty[:,-1,0,:2].mean()
        return free + .60*push

    def validate():
        delta = model(vx[:,0],vu)
        d = (vx[:,1:,:45]-vx[:,:1,:45]).reshape(len(vx),frames,3,15)
        pos = torch.linalg.vector_norm((delta[...,:3]-d[...,:3])*scale,dim=-1)*1000
        rot = trace_loss(delta[...,3:],vr[:,1:]@vr[:,:1].transpose(-1,-2))
        angle = torch.rad2deg(torch.acos((1.-.5*rot).clamp(-1.,1.)))
        e = model(vp['x'],u.new_zeros((len(vp['x']),10,9)))-vp['y']
        tip = torch.linalg.vector_norm(e[:,-1,0,:3]*paddle,dim=-1).mean()*1000
        score = pos.mean()+.6*angle.mean()+4.*tip
        return dict(xyz_mm=pos.mean().item(),angle_deg=angle.mean().item(),
                    target_mm=tip.item(),score=score.item())
    optimize(out, model, loss, validate, dict(seed=16017,free_batch=batch,push_batch=pushes,
             free_worlds=len(x),stroke_worlds=len(p['x']),frames=frames,
             selection='Free XYZ mm + 0.6 angle deg + 4 target endpoint mm'),device,steps,.0014)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=60000)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    if args.steps < 100:
        p.error('Use at least 100 updates')
    train(args.src,args.out,args.device,args.steps)
