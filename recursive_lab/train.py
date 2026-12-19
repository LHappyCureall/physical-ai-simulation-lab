"""Train through short differentiable segments of uninterrupted 48 s rollouts."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from pose_lab.fit import init, optimize
from unified_lab.shapes import catalog, offsets
from .engine import Engine, Residual, material, transform, mv
from .pack import load


def bank(device):
    layouts = [offsets(x) for x in catalog()]
    count = np.asarray([len(x) for x in layouts])
    coords = np.stack([np.pad(x,((0,count.max()-len(x)),(0,0))) for x in layouts])
    return (torch.as_tensor(coords,device=device,dtype=torch.float32),
            torch.as_tensor(count[:,None]>np.arange(count.max()),device=device))


def dataset(src,key,device):
    d = load(src,key)
    s = d['state']
    r = Rotation.from_quat(s[...,3:7].reshape(-1,4)).as_matrix().reshape(*s.shape[:3],3,3)
    c,ok = bank(device)
    ids = torch.as_tensor(d['ids'],device=device,dtype=torch.long)
    z = torch.as_tensor(d['z'],device=device)
    shape = (c[ids],ok[ids])
    prop = material(*shape,z)
    pairs = torch.as_tensor(np.argwhere(d['pair']),device=device,dtype=torch.long)
    return (tuple(torch.as_tensor(x,device=device,dtype=torch.float32)
                  for x in (s[...,:3],r,s[...,7:10],s[...,10:],d['force'])),
            (*shape,*prop),pairs)


def train(src,out,device,steps,horizon=6,reset=False,*,engine_type=Engine,
          prefix='r23',seed=23024,long_n=40,rand_n=96,rotation_weight=1.,spin_weight=.004):
    init(device,seed)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.34)
    net = Residual().to(device)
    engine = engine_type(4,device)
    data,body,events = dataset(src,prefix+'train',device)
    val,dev,contacts = dataset(src,prefix+'val',device)
    worlds,ticks = data[4].shape[:2]
    if ticks%horizon or val[4].shape[1]!=ticks or len(val[0])!=24:
        raise ValueError('Invalid training duration or validation split')
    clock = torch.zeros((),device=device,dtype=torch.long)
    streams = torch.arange(long_n,device=device)
    carry = tuple(torch.zeros_like(t[:long_n,0]) for t in data[:4])
    scale = (1.,rotation_weight,.10,spin_weight)
    def begin(values,shapes,rows,t):
        p,r,v,omega = (x[rows,t] for x in values[:4])
        return p,r,v,mv(transform(r,shapes[-2]),omega)

    def loss():
        w = (clock//(ticks//horizon)*long_n+streams)%worlds
        t = (clock*horizon)%ticks
        draw = lambda n,k:torch.randint(n,(k,),device=device)
        hot = events[draw(len(events),rand_n//2)]
        rows = torch.cat((w,hot[:,0],draw(worlds,rand_n//2)))
        start = torch.cat((t.expand(long_n),(hot[:,1]-draw(horizon,len(hot))).clamp(0,ticks-horizon),
                           draw(ticks+1-horizon,rand_n//2)))
        shape = tuple(x[rows] for x in body)
        initial = begin(data,shape,rows,start)
        state = initial if reset else tuple(
            torch.cat((torch.where(t==0,x[:long_n],last),x[long_n:]),0)
            for x,last in zip(initial,carry))
        objective = 0.
        for tick in range(horizon):
            tt = start+tick
            state = engine.step(state,data[4][rows,tt],shape,net)
            p,r,v,L = state
            omega = mv(transform(r,shape[-1]),L)
            target = tuple(x[rows,tt+1] for x in data[:4])
            # Smooth norm on position, rotation matrix, velocity and spin.
            def err(d):
                return (d.flatten(1).square()+1.e-6).sqrt().mean(1)
            cost = sum(a*err(b-c) for a,b,c in zip(scale,(p,r,v,omega),target))
            objective = objective+cost[long_n:].mean()+.06*cost[:long_n].mean()
        # Truncated BPTT. Only the derivative is cut at this boundary.
        with torch.no_grad():
            for x,last in zip(state,carry):
                last.copy_(x[:long_n])
            clock.add_(1)
        return objective/horizon

    rows = torch.cat((torch.arange(24,device=device),contacts[:240,0]))
    start = torch.cat((torch.zeros(24,dtype=torch.long,device=device),
                       (contacts[:240,1]-2).clamp(0,ticks-12)))
    # Spread validation contacts evenly across the scene list.
    idx = torch.linspace(0,len(contacts)-1,240,device=device).long()
    rows[24:] = contacts[idx,0]
    start[24:] = (contacts[idx,1]-2).clamp(0,ticks-12)
    geom = tuple(x[rows] for x in dev)
    @torch.no_grad()
    def validate():
        state = begin(val,geom,rows,start)
        for k in range(12):
            state = engine.step(state,val[4][rows,start+k],geom,net)
        p,r,v,L = state
        mm = 1000*(p-val[0][rows,start+12]).norm(dim=-1).mean()
        tr = (r*val[1][rows,start+12]).sum((-1,-2))
        deg = torch.rad2deg(torch.acos(((tr-1)*.5).clamp(-1.,1.))).mean()
        spin = (mv(transform(r,geom[-1]),L)-val[3][rows,start+12]).norm(dim=-1).mean()
        return dict(score=(mm+deg+spin).item(),mm=mm.item(),deg=deg.item(),spin=spin.item())
    meta = dict(seed=seed,dt=1/60,horizon=horizon,streams=long_n,crops=rand_n,reset=reset,
                train_worlds=worlds,seconds=ticks//60,selection='200 ms validation mm + degrees + rad/s')
    if prefix=='i27':
        meta.update(rotation_weight=rotation_weight,spin_weight=spin_weight)
    print('Before',validate(),flush=True)
    optimize(out,net,loss,validate,meta,device,steps,.0015)
    print('Stream steps',int(clock.item()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',default='cuda',choices=('cpu','cuda'))
    p.add_argument('--steps',default=5760,type=int)
    p.add_argument('--reset',action='store_true',help='Teacher reset every truncated segment')
    a = p.parse_args()
    train(a.src,a.out,a.device,a.steps,reset=a.reset)
