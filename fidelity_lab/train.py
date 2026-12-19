"""Fine-tune the V31 model on 24-step shooting segments and matched actions."""
import argparse
from pathlib import Path

import torch

from adjoint_lab.train import (ENERGY, MANIFEST, MOMENTUM, SCALE, excess_energy,
                                expanded, supervision)
from coupled_lab.engine import Engine
from pose_lab.fit import init, optimize
from recursive_lab.engine import transform, mv
from recursive_lab.model import SpinResidual
from recursive_lab.pack import _digest, load_weights
from recursive_lab.train import dataset


BASE = Path(__file__).resolve().parents[1]/'reference/shooting/model/weights.npz'
BASE_SHA = '075c8ef84b4a99ab4aeadada568dabb5e0a1f3cfa1db2c4759270a12676ddf42'
LAGS = (1, 3, 6, 12, 24)
RAMP = (3, 6, 12, 24)
ANGLE, DRIFT = .22, .06


def pretrained():
    if _digest(BASE) != BASE_SHA:
        raise ValueError('Expected frozen V31 model')
    net = SpinResidual()
    net.load_state_dict({k: torch.from_numpy(v) for k, v in load_weights(BASE).items()})
    for layer in (net.spin[0], net.spin[2]):
        layer.requires_grad_(False)
    return net


def rotation_loss(start, end, anchor, target, drift):
    """Relative SO(3) geodesic plus accumulated world-spin error in radians.

    The smoothed sine keeps the atan2 derivative finite at both 0 and pi.
    Integrated spin is a separate diagnostic, not a replacement for SO(3)
    composition under rotations about different axes.
    """
    predicted = end@start.transpose(-1, -2)
    observed = target@anchor.transpose(-1, -2)
    delta = predicted@observed.transpose(-1, -2)
    cosine = .5*(delta.diagonal(dim1=-2, dim2=-1).sum(-1)-1.)
    skew = delta-delta.transpose(-1, -2)
    sine = (.125*skew.square().sum((-2, -1))+1.e-6).sqrt()
    angle = (torch.atan2(sine, cosine)-.001).clamp_min(0.)
    spin = (drift.square().sum(-1)+1.e-6).sqrt()-.001
    return (ANGLE*angle+DRIFT*spin).mean(1)


def train(src, out, device='cuda', steps=1440, control=False):
    src = Path(src)
    if _digest(src/'manifest.json') != MANIFEST:
        raise ValueError('Expected the frozen V27 training manifest')
    if not 100 <= steps <= 1440:
        raise ValueError('Expected 100 to 1440 updates')
    seed, horizon, long_n, rand_n = 27028, 24, 48, 24
    init(device,seed)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.118)
    net = pretrained().to(device)
    engine = Engine(4,device)
    data,body,events = dataset(src,'i27train',device)
    val,dev,contacts = dataset(src,'i27val',device)
    worlds,ticks = data[4].shape[:2]
    if (worlds,ticks) != (192,4320) or val[4].shape[:2] != (24,4320):
        raise ValueError('Invalid training duration or validation split')
    clock = torch.zeros((),device=device,dtype=torch.long)
    streams = torch.arange(long_n,device=device)
    carry = tuple(torch.zeros_like(t[:long_n,0]) for t in data[:4])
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
        state = tuple(
            torch.cat((torch.where(t==0,x[:long_n],last),x[long_n:]),0)
            for x,last in zip(initial,carry))
        anchor = previous = expanded(state, shape[-1])
        reference = (*[x[rows,start] for x in data[:4]], initial[3])
        objective = 0.
        if not control:
            last_error = anchor[3]-reference[3]
            drift = torch.zeros_like(last_error)
        for tick in range(horizon):
            tt = start+tick
            force = data[4][rows,tt]
            state = engine.step(state, force, shape, net)
            current = expanded(state, shape[-1])
            objective = objective+ENERGY*excess_energy(previous, current, force, shape[2])
            previous = current
            if not control:
                error = current[3]-data[3][rows,tt+1]
                drift = drift+(last_error+error)/120.
                last_error = error
            if tick+1 in LAGS:
                p, R, v, omega = (x[rows,tt+1] for x in data[:4])
                target = p, R, v, omega, mv(transform(R, shape[-2]), omega)
                objective = objective+supervision(anchor, current, reference, target, False)/len(LAGS)
                if not control and tick+1 in RAMP:
                    penalty = rotation_loss(anchor[1], current[1], reference[1], target[1], drift)
                    objective = objective+penalty*((tick+1)/sum(RAMP))
        # Truncated BPTT. Only the derivative is cut at this boundary.
        with torch.no_grad():
            for x,last in zip(state,carry):
                last.copy_(x[:long_n])
            clock.add_(1)
        return objective[long_n:].mean()+.06*objective[:long_n].mean()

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
    meta = dict(seed=seed,dt=1/60,horizon=horizon,streams=long_n,crops=rand_n,reset=False,
                train_worlds=worlds,seconds=ticks//60,selection='200 ms validation mm + degrees + rad/s')
    meta.update(control=control, lags=list(LAGS), weights=list(SCALE), manifest_sha256=MANIFEST,
                momentum_weight=MOMENTUM, energy_weight=ENERGY, pretrained_sha256=BASE_SHA,
                spin_widths=[22,24,16,3], trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                frozen=['spin.0','spin.2'], rotation_ramp=list(RAMP),
                angle_weight=0. if control else ANGLE, drift_weight=0. if control else DRIFT)
    print('Before',validate(),flush=True)
    optimize(out,net,loss,validate,meta,device,steps,.00015)
    print('Stream steps',int(clock.item()),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('src', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    cli.add_argument('--steps', type=int, default=1440)
    cli.add_argument('--control', action='store_true')
    args = cli.parse_args()
    train(args.src, args.out, args.device, args.steps, args.control)
