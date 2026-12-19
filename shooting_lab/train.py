"""V31 paired 12-step fine-tuning with a bounded angular contact correction."""
import argparse
from pathlib import Path

import torch

from adjoint_lab.train import (ENERGY, LAGS, MANIFEST, MOMENTUM, SCALE, excess_energy,
                                expanded, supervision)
from coupled_lab.engine import Engine
from pose_lab.fit import init, optimize
from recursive_lab.engine import transform, mv
from recursive_lab.model import SpinResidual
from recursive_lab.pack import _digest, load_weights
from recursive_lab.train import dataset


BASE = Path(__file__).resolve().parents[1]/'reference/adjoint/model/weights.npz'
BASE_SHA = '67ded591ffc1dde9c24ea4a52d5e04877925c64ee247bcf9025f6946ee0e6654'
EVENT_WEIGHTS = (.65, 1.4, 1.8)


def pretrained():
    if _digest(BASE) != BASE_SHA:
        raise ValueError('Expected frozen V29 model')
    net = SpinResidual()
    net.contact.load_state_dict({k: torch.from_numpy(v) for k, v in load_weights(BASE).items()})
    return net


def event_classes(events, worlds, ticks, horizon):
    """Classify training windows using only the archived 60 Hz pair flag.

    Six quiet bins delimit successive scene-level impacts. A hit belongs to
    its onset's ordinal even inside a sustained cluster. Repeats take priority
    if a window contains both the first and a later impact.
    """
    hit = torch.zeros((worlds, ticks), device=events.device, dtype=torch.bool)
    hit[events[:, 0], events[:, 1]] = True
    time = torch.arange(ticks, device=events.device)[None]
    last = torch.where(hit, time, -7).cummax(1).values
    previous = torch.cat((torch.full_like(last[:, :1], -7), last[:, :-1]), 1)
    ordinal = (hit & (time-previous > 6)).long().cumsum(1)
    classes = hit.long()*ordinal.clamp_max(2)
    return classes.unfold(1, horizon, 1).amax(-1)


def weighted(loss, weight):
    return (loss*weight).sum()/weight.sum()


def train(src, out, device='cuda', steps=1440, control=False):
    src = Path(src)
    if _digest(src/'manifest.json') != MANIFEST:
        raise ValueError('Expected the frozen V27 training manifest')
    if not 100 <= steps <= 1440:
        raise ValueError('Expected 100 to 1440 updates')
    seed, horizon, long_n, rand_n = 27028, 12, 48, 48
    init(device,seed)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.40)
    net = pretrained().to(device)
    engine = Engine(4,device)
    data,body,events = dataset(src,'i27train',device)
    val,dev,contacts = dataset(src,'i27val',device)
    worlds,ticks = data[4].shape[:2]
    if (worlds,ticks) != (192,4320) or val[4].shape[:2] != (24,4320):
        raise ValueError('Invalid training duration or validation split')
    classes = event_classes(events, worlds, ticks, horizon)
    rates = (1., 1., 1.) if control else EVENT_WEIGHTS
    priorities = torch.tensor(rates, device=device)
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
        for tick in range(horizon):
            tt = start+tick
            force = data[4][rows,tt]
            state = engine.step(state, force, shape, net)
            current = expanded(state, shape[-1])
            objective = objective+ENERGY*excess_energy(previous, current, force, shape[2])
            previous = current
            if tick+1 in LAGS:
                p, R, v, omega = (x[rows,tt+1] for x in data[:4])
                target = p, R, v, omega, mv(transform(R, shape[-2]), omega)
                objective = objective+supervision(anchor, current, reference, target, False)/len(LAGS)
        # Truncated BPTT. Only the derivative is cut at this boundary.
        with torch.no_grad():
            for x,last in zip(state,carry):
                last.copy_(x[:long_n])
            clock.add_(1)
        weight = priorities[classes[rows,start]]
        return (weighted(objective[long_n:], weight[long_n:])
                +.06*weighted(objective[:long_n], weight[:long_n]))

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
                spin_widths=[22,24,16,3], event_weights=list(rates), quiet_bins=6)
    print('Before',validate(),flush=True)
    optimize(out,net,loss,validate,meta,device,steps,.0005)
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
