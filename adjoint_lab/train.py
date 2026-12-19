"""Train V29 over a full pass of 72-second trajectories with 12-step TBPTT."""
import argparse
from pathlib import Path

import torch
from coupled_lab.engine import Engine
from pose_lab.fit import init, optimize
from recursive_lab.engine import Residual, transform, mv
from recursive_lab.pack import _digest
from recursive_lab.train import dataset


LAGS = (1, 3, 6, 12)
MANIFEST = '314a01a095f4983a8e7ec028c26d99c74a40ecafdd31a15a9ecb728c9d566772'
SCALE = (1., 2., .10, .012)
MOMENTUM, ENERGY = 10., .25


def excess_energy(before, after, force, mass):
    """Positive mechanical energy creation in J, summed across bodies first.

    Each state is (p, R, v, omega, L). Gravity enters through potential.
    The measured 60 Hz force acts at the COM. Static walls and ground have
    zero prescribed velocity. Dissipation is allowed, including at impacts.
    """
    def kinetic(s):
        return .5*(mass*s[2].square()+s[3]*s[4]).sum((1, 2))
    dx = after[0]-before[0]
    potential = (9.81*mass*dx[..., 2:]).sum((1, 2))
    work = (force*dx).sum((1, 2))
    return (kinetic(after)-kinetic(before)+potential-work).relu()


def increment(anchor, end):
    """Relative rotation uses a world-frame SO(3) increment, avoiding angle wrapping."""
    return (end[0]-anchor[0], end[1]@anchor[1].transpose(-1, -2),
            end[2]-anchor[2], end[3]-anchor[3], end[4]-anchor[4])


def supervision(anchor, end, reference, target, control):
    # Historical carried states can differ from the recorded crop origin.
    # Measure each trajectory's own changes rather than accumulated offsets.
    predicted = increment(anchor, end)
    actual = increment(reference, target)
    def err(delta, eps):
        return ((delta.flatten(1).square()+eps**2).sqrt()-eps).mean(1)
    cost = sum(scale*err(predicted[i]-actual[i], .001) for i, scale in enumerate(SCALE))
    if not control:
        # Contact torque changes spin. Match its recorded angular impulse
        # using the same inferred inertia on each side of the comparison.
        cost = cost+MOMENTUM*err(predicted[4]-actual[4], 1.e-6)
    return cost


def expanded(state, inv):
    p, R, v, L = state
    return p, R, v, mv(transform(R, inv), L), L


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
    net = Residual().to(device)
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
        for tick in range(horizon):
            tt = start+tick
            force = data[4][rows,tt]
            state = engine.step(state, force, shape, net)
            if not control or tick+1 in LAGS:
                current = expanded(state, shape[-1])
            if not control:
                objective = objective+ENERGY*excess_energy(previous, current, force, shape[2])
                previous = current
            if tick+1 in LAGS:
                p, R, v, omega = (x[rows,tt+1] for x in data[:4])
                target = p, R, v, omega, mv(transform(R, shape[-2]), omega)
                objective = objective+supervision(anchor, current, reference, target, control)/len(LAGS)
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
                momentum_weight=0. if control else MOMENTUM, energy_weight=0. if control else ENERGY)
    print('Before',validate(),flush=True)
    optimize(out,net,loss,validate,meta,device,steps,.0015)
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
