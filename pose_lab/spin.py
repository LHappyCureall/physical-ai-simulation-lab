"""A shared body-wise rotation head predicts finite rotation vectors in the world frame."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .fit import init, optimize
from .representation import matrices, records


class Spin(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(30, 64), nn.SiLU(), nn.Linear(64, 64), nn.Tanh())
        self.rnn = nn.GRU(33, 64, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, x, u):
        # x comprises the starting pose, neighbours and velocities. Controls are causal.
        t = u.shape[1]
        inputs = torch.cat((x[:, None].expand(-1, t, -1), u), -1)
        h = self.rnn(inputs, self.start(x)[None])[0]
        return self.readout(h)


def train(src, dest, device, steps):
    init(device, 15554)
    def load(key):
        with np.load(src/f'{key}_motion.npz') as data:
            f, u = records(data['x'], data['u'])
        rot = matrices(f[..., 3:9])
        return [torch.as_tensor(v, device=device) for v in (f,u,rot)]
    x, u, r = load('train')
    vx, vu, vr = load('val')
    model = Spin().to(device)
    t = u.shape[1]
    offsets = torch.arange(t, device=device)[None]
    w = 1.+5*torch.exp(-offsets/6.)
    batch = 96
    def losses(vector, relative):
        # trace(exp(v)^T R) in Rodrigues form. Stable around v = 0.
        theta = (vector.square().sum(-1)+1.e-7).sqrt()
        a = torch.sin(theta)/theta
        b = .5*(torch.sin(.5*theta)/(.5*theta)).square()
        tr = relative.diagonal(dim1=-2, dim2=-1).sum(-1)
        cross = torch.stack((relative[..., 2, 1]-relative[..., 1, 2],
                             relative[..., 0, 2]-relative[..., 2, 0],
                             relative[..., 1, 0]-relative[..., 0, 1]), -1)
        trace = (torch.cos(theta)*tr + a*(vector*cross).sum(-1)
                 + b*((relative@vector[..., None]).squeeze(-1)*vector).sum(-1))
        return (3.-trace).clamp(min=0.)
    def loss():
        ids = torch.randint(len(x), (batch, 1), device=device)
        start = torch.randint(t-4, (batch, 1), device=device)
        start[:batch//2] = 0
        time = start+offsets
        mask = (time < t)*w
        time = time.clamp(max=t-1)
        y = r[ids, time+1]@r[ids, start].transpose(-1,-2)
        v = model(x[ids[:, 0], start[:, 0]], u[ids, time])
        objective = (losses(v, y)+.0025).sqrt()+.006*v.square().sum(-1)
        return (objective*mask).sum()/mask.sum()
    def val():
        pred = model(vx[:, 0], vu)
        val = losses(pred, vr[:, 1:]@vr[:, :1].transpose(-1, -2))
        angle = torch.rad2deg(torch.acos((1.-val*.5).clamp(-1., 1.)))
        return dict(score=angle.mean().item(), first_second=angle[:, :10].mean().item(),
                    terminal=angle[:, -1].mean().item())
    optimize(dest, model, loss, val, dict(seed=15554, batch=batch, train_bodies=len(x), val_bodies=len(vx),
             seconds=6, selection='Mean geodesic SO(3) error in degrees'), device, steps, .0015)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--steps', type=int, default=40000)
    a = p.parse_args()
    if a.steps < 100:
        p.error('Use at least 100 updates')
    train(a.src, a.dest, a.device, a.steps)
