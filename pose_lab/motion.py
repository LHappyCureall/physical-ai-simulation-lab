"""Action-conditioned SE(3) forecasts for all three bodies at 10 Hz."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from .representation import matrices
from .fit import init, optimize

from .representation import SCALE, inputs

def pack(src, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('train', 'val'):
        with np.load(src/f'{name}.npz') as d:
            x, u = inputs(d['state'], d['force'])
        np.savez_compressed(dest/f'{name}_motion.npz', x=x, u=u)
    from .push import training_data
    for name in ('armtrain', 'armval'):
        x, y = training_data(src, name)
        np.savez_compressed(dest/f'{name}_push.npz', x=x, y=y)


class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(45, 128), nn.SiLU(), nn.Linear(128, 128), nn.Tanh())
        self.recurrent = nn.GRU(9+45, 128, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 27))

    def forward(self, x, u):
        # All steps condition on the start and the causal sequence of force impulses.
        b, t = u.shape[:2]
        anchor = x.reshape(b, 45)
        state = self.start(anchor).unsqueeze(0)
        controls = torch.cat((anchor[:, None].expand(-1, t, -1), u.reshape(b, t, 9)), dim=-1)
        h = self.recurrent(controls, state)[0]
        return self.head(h).reshape(b, t, 3, 9)+x[:, None, :, :9]


def train(src, dest, device='cuda', steps=60000):
    init(device, 15551)
    def load(key):
        with np.load(src/f'{key}_motion.npz') as data:
            return [torch.as_tensor(data[k], device=device) for k in ('x', 'u')]
    x, u = load('train')
    vx, vu = load('val')
    net = Motion().to(device)
    batch, length = 64, u.shape[1]
    offsets = torch.arange(length, device=device)[None]
    weights = 1.+3.*torch.exp(-offsets/5.)
    scale = torch.as_tensor(SCALE, device=device)
    def loss_fn():
        idx = torch.randint(len(x), (batch, 1), device=device)
        # Half of each batch uses the entire six seconds. Random starts train re-initialization.
        start = torch.randint(length-5, (batch, 1), device=device)
        start[:batch//2] = 0
        time = start+offsets
        mask = (time < length)*weights
        time = time.clamp(max=length-1)
        y = x[idx, time+1, :, :9]
        pred = net(x[idx[:, 0], start[:, 0]], u[idx, time])
        e = pred-y
        pos = (e[..., :3].square()+1.e-4).sqrt().mean((-1,-2))
        rot = e[..., 3:].square().mean((-1,-2))
        return ((pos+.30*rot)*mask).sum()/mask.sum()
    def val():
        z = net(vx[:, 0], vu)
        d = torch.linalg.vector_norm((z[..., :3]-vx[:, 1:, :, :3])*scale, dim=-1)*1000
        angle = matrices(z[..., 3:].cpu().numpy())
        truth = matrices(vx[:, 1:, :, 3:9].cpu().numpy())
        angle = np.rad2deg(np.arccos(np.clip(((angle*truth).sum((-2, -1))-1)*.5, -1., 1.)))
        return dict(xyz_mm=d.mean().item(), rotation_deg=float(angle.mean()),
                    score=float(d.mean().item()+.4*angle.mean()), final_mm=d[:, -1].mean().item())
    optimize(dest, net, loss_fn, val, dict(seed=15551, batch=batch, train=len(x), val=len(vx),
             seconds=6, selection='Mean XYZ mm + 0.4 times mean rotation degrees'), device, steps, .0015)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['pack', 'train'])
    p.add_argument('src', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--steps', type=int, default=60000)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = p.parse_args()
    if a.mode == 'pack':
        pack(a.src, a.dest)
    elif a.steps < 100:
        p.error('Use at least 100 updates')
    else:
        train(a.src, a.dest, a.device, a.steps)
