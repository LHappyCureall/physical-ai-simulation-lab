"""Fit point predictions from complete nine-member open-loop forecasts at 10 Hz."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from .train import save_json


def fit(src, out, steps, device):
    if (out/'mix.npz').exists():
        raise FileExistsError(out/'mix.npz')
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(13581)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
    def read(key):
        with np.load(src/f'{key}.npz') as data:
            return tuple(torch.tensor(data[k], device=device) for k in ('x', 'y', 'target'))
    tx, ty, tt = read('train')
    vx, vy, vt = read('val')
    net = nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                        nn.Linear(32, 4)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=device == 'cuda')
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00002)
    start = time.perf_counter()
    meta = dict(seed=13581, batch_worlds=16, steps=steps, seconds_per_world=int(tx.shape[1])/10,
                frames_per_world=int(tx.shape[1]), parameters=sum(p.numel() for p in net.parameters()),
                training_worlds=len(tx), validation_worlds=len(vx), history=[])
    best = float('inf')

    def distance(x, y, target):
        pos = (net(x).softmax(-1)[..., None]*y).sum(-2)
        return torch.linalg.vector_norm(pos-target, dim=-1)

    for step in range(1, steps+1):
        # Every batch contains all bodies and all evaluation times in each sampled world.
        idx = torch.randint(len(tx), (16,), device=device)
        d = distance(tx[idx], ty[idx], tt[idx])
        loss = d.mean()+.25*d[:, -1].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step == 1 or step % 1000 == 0 or step == steps:
            with torch.no_grad():
                err = distance(vx, vy, vt)
                ade = float(err.mean().item()*1000)
                end = float(err[:, -1].mean().item()*1000)
            meta['history'].append(dict(step=step, val_path_mm=ade, val_final_mm=end))
            if ade < best:
                meta['selected'] = step
                best = ade
                np.savez_compressed(out/'mix.npz', **{n: v.cpu().numpy() for n, v in net.state_dict().items()})
            meta['elapsed_seconds'] = time.perf_counter()-start
            save_json(out/'mix.json', meta)
            print(f"{step} | 10 Hz val ADE {ade:.3f} mm | final {end:.3f} mm | "
                  f"{meta['elapsed_seconds']:.1f} s", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = p.parse_args()
    fit(a.source, a.dest, a.steps, a.device)
