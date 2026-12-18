"""Train a material-conditioned two-output contact law from isolated PhysX edges."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        # Independent material tables for rebound and within-tick displacement.
        self.table = nn.Parameter(torch.full((4, 2), .7))
        self.release = nn.Parameter(torch.tensor([.5, .1]))
        self.net = nn.Sequential(nn.Linear(8, 48), nn.Tanh(), nn.Linear(48, 48),
                                 nn.Tanh(), nn.Linear(48, 3))

    def forward(self, x):
        c, g = x[:, 4], x[:, 5]
        e = x[:, :4] @ self.table
        residual = self.net(x)
        speed = e[:, 0]*c + .005*residual[:, 0]*x[:, 7]
        motion = (e[:, 1]-1)*g + .002*residual[:, 1]*x[:, 7]
        release = torch.relu(-g*self.release[0]+c*self.release[1]+.02*residual[:, 2])
        return torch.stack((torch.where(c > 0, speed, -c),
                            torch.where(c > 0, motion, -c+release)), 1)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def fit(src, dest, steps=120000, batch=512, seed=1337, device='cuda'):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    cuda = device == 'cuda'
    if cuda:
        torch.cuda.set_per_process_memory_fraction(.12)
    def read(key):
        with np.load(src/f'{key}_edges.npz') as data:
            return torch.tensor(data['edges'], device=device)
    train, val = read('train'), read('val')
    model = Contact().to(device)
    lr = torch.tensor(.002, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0., capturable=cuda,
                            fused=cuda, foreach=False)
    history = []
    meta = dict(seed=seed, steps=steps, batch=batch, torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if cuda else 'cpu', training_edges=len(train),
                validation_edges=len(val), parameters=sum(p.numel() for p in model.parameters()),
                history=history)
    start = time.perf_counter()

    def step():
        rows = train[torch.randint(len(train), (batch,), device=device)]
        opt.zero_grad(set_to_none=True)
        err = (model(rows[:, :8])-rows[:, 8:])*rows[:, 6:7]
        # Smooth absolute deviations with 0.05 mm/s transition for rare anomalous labels.
        loss = (err.square()+2.5e-9).sqrt().mean()
        loss.backward()
        opt.step()

    if cuda:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(10):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        advance = graph.replay
    else:
        for _ in range(10):
            step()
        advance = step
    for k in range(11, steps+1):
        if k in (int(.4*steps), int(.7*steps), int(.9*steps), int(.98*steps)):
            lr.mul_(.2)
        advance()
        if k % max(100, steps//12) == 0 or k in (100, 1000, steps):
            with torch.no_grad():
                err = ((model(val[:, :8])-val[:, 8:])*val[:, 6:7]).abs().cpu().numpy()
                velocity, displacement = (err.mean(0)*1000).tolist()
                history.append(dict(step=k, lr=lr.item(), velocity_mm_s=velocity,
                                    displacement_um=displacement*1000/120))
                np.savez_compressed(dest/f'contact_{k}.npz',
                                    **{n: v.cpu().numpy() for n, v in model.state_dict().items()})
                meta['elapsed_seconds'] = time.perf_counter()-start
                save_json(dest/'fit.json', meta)
                print(f"{k:6} | val normal speed {velocity:.5f} mm/s | "
                      f"val step {displacement*1000/120:.4f} um | {meta['elapsed_seconds']:.1f} s", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--steps', type=int, default=120000)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = p.parse_args()
    if args.steps < 100:
        p.error('Use at least 100 updates')
    fit(args.source, args.dest, args.steps, device=args.device)
