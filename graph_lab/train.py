"""Train the contact line graph against the measured change of each body."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .data import write_json


class Graph(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Linear(14, width)
        self.first = nn.Linear(width*3, width)
        self.second = nn.Linear(width*3, width)
        self.out = nn.Linear(width, 2)

    def forward(self, x, links, impulse):
        h = self.embed(x).tanh()
        for layer in (self.first, self.second):
            h = layer(torch.cat((h, links@h, links.abs()@h), -1)).tanh()
        enabled = links.abs().sum(-1, keepdim=True) > 1.e-8
        correction = (.02*self.out(h)).clamp(-.15, .15)
        return torch.relu(impulse+enabled*correction)


def train(source, dest, steps=120000, device='cuda', batch=256, seed=14117):
    dest.mkdir(exist_ok=False, parents=True)
    gpu = device == 'cuda'
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if gpu:
        torch.cuda.set_per_process_memory_fraction(.10)
    def load(split):
        with np.load(source/f'{split}_graphs.npz') as data:
            return [torch.as_tensor(data[k], dtype=torch.float32, device=device)
                    for k in ('x', 'links', 'impulse', 'lift', 'target')]
    fit, val = load('train'), load('val')
    net = Graph().to(device)
    rate = torch.tensor(.002, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, fused=gpu, foreach=False, capturable=gpu,
                            weight_decay=.0005)
    def residual(x, links, impulse, lift, target):
        return lift@net(x, links, impulse)-target

    def step():
        idx = torch.randint(len(fit[0]), (batch,), device=device)
        opt.zero_grad(set_to_none=True)
        d = residual(*(arr[idx] for arr in fit))
        # Robust loss in body coordinates, with velocity and step displacement / dt.
        loss = (d.square()+1.e-9).sqrt().mean()
        loss.backward()
        opt.step()

    meta = dict(steps=steps, batch=batch, seed=seed, framework=str(torch.__version__),
                device=torch.cuda.get_device_name() if gpu else 'cpu', train=len(fit[0]), val=len(val[0]),
                parameters=sum(p.numel() for p in net.parameters()), history=[])
    start = perf_counter()
    if gpu:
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
            rate.mul_(.25)
        advance()
        if k in (100, 500, 1000, 3000, 6000, steps) or k % 10000 == 0:
            with torch.no_grad():
                d = residual(*val).reshape(len(val[0]), -1, 2, 2)
                dv, motion = (torch.linalg.vector_norm(d, dim=2).mean((0, 1))*1000).tolist()
                meta['history'].append(dict(step=k, lr=rate.item(), velocity_mm_s=dv,
                                            displacement_mm=motion/120))
                np.savez_compressed(dest/f'graph_{k}.npz', **{key: v.cpu().numpy()
                                    for key, v in net.state_dict().items()})
                meta['elapsed_s'] = perf_counter()-start
                write_json(dest/'train.json', meta)
                print(f"{k} | {dv:.4f} mm/s | {motion/120:.5f} mm | {meta['elapsed_s']:.1f}s", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--steps', type=int, default=120000)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a = p.parse_args()
    if a.steps < 100:
        p.error('Need at least 100 steps')
    train(a.source, a.dest, a.steps, a.device)
