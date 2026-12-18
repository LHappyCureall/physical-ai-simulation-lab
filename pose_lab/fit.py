"""GPU or CPU optimization with exact update counts and held-out checkpoint selection."""
from pathlib import Path
import time
import json
import numpy as np
import torch
from torch import nn


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf8', newline='\n')


def init(device, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.11)


def optimize(dest, model, loss_fn, validate, meta, device, steps, lr=.002, graph=True):
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    gpu = device == 'cuda'
    rate = torch.tensor(lr, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, fused=gpu, capturable=gpu, foreach=False)
    meta.update(device=torch.cuda.get_device_name() if gpu else 'cpu', steps=steps, history=[],
                torch=str(torch.__version__), parameters=sum(p.numel() for p in model.parameters()))
    def step():
        opt.zero_grad(set_to_none=True)
        loss_fn().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    start = time.perf_counter()
    if gpu and graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(10):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        record = torch.cuda.CUDAGraph()
        with torch.cuda.graph(record):
            step()
        advance = record.replay
    else:
        for _ in range(10):
            step()
        advance = step
    best = np.inf
    for k in range(11, steps+1):
        if k in (int(steps*.4), int(steps*.7), int(steps*.9)):
            rate.mul_(.25)
        advance()
        if k in (100, 500, 1000, 2000, steps) or k % max(100, steps//20) == 0:
            with torch.no_grad():
                info = validate()
                meta['history'].append(dict(step=k, rate=rate.item(), **info))
                if info['score'] < best:
                    best = info['score']
                    meta['selected'] = k
                    np.savez_compressed(dest/'weights.npz', **{n: x.cpu().numpy()
                                        for n, x in model.state_dict().items()})
                meta['elapsed_seconds'] = time.perf_counter()-start
                write(dest/'train.json', meta)
                print(k, {key: round(v, 4) for key, v in info.items()},
                      f"{meta['elapsed_seconds']:.1f}s", flush=True)


def train_push(src, dest, device, steps):
    from .push import training_data
    init(device, 15111)
    def samples(key):
        archive = src/f'{key}_push.npz'
        if archive.exists():
            with np.load(archive) as z:
                return z['x'], z['y']
        return training_data(src, key)
    x, y, vx, vy = [torch.as_tensor(t, device=device) for key in ('armtrain', 'armval')
                    for t in samples(key)]
    model = nn.Sequential(nn.Linear(x.shape[-1], 128), nn.SiLU(), nn.Linear(128, 128),
                          nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 72)).to(device)
    def loss():
        ids = torch.randint(len(x), (256,), device=device)
        d = model(x[ids]).reshape(-1, 4, 3, 6)-y[ids]
        l = (d.square()+.0001).sqrt()
        return l.mean()+l[:, -1, 0].mean()+l[:, -1, 0, :2].mean()
    scale = torch.tensor([50., 30., 10.], device=device)
    def validate():
        d = model(vx).reshape(-1, 4, 3, 6)-vy
        pos = torch.linalg.vector_norm(d[..., :3]*scale, dim=-1)
        return dict(score=float(pos[:, -1, 0].mean().item()), all_body_mm=float(pos.mean().item()))
    optimize(dest, model, loss, validate, dict(seed=15111, batch=256, train=len(x),
             val=len(vx), selection='Target 3D translation at one second in mm'), device, steps)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--steps', type=int, default=40000)
    args = p.parse_args()
    if args.steps < 100:
        p.error('Use at least 100 updates')
    train_push(args.src, args.dest, args.device, args.steps)
