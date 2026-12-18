"""Learn probe-conditioned weights with a multi-step PhysX trajectory objective."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from pathlib import Path
from .bank import candidates
from .data import load, sensor, digest
from .train import save


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 32),
                                    nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.logits(features).squeeze(-1).softmax(dim=1)


def combine(model, features, trajectories):
    w = model(features)
    return torch.bmm(w.unsqueeze(1), trajectories.flatten(2)).reshape(
        len(w), *trajectories.shape[2:])


def examples(root, split, views, device, seed):
    x, a = load(root, split)
    truth = x[:, :, 5:]
    rng = np.random.default_rng(seed)
    blocks = []
    for rep in range(views):
        if split == "train":
            raw = x[:, 0, :5]
            sigma = rng.uniform(.00015, .00045, (len(x), 1, 1, 1))
            obs = raw + rng.normal(size=raw.shape)*sigma
        else:
            obs = sensor(x, split)
        features, paths = [], []
        for start in range(0, len(obs), 128):
            cut = slice(start, start+128)
            f, p = candidates(obs[cut], a[cut])
            features.append(f)
            paths.append(p)
        blocks.append((np.concatenate(features), np.concatenate(paths), truth))
        print(split, rep+1, "of", views, "probe variations")
    return tuple(torch.as_tensor(np.concatenate(v), device=device) for v in zip(*blocks))


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.12)
    f, paths, y = examples(args.data, "train", args.views, args.device, args.seed)
    dev = examples(args.data, "val", 1, args.device, args.seed)
    model = Evidence().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=.0001)
    config = dict(steps=args.steps, batch=args.batch, views=args.views, device=args.device,
                  parameters=sum(p.numel() for p in model.parameters()), seed=args.seed,
                  torch=str(torch.__version__), dataset=digest(args.data/"manifest.json"))
    hist, best, start = [], float("inf"), time.monotonic()
    for step in range(1, args.steps+1):
        ix = torch.randint(len(f), (args.batch,), device=args.device)
        pred = combine(model, f[ix], paths[ix])
        d = (pred-y[ix]).norm(dim=-1)
        loss = 100*(d.mean()+.15*d[:, :, -1].mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 200 == 0 or step == args.steps:
            with torch.no_grad():
                val = (combine(model, *dev[:2])-dev[2]).norm(dim=-1).mean().item()*1000
            if not np.isfinite(val):
                raise ValueError("Nonfinite validation")
            hist.append(dict(step=step, train_loss=loss.item(), val_mm=val))
            if val < best:
                best = val
                config["selected_step"] = step
                save(model, args.out/"evidence.npz")
            raw = dict(config=config, history=hist)
            (args.out/"evidence.json").write_text(json.dumps(raw, indent=2)+"\n", newline="\n")
            print(f"{step}/{args.steps}  val {val:.3f} mm  best {best:.3f}  {time.monotonic()-start:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--views", type=int, default=5)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--seed", type=int, default=12002)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    train(ap.parse_args())
