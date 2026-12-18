"""Training reads only train and val. Save validation-selected tensors without pickle."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from .data import load, sensor, digest
from .gru import ActionGRU


def save(model, path):
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **{k: x.detach().cpu().numpy() for k, x in model.state_dict().items()})
    path.with_suffix(".tmp").replace(path)


def restore(model, path):
    with np.load(path, allow_pickle=False) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model.eval()


def examples(root, split, device):
    x, a = load(root, split)
    obs = x[:, 0, :5] if split == "train" else sensor(x, split)
    return tuple(torch.as_tensor(v, device=device) for v in
                 (np.repeat(obs, a.shape[1], 0), a[:, :, 4:].reshape(-1,40,2),
                  x[:, :, 5:].reshape(-1,40,2,2)))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.12)
    obs, actions, future = examples(args.data, "train", args.device)
    dev = examples(args.data, "val", args.device)
    model = ActionGRU().to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    config = dict(steps=args.steps, batch=args.batch, seed=args.seed, device=args.device,
                  torch=str(torch.__version__), parameters=sum(p.numel() for p in model.parameters()),
                  dataset=digest(args.data/"manifest.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    history, best, start = [], float("inf"), time.monotonic()
    for step in range(1, args.steps+1):
        model.train()
        lr = .00012 + .00288*(1+math.cos(math.pi*step/args.steps))/2
        optim.param_groups[0]["lr"] = lr
        ix = torch.randint(len(obs), (args.batch,), device=args.device)
        inp = obs[ix]
        noise = torch.rand((len(ix),1,1,1), device=args.device)*.00055
        pred = model(inp+noise*torch.randn_like(inp), actions[ix])
        y = future[ix]
        loss = F.smooth_l1_loss(pred*10, y*10, beta=.08)
        loss += .35*F.smooth_l1_loss(pred.diff(dim=1)*30, y.diff(dim=1)*30, beta=.1)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optim.step()
        if step == 1 or step % 250 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                err = (model(*dev[:2])-dev[2]).norm(dim=-1).mean().item()*1000
            if not math.isfinite(err):
                raise RuntimeError("Nonfinite validation")
            history.append(dict(step=step, train_loss=loss.item(), val_mm=err))
            if err < best:
                best = err
                config["selected_step"] = step
                save(model, args.out/"gru.npz")
            raw = dict(config=config, history=history)
            (args.out/"gru.json").write_text(json.dumps(raw, indent=2)+"\n", newline="\n")
            print(f"{step}/{args.steps}  val {err:.3f} mm  best {best:.3f}  {time.monotonic()-start:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--seed", type=int, default=12001)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    train(ap.parse_args())
