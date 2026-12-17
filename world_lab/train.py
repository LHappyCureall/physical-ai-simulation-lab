"""Train shared pair dynamics and choose a checkpoint using free rollout validation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from .model import ImpulseGraph, DT, geometry, rollout


def dataset(root, split, n):
    file = root/f"{split}_{n}.npz"
    digest = json.loads((root/"manifest.json").read_text())["files"][file.name]["sha256"]
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Data hash mismatch for {file.name}")
    with np.load(file,allow_pickle=False) as data:
        return tuple(torch.from_numpy(np.ascontiguousarray(data[k])) for k in ("state","attrs","action"))


def examples(state,attrs,action):
    """Attribute isolated interactions to edges using momentum and position residuals."""
    steps = action.shape[1]
    prev = torch.cat((state[:,:1],state[:,:-2]),1).flatten(0,1)
    current, following = state[:,:-1].flatten(0,1), state[:,1:].flatten(0,1)
    p,v,m,_,b,i,j,features,d,u,_ = geometry(current,prev,attrs.repeat_interleave(steps,0),
                                           action.flatten(0,1))
    dv = following[...,2:]-v
    impulses = dv*m[...,None]
    left, right = impulses[b,i],impulses[b,j]
    momentum = (right-left)/2
    magnitude = momentum.norm(dim=1)
    # Exclude ambiguous simultaneous contacts from one-edge supervision only.
    valid = (right+left).norm(dim=1) < .0002
    positive = magnitude > .0001
    dp = (following[...,:2]-p-DT*v)*m[...,None]
    displacement = (dp[b,j]-dp[b,i])/2
    fraction = (displacement*momentum).sum(-1)/(DT*magnitude.square()).clamp_min(1e-12)
    tau = (1-fraction).clamp(0,1)
    normal = F.normalize(d+u*(DT*tau[:,None]),dim=-1)
    approach = -(u*normal).sum(-1)
    relative = ((dv[b,j]-dv[b,i])*normal).sum(-1)
    gain = (relative/approach.clamp_min(.02)).clamp(0,2)
    valid &= ~positive | (approach > .02)
    labels = torch.stack((positive.float(),gain,tau),1)
    return torch.cat((features,labels),1)[valid]


def objective(net, batch):
    logits, magnitude, time = net.edge(batch[:,:8]).unbind(1)
    contact, gain, tau = batch[:,8:].unbind(1)
    classification = F.binary_cross_entropy_with_logits(logits,contact)
    regression = (2*magnitude.sigmoid()-gain).square() + (time.sigmoid()-tau).square()
    return classification + 5*(contact*regression).sum()/contact.sum().clamp_min(1)


@torch.no_grad()
def validate(model, val):
    errors = []
    for states, attrs, actions in val:
        sim = rollout(model,states[:,0],attrs,actions[:,:90])
        errors.append((sim[:,1:,:,:2]-states[:,1:91,:,:2]).norm(dim=-1).mean())
    return float(torch.stack(errors).mean()*1000)


def save(path, state):
    temp = path.with_suffix(".partial")
    torch.save(state,temp)
    temp.replace(path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    root,out = args.data,args.out
    data_hash = hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest()
    config = dict(seed=args.seed,batch_size=args.batch_size,check_every=args.check_every,
                  lr=args.lr,threads=args.threads,manifest_sha256=data_hash)
    if not args.resume:
        out.mkdir(parents=True,exist_ok=False)
    net = ImpulseGraph()
    optimizer = torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001)
    rows = torch.cat([examples(*dataset(root,"train",n)) for n in (2,3,4)])
    val = [dataset(root,"val",n) for n in (3,4)]
    print(f"Supervised edges {len(rows)}, impacts {int(rows[:,8].sum())}",flush=True)
    start, best, history, winner = 0, float("inf"), [], None
    if args.resume:
        checkpoint = torch.load(out/"latest.pt",weights_only=True,map_location="cpu")
        if checkpoint["config"]!=config:
            raise ValueError("Resume requires the same data and training settings")
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
        start,best,history,winner = (checkpoint[k] for k in ("step","best","history","winner"))
        if args.steps <= start:
            raise ValueError("--steps is a total budget and must exceed the last checkpoint")
    total = 0.
    last = start
    for step in range(start+1,args.steps+1):
        if step in (20001,60001):
            for group in optimizer.param_groups:
                group["lr"] *= .3
        batch = rows[torch.randint(len(rows),(args.batch_size,))]
        loss = objective(net,batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.detach())
        if step % args.check_every == 0 or step == args.steps:
            score = validate(net,val)
            if not np.isfinite([score,total]).all():
                raise RuntimeError("Nonfinite loss or validation")
            if score < best:
                best = score
                winner = {k:v.detach().clone() for k,v in net.state_dict().items()}
            history.append(dict(step=step,mean_loss=total/(step-last),val_ade90_mm=score))
            total,last = 0.,step
            save(out/"latest.pt",dict(config=config,step=step,model=net.state_dict(),winner=winner,
                 best=best,optimizer=optimizer.state_dict(),history=history,rng=torch.get_rng_state()))
            np.savez_compressed(out/"best.npz", **{k:v.numpy() for k,v in winner.items()})
            log = dict(config=config, steps=step,edges=len(rows),impacts=int(rows[:,8].sum()),
                       parameters=sum(p.numel() for p in net.parameters()),history=history,
                       best_step=min(history,key=lambda r:r["val_ade90_mm"])["step"])
            (out/"learning.json").write_text(json.dumps(log,indent=2,allow_nan=False)+"\n")
            print(f"step {step} | loss {history[-1]['mean_loss']:.5f} | val ADE90 {score:.2f} mm | best {best:.2f}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=100000)
    parser.add_argument("--check-every",type=int,default=2500)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=.002)
    parser.add_argument("--seed",type=int,default=713)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if min(args.steps,args.check_every,args.batch_size,args.threads,args.lr)<=0:
        parser.error("Training sizes, learning rate and thread counts must be positive")
    train(args)
