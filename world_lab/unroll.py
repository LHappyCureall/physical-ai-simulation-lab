"""Fine-tune the best edge network on increasingly long open-loop segments."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .model import ImpulseGraph
from .train import dataset, save, validate


def load_net(path):
    model = ImpulseGraph()
    with np.load(path,allow_pickle=False) as w:
        model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return model


def loss_on_segment(net, data, steps, batch):
    s, attrs, a = data
    idx = torch.randint(len(s),(batch,))
    t = torch.randint(s.size(1)-steps,(batch,))
    prev = s[idx,(t-1).clamp_min(0)]
    current = s[idx,t]
    loss = 0.
    for k in range(steps):
        predicted = net(current,prev,attrs[idx],a[idx,t+k])
        residual = predicted - s[idx,t+k+1]
        xy = (residual[...,:2]/.01).square().sum(-1)
        dv = (residual[...,2:]/.1).square().sum(-1)
        loss = loss + (xy.log1p()+.1*dv.log1p()).mean()
        prev,current = current,predicted
    return loss/steps


def refine(args):
    root, start, out = args.data,args.pretrained,args.out
    torch.set_num_threads(1)
    torch.manual_seed(718)
    config = dict(batch=32,lr=.00015,period=args.period,horizons=[4,8,16,32],
                  source=hashlib.sha256((start/"best.npz").read_bytes()).hexdigest(),
                  manifest=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest())
    if config["manifest"] != json.loads((start/"learning.json").read_text())["config"]["manifest_sha256"]:
        raise ValueError("Pretraining and rollout data differ")
    net = load_net(start/"best.npz")
    optimizer = torch.optim.AdamW(net.parameters(),lr=config["lr"])
    train = [dataset(root,"train",n) for n in (2,3,4)]
    val = [dataset(root,"val",n) for n in (3,4)]
    if args.resume:
        old = torch.load(out/"latest.pt",map_location="cpu",weights_only=True)
        if old["config"] != config:
            raise ValueError("Checkpoint mismatch")
        net.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        winner,history=old["winner"],old["history"]
    else:
        out.mkdir(parents=True,exist_ok=False)
        winner={k:v.clone() for k,v in net.state_dict().items()}
        history=[dict(step=0,horizon=0,val_ade90_mm=validate(net,val))]
    best = min(r["val_ade90_mm"] for r in history)
    avg,count=0.,0
    for step in range(history[-1]["step"]+1,4*args.period+1):
        horizon=config["horizons"][(step-1)//args.period]
        loss=loss_on_segment(net,train[step%3],horizon,config["batch"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        optimizer.step()
        avg += float(loss.detach())
        count += 1
        if step%100 == 0 or step%args.period == 0:
            score = validate(net,val)
            if not np.isfinite(score):
                raise ValueError("Nonfinite validation error")
            if score < best:
                best = score
                winner={k:v.clone() for k,v in net.state_dict().items()}
            history.append(dict(step=step,horizon=horizon,mean_loss=avg/count,val_ade90_mm=score))
            avg,count=0.,0
            print(f"step {step} | horizon {horizon} | val ADE90 {score:.3f} mm | best {best:.3f}",flush=True)
            save(out/"latest.pt",dict(config=config,model=net.state_dict(),history=history,
                  optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),winner=winner))
            np.savez_compressed(out/"best.npz",**{k:v.numpy() for k,v in winner.items()})
            log=dict(config=config,history=history,best_step=min(history,key=lambda r:r["val_ade90_mm"])["step"])
            (out/"unroll.json").write_text(json.dumps(log,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("pretrained",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--period",type=int,default=500)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.period < 1:
        parser.error("period must be positive")
    refine(args)
