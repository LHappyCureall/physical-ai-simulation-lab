"""Causal RGB-D state encoder. Input includes the four known asset descriptors.

Velocity measurements for the discs exclude yaw. Their spin is latent and can
only be estimated from translations, proximity and the known asset properties.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .spec import FPS, LIMIT
from .train import data, digest, export
from .score import TICKS
from world_lab.train import save


def visual_data(folder,tracks,split):
    with np.load(tracks/f"{split}_tracks.npz") as d:
        if d["source"].item()!=digest(folder/f"{split}.npz"):
            raise ValueError("Tracker and physics source hashes differ")
        np.testing.assert_array_equal(d["ticks"],TICKS)
        v=torch.from_numpy(d["vision"])
    s,a,c=data(folder,split)
    return v,s[:len(v)],a[:len(v)],c[:len(v)]


def features(history,attrs,times):
    """Four past/current detections. No true poses or simulator velocities."""
    if not torch.isfinite(history).all() or (history[...,3]<=0).any():
        raise ValueError("Incomplete history. Skip this correction or acquire a complete initialization.")
    xy=history[...,:2]
    scale=FPS/torch.diff(times.float(),dim=1)
    v=xy.diff(dim=1)*scale[:,:,None,None]
    # The square repeats every pi/2, the rectangle every pi.
    mult=torch.where(attrs[...,1]==attrs[...,2],4.,2.)
    phase=history[...,2]*mult[:,None]
    delta=phase.diff(dim=1)
    spin=torch.atan2(delta.sin(),delta.cos())*scale[:,:,None]/mult[:,None]
    # Relative positions of the closest visible neighbour at each sample.
    d=xy[:,:,None,:,:]-xy[:,:,:,None,:]
    distance=d.norm(dim=-1)+10*torch.eye(4)
    other=distance.argmin(-1)
    rel=d.gather(3,other[...,None,None].expand(-1,-1,-1,1,2)).squeeze(3)
    def flat(x):
        return x.transpose(1,2).flatten(2)
    x=torch.cat((flat(v),flat(spin/25),flat(rel*6),flat(history[...,3]-.95),
                 xy[:,-1]*4, (torch.tensor(LIMIT,dtype=xy.dtype)-xy[:,-1].abs())*5,
                 phase[:,-1].cos()[...,None],phase[:,-1].sin()[...,None],
                 scale[:,None].expand(-1,4,-1)/FPS,
                 attrs*attrs.new_tensor([1.,25.,25.,4.,2.,1.])),2)
    direct=torch.cat((v[:,-1],spin[:,-1,:,None]/25),2)
    return x,direct


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,3))

    def forward(self,history,attrs,times):
        x,direct=features(history,attrs,times)
        # Attenuate image-to-twist residuals using the validation grid in unroll.py.
        twist=direct+.25*self.residual(x)
        return torch.cat((history[:,-1,:,:2],twist[...,:2].clamp(-1.6,1.6),
                          history[:,-1,:,2:3],(25*twist[...,2:3]).clamp(-40,40)),2)


def load_observer(path):
    net=Observer()
    with np.load(path,allow_pickle=False) as w:
        net.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
    return net.eval()


def windows(v,s,a,_):
    ticks=torch.as_tensor(TICKS).unfold(0,4,1)
    times=ticks.repeat(len(v),1)
    h=v[:,ticks].flatten(0,1)
    target=s[:,ticks[:,-1]].flatten(0,1)
    props=a.repeat_interleave(len(ticks),0)
    x,direct=features(h,props,times)
    label=torch.cat((target[...,2:4],target[...,5:6]/25),2)
    return x.flatten(0,1),direct.flatten(0,1),label.flatten(0,1)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(641)
    xt,base,yt=windows(*visual_data(args.data,args.tracks,"train"))
    xv,direct,yv=windows(*visual_data(args.data,args.tracks,"val"))
    net=Observer()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    out=args.out
    config=dict(seed=641,windows=len(xt),steps=args.steps,
                train=digest(args.tracks/"train_tracks.npz"),val=digest(args.tracks/"val_tracks.npz"),
                direct_val_mps=float((direct[:,:2]-yv[:,:2]).norm(dim=1).mean()))
    hist=[]
    if args.resume:
        ck=torch.load(out/"latest.pt",weights_only=True,map_location="cpu")
        if ck["config"]!=config:
            raise ValueError("Resume mismatch")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        hist=ck["history"]
    else:
        out.mkdir(parents=True,exist_ok=False)
    for step in range(1+(hist[-1]["step"] if hist else 0),args.steps+1):
        if step in (8001,16001):
            opt.param_groups[0]["lr"]*=.3
        idx=torch.randint(len(xt),(192,))
        pred=base[idx]+net.residual(xt[idx])
        loss=F.smooth_l1_loss(pred,yt[idx],beta=.025)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%500==0 or step==args.steps:
            with torch.no_grad():
                error=direct+net.residual(xv)-yv
                metric=float(error[:,:2].norm(dim=1).mean())
            if not hist or metric<min(h["val_mps"] for h in hist):
                export(net,out/"observer.npz")
            hist.append(dict(step=step,val_mps=metric,spin_mae=float(error[:,2].abs().mean()*25)))
            best=min(hist,key=lambda r:r["val_mps"])
            print(step,round(metric,5),"best",best["step"],flush=True)
            save(out/"latest.pt",dict(net=net.state_dict(),opt=opt.state_dict(),config=config,
                                      history=hist,rng=torch.get_rng_state()))
            (out/"observer.json").write_text(json.dumps(dict(config=config,history=hist,best=best),
                                                        indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","tracks","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--steps",type=int,default=20000)
    p.add_argument("--resume",action="store_true")
    train(p.parse_args())
