"""Infer a categorical material belief from causal RGB-D motion, without labels at runtime."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from world_lab.train import save
from .train import data,digest,export
from .observer import visual_data
from .spec import FPS,MATERIALS,SHAPES,LIMIT
from .score import TICKS

LIBRARY=torch.tensor(MATERIALS,dtype=torch.float32)


def motion(xy):
    """No material vector, colour intensities, future positions or impulse labels."""
    b,t,n,_=xy.shape
    dtime=torch.diff(torch.as_tensor(TICKS[:t])).float()/FPS
    velocity=xy.diff(dim=1)/dtime[None,:,None,None]
    before=torch.cat((velocity[:,:1],velocity[:,:-1]),dim=1)
    change=velocity-before
    pos=xy[:,1:]
    distance=(pos[:,:,:,None]-pos[:,:,None]).norm(dim=-1)
    nearest=(distance+torch.eye(n)*10).argmin(-1)
    def neighbor(x):
        return x.gather(2,nearest[...,None].expand(-1,-1,-1,2))
    relative=neighbor(pos)-pos
    normal=F.normalize(relative,dim=-1)
    proj=lambda x:(x*normal).sum(-1)
    speed=lambda x:x.norm(dim=-1)
    bound=torch.as_tensor(LIMIT,dtype=xy.dtype)-pos.abs()
    shape=torch.as_tensor(SHAPES,dtype=xy.dtype)
    f=[speed(velocity),speed(before),speed(change),proj(change),proj(velocity),proj(before),
       speed(neighbor(change)),proj(neighbor(change)),speed(neighbor(velocity)),speed(relative)*6,
       bound.amin(-1)*10,proj(neighbor(before)),speed(change+neighbor(change)),
       shape[:,0].expand(b,t-1,n), (shape[:,1]*25).expand(b,t-1,n),
       dtime[None,:,None].expand(b,t-1,n)*FPS/3]
    return torch.stack(f,-1).transpose(1,2).reshape(b*n,t-1,-1)


class Belief(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.GRU(16,32,batch_first=True)
        self.readout=nn.Linear(32,3)

    def forward(self,x):
        return self.readout(self.rnn(x)[0])

    def properties(self,xy):
        """Output after each new observation. The GRU is unidirectional."""
        b,t,n,_=xy.shape
        probs=self(motion(xy)).softmax(-1).view(b,n,t-1,3).transpose(1,2)
        shapes=torch.as_tensor(SHAPES,dtype=xy.dtype).expand(b,t-1,-1,-1)
        return torch.cat((shapes,probs@LIBRARY),-1),probs


def load_belief(file):
    net=Belief()
    with np.load(file,allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


def labels(attrs):
    return (attrs[...,None,3:]-LIBRARY).abs().sum(-1).argmin(-1)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(661)
    s,a,_=data(args.data,"train")
    v,*_=visual_data(args.data,args.tracks,"train")
    val,_,av,_=visual_data(args.data,args.tracks,"val")
    xy=s[:,TICKS,:,:2].clone()
    xy+=torch.randn_like(xy)*.00025
    xy[:len(v)]=v[:,TICKS,:,:2]
    xt,yt=motion(xy),labels(a).flatten()
    xv,yv=motion(val[:,TICKS,:,:2]),labels(av).flatten()
    net=Belief()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    config=dict(seed=661,steps=args.steps,manifest=digest(args.data/"manifest.json"),
                tracks=digest(args.tracks/"train_tracks.npz"))
    hist=[]
    if args.resume:
        old=torch.load(args.out/"latest.pt",weights_only=True,map_location="cpu")
        if old["config"]!=config:
            raise ValueError("Resume mismatch")
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        torch.set_rng_state(old["rng"])
        hist=old["history"]
    else:
        args.out.mkdir(parents=True,exist_ok=False)
    for step in range(1+(hist[-1]["step"] if hist else 0),args.steps+1):
        idx=torch.randint(len(xt),(96,))
        out=net(xt[idx])[:,2:]
        loss=F.cross_entropy(out.transpose(1,2),yt[idx,None].expand(-1,out.shape[1]))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%250==0 or step==args.steps:
            with torch.no_grad():
                logits=net(xv)[:,2:]
                ce=float(F.cross_entropy(logits.transpose(1,2),yv[:,None].expand(-1,logits.size(1))))
                acc=float((logits[:,-1].argmax(-1)==yv).float().mean())
            if not hist or ce<min(r["val_ce"] for r in hist):
                export(net,args.out/"material.npz")
            hist.append(dict(step=step,val_ce=ce,final_accuracy=acc))
            log=dict(config=config,history=hist,best=min(hist,key=lambda r:r["val_ce"]))
            print(step,round(ce,4),round(acc,3),flush=True)
            save(args.out/"latest.pt",dict(config=config,history=hist,model=net.state_dict(),
                                         opt=opt.state_dict(),rng=torch.get_rng_state()))
            (args.out/"material.json").write_text(json.dumps(log,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","tracks","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--resume",action="store_true")
    train(p.parse_args())
