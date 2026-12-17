"""Train through collision sequences with simulated and causal RGB-D starts."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
from world_lab.train import save
from .dynamics import forecast
from .observer import load_observer, visual_data, windows
from .train import load_model,data,digest,export
from .score import TICKS,event_masks


@torch.no_grad()
def encoding(obs,vision):
    v,s,a,c=vision
    ticks=torch.as_tensor(TICKS).unfold(0,4,1)
    h=v[:,ticks].flatten(0,1)
    props=a.repeat_interleave(len(ticks),0)
    return obs(h,props,ticks.repeat(len(v),1)).view(len(v),len(ticks),4,6)


@torch.no_grad()
def calibration(obs,vision):
    x,base,target=windows(*vision)
    residual=obs.residual(x)
    grid={}
    for alpha in (0.,.1,.25,.5,.75,1.):
        err=base+alpha*residual-target
        grid[str(alpha)]=dict(speed_mae=float(err[:,:2].norm(dim=1).mean()),
                              spin_mae=float(err[:,2].abs().mean()*25))
    return grid


@torch.no_grad()
def validation(model,initial,validation):
    _,s,a,c=validation
    path=forecast(model,initial,a,117)
    error=1000*(path[:,1:,:,:2]-s[:,4:,:,:2]).norm(dim=-1).mean(2)
    mask=torch.from_numpy(event_masks(c.numpy())[2][:,4:])
    ade=float(error.mean())
    chain=float(((error*mask).sum(1)/mask.sum(1).clamp_min(1))[mask.any(1)].mean())
    return dict(ade_mm=ade,chain_mm=chain,criterion=.5*(ade+chain))


def segment(net,s,a,starts,events,horizon):
    # Half the starts are at, or just before, a training impact. The other
    # half use only the visual encoder in the rendered training subset.
    b,t=events[torch.randint(len(events),(16,))].T
    t=(t-torch.randint(0,min(5,horizon),(len(b),))).clamp(0,120-horizon)
    bi=torch.randint(len(starts),(16,))
    ti=torch.randint((120-horizon)//3,(16,))
    current=torch.cat((s[b,t],starts[bi,ti]))
    b,t=torch.cat((b,bi)),torch.cat((t,3+3*ti))
    total=0.
    for k in range(horizon):
        current=net(current,a[b])
        diff=current-s[b,t+k+1]
        dp=(diff[...,:2]/.01).square().sum(-1)
        dv=(diff[...,2:4]/.2).square().sum(-1)
        rot=(diff[...,5]/8).square()
        total=total+(dp.log1p()+.1*dv.log1p()+.025*rot.log1p()).mean()
    return total/horizon


def train(args):
    torch.manual_seed(651)
    torch.set_num_threads(1)
    start,vis,out=args.pretrained,args.encoder,args.out
    net=load_model(start/"best.npz")
    obs=load_observer(vis/"observer.npz")
    opt=torch.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.0001)
    s,a,c=data(args.data,"train")
    events=torch.nonzero(c.amax((2,3))>.001)
    starts=encoding(obs,visual_data(args.data,args.tracks,"train"))
    val=visual_data(args.data,args.tracks,"val")
    initial=encoding(obs,val)[:,0]
    config=dict(seed=651,period=args.period,horizons=[3,6,12,18,24],batch=32,
                manifest=digest(args.data/"manifest.json"),source=digest(start/"best.npz"),
                observer=digest(vis/"observer.npz"),validation_blends=calibration(obs,val))
    if args.resume:
        ck=torch.load(out/"latest.pt",weights_only=True,map_location="cpu")
        if ck["config"]!=config:
            raise ValueError("Resume mismatch")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        hist=ck["history"]
    else:
        out.mkdir(exist_ok=False,parents=True)
        hist=[dict(step=0,horizon=0,**validation(net,initial,val))]
        export(net,out/"tuned.npz")
        print("start",hist[0],flush=True)
    best=min(hist,key=lambda r:r["criterion"])
    avg=count=0
    for step in range(hist[-1]["step"]+1,5*args.period+1):
        net.train()
        h=config["horizons"][(step-1)//args.period]
        loss=segment(net,s,a,starts,events,h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        avg+=float(loss.detach())
        count+=1
        if step%100==0 or step%args.period==0:
            row=dict(step=step,horizon=h,loss=avg/count,**validation(net,initial,val))
            hist.append(row)
            if row["criterion"]<best["criterion"]:
                best=row
                export(net,out/"tuned.npz")
            print(step,h,"ADE",round(row["ade_mm"],2),"chain",round(row["chain_mm"],2),
                  "best",best["step"],flush=True)
            save(out/"latest.pt",dict(config=config,net=net.state_dict(),opt=opt.state_dict(),
                                      rng=torch.get_rng_state(),history=hist))
            (out/"unroll.json").write_text(json.dumps(dict(config=config,best=best,history=hist),
                                                       indent=2,allow_nan=False)+"\n")
            avg=count=0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","tracks","pretrained","encoder","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--period",type=int,default=400)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if args.period<1:
        parser.error("period must be positive")
    train(args)
