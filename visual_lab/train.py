"""V5 contact supervision. Validate on free rollouts, never on held-out worlds."""
import argparse
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from world_lab.train import save
from .dynamics import ContactGraph, edges, ballistic, forecast, DT


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def data(root,split):
    file=root/f"{split}.npz"
    if digest(file)!=json.loads((root/"manifest.json").read_text())["files"][file.name]["sha256"]:
        raise ValueError(f"Changed archive {file}")
    with np.load(file,allow_pickle=False) as f:
        return tuple(torch.from_numpy(np.ascontiguousarray(f[k])) for k in ("state","attrs","contact"))


def load_model(path):
    net=ContactGraph()
    with np.load(path,allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    return net.eval()


def export(net,file):
    np.savez_compressed(file,**{k:v.detach().numpy() for k,v in net.state_dict().items()})


def examples(states,attrs,contacts):
    s=states[:,:-1].flatten(0,1)
    nxt=states[:,1:].flatten(0,1)
    contact=contacts.flatten(0,1)
    a=attrs.repeat_interleave(contacts.shape[1],dim=0)
    b,i,j,n,ia,ib,x=edges(s,a)
    wall=j>=4
    residual=nxt-ballistic(s)
    # Match impulse labels to single interactions. Keep all cases in rollouts.
    da=residual[b,i]
    db=residual[b,j%4]
    velocity=da[:,2:4]
    hit_pair=contact[b,i,j%4]>.00005
    hit_wall=(velocity*n).sum(1)<-.005
    hit=torch.where(wall,hit_wall,hit_pair)
    ne=(contact>.00005).sum(2)
    isolated=(ne[b,i]==1)&(ne[b,j%4]==1)
    pair_balance=(velocity/ia[:,None]+db[:,2:4]/ib.clamp_min(1.)[:,None]).norm(dim=1)<.0005
    valid_pair=~hit | (isolated & pair_balance)
    valid_wall=(ne[b,i]==0)&(torch.minimum(x[:,1],x[:,2])<.16)
    good=torch.where(wall,valid_wall,valid_pair)
    # Targets are normalized by the reduced mass and expressed in local axes.
    local=-velocity*(1+ib/ia)[:,None]
    frac=(da[:,:2]*velocity).sum(-1)/(DT*velocity.square().sum(1)).clamp_min(1e-8)
    y=torch.stack((hit.float(),(local*n).sum(-1),
                   local[:,1]*n[:,0]-local[:,0]*n[:,1],da[:,5]/25,
                   torch.where(wall,0.,db[:,5]/25),frac.clamp(0,1)),1)
    valid=good & (~hit | (velocity.norm(dim=1)>.003))
    return torch.cat((x,y),1)[valid]


def objective(model,rows):
    x,y=rows[:,:25],rows[:,25:]
    z=model.edge(x)
    valid=y[:,0]
    reg=F.smooth_l1_loss(z[:,1:5],y[:,1:5],beta=.05,reduction="none").sum(1)
    reg=reg+(z[:,5].sigmoid()-y[:,5]).square()
    return (F.binary_cross_entropy_with_logits(z[:,0],valid)+
            (reg*valid).sum()/valid.sum().clamp_min(1))


def validate(model,validation):
    states,attrs,_=validation
    pred=forecast(model,states[:,0],attrs,60)
    return float((pred[:,1:,:,:2]-states[:,1:61,:,:2]).norm(dim=-1).mean()*1000)


def train(args):
    torch.manual_seed(631)
    torch.set_num_threads(1)
    out=args.out
    val=data(args.data,"val")
    states,attrs,contacts=data(args.data,"train")
    rows=torch.cat([examples(states[i:i+64],attrs[i:i+64],contacts[i:i+64])
                    for i in range(0,len(states),64)])
    config=dict(manifest=digest(args.data/"manifest.json"),seed=631,
                batch=192,parameters=sum(p.numel() for p in ContactGraph().parameters()),
                edges=len(rows),positive=int(rows[:,25].sum()),check_every=args.check_every)
    print(config,flush=True)
    net=ContactGraph()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    if args.resume:
        ck=torch.load(out/"latest.pt",map_location="cpu",weights_only=True)
        if ck["config"]!=config:
            raise ValueError("Resume mismatch")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        hist=ck["history"]
    else:
        out.mkdir(parents=True,exist_ok=False)
        hist=[]
    start=hist[-1]["step"] if hist else 0
    if args.steps<=start:
        raise ValueError("Specify a larger total step budget")
    avg,count=0.,0
    for step in range(start+1,args.steps+1):
        if step in (50001,90001):
            opt.param_groups[0]["lr"]*=.3
        batch=rows[torch.randint(len(rows),(config["batch"],))]
        loss=objective(net,batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        avg+=float(loss.detach())
        count+=1
        if step%args.check_every==0 or step==args.steps:
            metric=validate(net,val)
            if not np.isfinite([metric,avg]).all():
                raise ValueError("Nonfinite model")
            if not hist or metric<min(r["val_mm"] for r in hist):
                export(net,out/"best.npz")
            hist.append(dict(step=step,loss=avg/count,val_mm=metric))
            best=min(hist,key=lambda r:r["val_mm"])
            save(out/"latest.pt",dict(config=config,history=hist,model=net.state_dict(),
                                      opt=opt.state_dict(),rng=torch.get_rng_state()))
            (out/"history.json").write_text(json.dumps(dict(config=config,history=hist,best=best),
                                                        indent=2,allow_nan=False)+"\n")
            print(step,round(avg/count,4),"val60",round(metric,3),"best",best["step"],flush=True)
            net.train()
            avg,count=0.,0


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=120000)
    parser.add_argument("--check-every",type=int,default=5000)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if min(args.steps,args.check_every)<=0:
        parser.error("Positive training budgets required")
    train(args)
