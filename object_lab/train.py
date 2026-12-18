"""Joint latent identification, action response, graph dynamics and heteroscedastic error."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pose_lab.fit import init, optimize, write
from unified_lab.train import trace_loss
from .model import FREE, TOOL, WIDTH, identify, run


def block(x,h,y):
    return nn.Sequential(nn.Linear(x,h),nn.SiLU(),nn.Linear(h,y))


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.free_id = block(8,48,8)
        self.arm_id = block(49,96,8)
        self.sense = block(47,96,4)
        self.start = nn.Sequential(*block(63,96,72),nn.Tanh())
        self.rnn = nn.GRU(66,72,batch_first=True)
        self.head = block(72,64,20)
        self.receiver = nn.Linear(20,16)
        self.sender = nn.Linear(20,16)
        self.relative = nn.Linear(6,16)
        self.edge = nn.Linear(16,9)
        self.readout = block(28,48,7)

    def forward(self,x,g,a,z,u,mask,ratio,hand,features=False):
        b,t,n = u.shape[:3]
        ctx = torch.cat((x,g,a,z,x.new_full((b,n,1),float(hand))),-1).reshape(b*n,-1)
        inp = torch.cat((ctx[:,None].expand(-1,t,-1),u.transpose(1,2).reshape(b*n,t,3)),-1)
        h = self.head(self.rnn(inp,self.start(ctx)[None])[0]).reshape(b,n,t,-1).transpose(1,2)
        pos = x[:,None,:,:3]+h[...,:3]*ratio
        rel = pos[:,:,None,:,:]-pos[:,:,:,None,:]
        e = (self.receiver(h)[:,:,:,None]+self.sender(h)[:,:,None]+
             self.relative(torch.cat((rel,rel.square()),-1)))
        e = self.edge(F.silu(e))
        logit = e[...,0]
        msg = ((torch.sigmoid(logit)*mask[:,None])[...,None]*e[...,1:]).sum(-2)
        out = self.readout(torch.cat((h,msg),-1))
        result = out[...,:6]+h[...,:6],out[...,6].clamp(-5,2),logit
        return (*result,out[...,7:]) if features else result


def read(src,key):
    with np.load(src/f'{key}.npz') as z:
        return {k:z[k] for k in z.files}


def collate(src,keys,device):
    rows = []
    for key in keys:
        d = read(src,key)
        b,n = d['g'].shape[:2]
        d['valid'] = np.ones((b,n),'f')
        if len(keys)>1:
            for k,v in d.items():
                axis = dict(x=[2],u=[2],hit=[2,3],valid=[1],ids=[1]).get(k,[1])
                d[k] = np.pad(v,[(0,4-n if i in axis else 0) for i in range(v.ndim)])
        rows.append(d)
    d = {k:torch.as_tensor(np.concatenate([row[k] for row in rows]),device=device) for k in rows[0]}
    m = d['valid']
    d['edges'] = m[:,:,None]*m[:,None,:]*(1-torch.eye(m.shape[1],device=device))
    x = d['x']
    r = x[...,3:9].reshape(*x.shape[:-1],2,3)
    d['r'] = torch.cat((r,torch.linalg.cross(r[...,0,:],r[...,1,:])[...,None,:]),-2)
    return d


def train(src,out,device='cuda',steps=36000):
    init(device,17018)
    data = collate(src,['train2','train3','train4'],device)
    val = collate(src,['val3'],device)
    arm,dev = (collate(src,[key],device) for key in ('armtrain','armval'))
    model = World().to(device)
    batch,pushes = 24,96
    frames = data['u'].shape[1]
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float,device=device)
    clocks = [torch.arange(t,device=device)[None] for t in (frames,10)]
    ratios = [tensor(scale[:3]/FREE[:3]) for scale in (FREE,TOOL)]
    angles = [tensor(scale[3:]) for scale in (FREE,TOOL)]
    width = tensor(WIDTH)
    norms = tensor([220.,220.,100.])
    pos_weight = tensor(20.)

    def sample(d,b,hand,validate=False):
        clock = clocks[hand]
        t = clock.shape[1]
        ids = torch.arange(b,device=device) if validate else torch.randint(len(d['x']),(b,),device=device)
        start = torch.zeros((b,1),device=device,dtype=torch.long)
        if not hand and not validate:
            start[b//2:] = torch.randint(t-6,(b-b//2,1),device=device)
        tm = start+clock
        valid = (tm<t)[...,None]*d['valid'][ids,None]
        tm = tm.clamp(max=t-1)
        x = d['x'][ids,start[:,0]]
        p = d['p'][ids]
        y = d['y'][ids]
        if hand:
            est = model.arm_id(p)
            z = F.pad(est[:,None],(0,0,0,2))
            prop = (est[:,:2]-y[:,0]).square().mean()
            expected = model.sense(torch.cat((p[:,:-4],y[:,0]),-1))
            sense = (expected-p[:,-4:]).square().mean()
        else:
            z = model.free_id(p)
            prop = ((z[...,:2]-y).square().mean(-1)*d['valid'][ids]).mean()
            sense = 0.
        measured = z[:,:,:2]
        if not validate:
            z = z*(torch.rand((b,1,1),device=device)>.20)
        mask = d['edges'][ids]
        delta,log,logit = model(x,d['g'][ids],d['a'][ids],z,d['u'][ids[:,None],tm],mask,ratios[hand],hand)
        diff = d['x'][ids[:,None],tm+1,:,:3]-x[:,None,:,:3]
        err = delta[...,:3]-diff/ratios[hand]
        rel = d['r'][ids[:,None],tm+1]@d['r'][ids,start[:,0]][:,None].transpose(-1,-2)
        rot = trace_loss(delta[...,3:]*angles[hand],rel)
        if validate:
            distance = torch.linalg.vector_norm(err*ratios[hand]*norms,dim=-1)
            theta = torch.rad2deg(torch.acos((1.-.5*rot).clamp(-1.,1.)))
            mae = ((measured-y)*width).abs()
            return distance,theta,(mae[:,0] if hand else mae).reshape(-1,2).mean(0)
        edge = F.binary_cross_entropy_with_logits(logit,d['hit'][ids[:,None],tm].float(),
                                                  pos_weight=pos_weight,reduction='none')
        contact = (edge*mask[:,None]*valid[...,None]).mean()
        linear = (err.square()+.0001).sqrt().mean(-1)
        angular = (rot+.0025).sqrt()+.01*delta[...,3:].square().sum(-1)
        # Error head fits E[dx^2+dy^2], in units of the stream's X scale.
        sq = (err.detach()*ratios[hand])[...,:2].square().sum(-1)/ratios[hand][0].square()
        nll = (sq+.0001)*torch.exp(-2*log)+2*log
        penalty = linear+.18*angular+.008*nll
        if hand:
            loss = penalty.mean()+penalty[:,-1,0].mean()+linear[:,-1,0].mean()
        else:
            w = valid*(1+6*torch.exp(-clock[...,None]/7))
            loss = (penalty*w).sum()/w.sum()
        return loss+.08*contact+.45*prop+.55*sense

    def loss():
        return sample(data,batch,False)+.62*sample(arm,pushes,True)

    def validate():
        pos,rot,properties = sample(val,len(val['x']),False,True)
        tip,_,a = sample(dev,len(dev['x']),True,True)
        endpoint = tip[:,-1,0].mean()
        score = pos.mean()+.6*rot.mean()+4*endpoint+100*properties.sum()+60*a.sum()
        return dict(xyz_mm=pos.mean().item(),angle_deg=rot.mean().item(),target_mm=endpoint.item(),
                    mass=properties[0].item(),friction=properties[1].item(),
                    hand_mass=a[0].item(),hand_friction=a[1].item(),score=score.item())

    meta = dict(seed=17018,free_batch=batch,push_batch=pushes,frames=frames,free_worlds=len(data['x']),
                stroke_worlds=len(arm['x']),selection='mm + 0.6 deg + 4 endpoint mm + 100 free MAEs + 60 arm MAEs')
    optimize(out,model,loss,validate,meta,device,steps,.0013)
    calibrate(src,out)


def calibrate(src,out):
    w = read(out,'weights')
    gain = []
    summary = {}
    for hand,key in enumerate(('val3','armval')):
        d = read(src,key)
        x = d['x']
        z = identify(d['p'],w,x.shape[2])
        delta,log,_ = run(x[:,0],d['g'],d['a'],z,d['u'],w,hand)
        scale = TOOL if hand else FREE
        err = (delta[...,:2]*scale[:2]-(x[:,1:,:,:2]-x[:,:1,:,:2])*FREE[:2])
        sigma = np.exp(log)*scale[0]
        if hand:
            err,sigma = err[:,-1,0],sigma[:,-1,0]
        amp = np.sqrt((err**2).sum(-1).mean()/(sigma**2).mean())
        gain.append(float(amp))
        summary[key] = dict(multiplier=float(amp),predicted_mm=float(np.sqrt((sigma**2).mean())*1000),
                            observed_mm=float(np.sqrt((err**2).sum(-1).mean())*1000))
    w['gain'] = np.array(gain,'f')
    np.savez_compressed(out/'weights.npz',**w)
    write(out/'calibration.json',summary)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('src',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    cli.add_argument('--steps',type=int,default=36000)
    args = cli.parse_args()
    if args.steps<100:
        cli.error('Need at least 100 updates')
    train(args.src,args.out,args.device,args.steps)
