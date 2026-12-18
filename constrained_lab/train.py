"""Continue the graph GRU through an unrolled contact solve and a three-branch pose loss."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from pose_lab.fit import init, optimize, write
from pose_lab.representation import ORIGIN
from object_lab.train import World, collate
from object_lab.model import identify, FREE, TOOL
from unified_lab.shapes import catalog, offsets
from .contact import solve
from .model import tiles, load, components


def rotation(v):
    theta = (v.square().sum(-1,keepdim=True)+1.e-10).sqrt()
    x,y,z = (v*(torch.sin(theta*.5)/theta)).unbind(-1)
    w = torch.cos(theta[...,0]*.5)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(*v.shape[:-1],3,3)


def warm(base,device):
    m = World()
    w = load(base/'model/weights.npz')
    m.load_state_dict({k:torch.from_numpy(v) for k,v in w.items() if k!='gain'})
    old = m.readout[2]
    m.readout[2] = nn.Linear(48,20)
    with torch.no_grad():
        m.readout[2].weight.mul_(.08)
        m.readout[2].bias.zero_()
        m.readout[2].weight[:7].copy_(old.weight)
        m.readout[2].bias[:7].copy_(old.bias)
    for encoder in (m.free_id,m.arm_id,m.sense):
        encoder.requires_grad_(False)
    return m.to(device)


def train(src,base,out,device='cuda',steps=12000,physics=True):
    init(device,19020)
    m = warm(base,device)
    def ten(a):
        return torch.as_tensor(a,device=device,dtype=torch.float32)
    tile_bank = ten(tiles([offsets(a) for a in catalog()]))
    def prepare(path,key,hand):
        d = collate(path,[key],device)
        d['tiles'] = tile_bank[d['ids'].long()]
        d['z'] = (F.pad(m.arm_id(d['p'])[:,None],(0,0,0,2)) if hand else m.free_id(d['p']))
        return d
    free,arm = prepare(src,'c19train',False),prepare(base/'training','armtrain',True)
    valid,paddle = prepare(src,'c19val',False),prepare(base/'training','armval',True)
    scales = [ten(FREE),ten(TOOL)]
    origin = ten(ORIGIN)
    frames = [240,10]
    sizes = [12,48]
    clocks = [torch.arange(n,device=device)[None] for n in frames]
    def sample(d,hand,evaluate=False):
        t = frames[hand]
        b = len(d['x']) if evaluate else sizes[hand]
        ids = torch.arange(b,device=device) if evaluate else torch.randint(len(d['x']),(b,),device=device)
        start = torch.zeros((b,1),device=device,dtype=torch.long)
        if not (hand or evaluate):
            start[b//2:] = torch.randint(t-12,(b-b//2,1),device=device)
        ts = (start+clocks[hand]).clamp(max=t-1)
        x = d['x'][ids,start[:,0]]
        z = d['z'][ids]
        if not evaluate:
            z = z*(torch.rand((b,1,1),device=device)>.12)
        ratio = scales[hand][:3]/scales[0][:3]
        primary,log,edge,extra = m(x,d['g'][ids],d['a'][ids],z,d['u'][ids[:,None],ts],
                                  d['edges'][ids],ratio,hand,features=True)
        if evaluate:
            pick = clocks[hand].expand(b,-1)
        elif hand:
            pick = torch.cat((torch.randint(t-1,(b,2),device=device),clocks[hand][:,-1:].expand(b,1)),1)
        else:
            # Stratify supervision over a full unroll, oversampling camera refresh horizons.
            pick = torch.cat((clocks[hand][:,:3].expand(b,3),
                              (torch.rand((b,12),device=device)*(t-start)).long()),1)
        row = torch.arange(b,device=device)[:,None]
        idx = ids[:,None]
        times = pick+start
        primary,log,extra = primary[row,pick],log[row,pick],extra[row,pick]
        if evaluate:
            delta = primary[:,:,None]
        else:
            delta = torch.stack((primary,primary+extra[...,:6],primary+extra[...,6:12]),2)
        delta = delta*scales[hand]
        s = scales[0][:3]
        p = x[:,None,None,:,:3]*s+origin+delta[...,:3]
        target = d['x'][idx,times+1,:,:3]*s+origin
        r = rotation(delta[...,3:])@d['r'][idx,start][:,:,None]
        truth = d['r'][idx,times+1][:,:,None]
        k = .5+torch.sigmoid(extra[...,12])
        mass = .225+.105*z[...,0].clamp(-1.,1.)
        if physics:
            pred = solve(p,r,d['tiles'][ids,None,None],mass[:,None,None],
                         d['valid'][ids,None,None],k[:,:,None],arena=not hand)
        else:
            pred = p
        err = pred-target[:,:,None]
        tr = (r*truth).sum((-1,-2))
        if evaluate:
            mm = torch.linalg.vector_norm(err[:,:,0],dim=-1)*1000
            angle = torch.rad2deg(torch.acos(((tr[:,:,0]-1.)*.5).clamp(-1.,1.)))
            return mm,angle
        translation = ((err/scales[hand][:3]).square()+.0001).sqrt().mean(-1)
        angular = ((3-tr).clamp(min=0.)+.0025).sqrt()
        penalty = translation+(.17 if hand else .29)*angular
        # The central branch is always deployed. Auxiliary branches compete for residual modes.
        loss = penalty[:,:,0]+.32*penalty.min(2).values+.04*penalty.mean(2)
        raw = (p-target[:,:,None])/scales[hand][:3]
        loss = loss+.14*(raw.square()+.0001).sqrt().mean((-1,-3))
        if physics:
            loss = loss+.15*((pred-p)/scales[hand][:3]).abs().mean((-1,-3))
        xy = (err[:,:,0,:,:2].detach()/scales[hand][0]).square().sum(-1)
        loss = loss+.006*((xy+.0001)*torch.exp(-2*log)+2*log)
        hit = d['hit'][idx,ts].float()
        contact = F.binary_cross_entropy_with_logits(edge,hit,reduction='none')
        contact = (contact*(1+19*hit)*d['edges'][ids,None]*(start+clocks[hand]<t)[...,None,None]).mean()
        return loss.mean()+.055*contact+(loss[:,-1,0].mean() if hand else 0.)

    def loss():
        return sample(free,False)+.70*sample(arm,True)
    def validate():
        p,r = sample(valid,False,True)
        tip = sample(paddle,True,True)[0][:,-1,0]
        score = p.mean()+.8*r.mean()+4*tip.mean()
        return dict(xyz_mm=p.mean().item(),deg=r.mean().item(),target_mm=tip.mean().item(),score=score.item())
    meta = dict(seed=19020,free_batch=12,stroke_batch=48,frames=240,physics=physics,
                parent='objects',selection='mean mm + 0.8 degrees + 4 endpoint mm')
    optimize(out,m,loss,validate,meta,device,steps,.00032)
    calibrate(src,base,out,physics)


def calibrate(src,base,out,physics):
    from .audit_model import validation
    w = load(out/'weights.npz')
    result = validation(src,base,w,physics)
    w['gain'] = np.array(result['gain'],'f')
    np.savez_compressed(out/'weights.npz',**w)
    write(out/'validation.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=12000)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--no-contact',action='store_true')
    a = p.parse_args()
    if a.steps<100:
        p.error('At least 100 updates')
    train(a.src,a.base,a.out,a.device,a.steps,not a.no_contact)
