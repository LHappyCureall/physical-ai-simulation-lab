"""Train a recurrent spatial predictor on 36-second windows and contact-driven actions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from object_lab.train import collate, World
from pose_lab.fit import init, optimize, write
from pose_lab.representation import ORIGIN
from unified_lab.shapes import catalog, offsets
from constrained_lab.train import rotation
from .model import load, tiles, FREE, TOOL, SPEED, advance


def warm(base,device):
    network = World()
    network.readout[2] = nn.Linear(48,20)
    parent = load(base/'constrained/model/weights.npz')
    network.load_state_dict({k:torch.from_numpy(v) for k,v in parent.items() if k!='gain'})
    original = network.readout[2]
    network.readout[2] = nn.Linear(48,26)
    with torch.no_grad():
        network.readout[2].weight.mul_(.03)
        network.readout[2].bias.zero_()
        network.readout[2].weight[:20].copy_(original.weight)
        network.readout[2].bias[:20].copy_(original.bias)
    for block in (network.free_id,network.arm_id,network.sense):
        block.requires_grad_(False)
    return network.to(device)


def train(src,base,out,steps=10000,device='cuda',impulse=True):
    init(device,21022)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.23)
    net = warm(base,device)
    def tensor(x):
        return torch.as_tensor(x,device=device,dtype=torch.float32)
    layouts = [offsets(a) for a in catalog()]
    tile_bank = tensor(tiles(layouts))
    counts = tensor([len(a) for a in layouts])
    def prepare(key):
        hand = key.startswith('arm')
        d = collate(base/'objects/training' if hand else src,[key],device)
        d['prior'] = tensor(load(src/f'{key}_prior.npz')['state'])
        d['cells'] = tile_bank[d['ids'].long()]
        d['counts'] = counts[d['ids'].long()]
        d['z'] = (F.pad(net.arm_id(d['p'])[:,None],(0,0,0,2)) if hand else net.free_id(d['p']))
        return d
    free,arm,val,dev = map(prepare,('s21train','armtrain','s21val','armval'))
    scales = [tensor(FREE),tensor(TOOL)]
    origin = tensor(ORIGIN)
    speed = tensor(SPEED)
    physical = tensor([1.,1.,1.,12.,12.,12.])
    length = (360,10)
    size = (10,40)
    clocks = [torch.arange(n,device=device)[None] for n in length]

    def sample(d,hand,evaluation=False):
        t = length[hand]
        b = len(d['x']) if evaluation else size[hand]
        ids = torch.arange(b,device=device) if evaluation else torch.randint(len(d['x']),(b,),device=device)
        start = torch.zeros((b,1),device=device,dtype=torch.long)
        if not (hand or evaluation):
            start[b//2:] = torch.randint(t-15,(b-b//2,1),device=device)
        ts = (start+clocks[hand]).clamp(max=t-1)
        x = d['x'][ids,start[:,0]]
        z = d['z'][ids]
        if not evaluation:
            z = z*(torch.rand((b,1,1),device=device)>.10)
        ratio = scales[hand][:3]/scales[0][:3]
        main,log,edge,extra = net(x,d['g'][ids],d['a'][ids],z,d['u'][ids[:,None],ts],
                                  d['edges'][ids],ratio,hand,features=True)
        if evaluation:
            picks = clocks[hand].expand(b,-1) if not hand else clocks[hand][:,-1:].expand(b,1)
        elif hand:
            picks = torch.cat((torch.randint(t-1,(b,2),device=device),clocks[hand][:,-1:].expand(b,1)),1)
        else:
            # Extra weight on the first 200 ms plus a random collision bin for every trajectory.
            events = d['hit'][ids[:,None],ts].any((-1,-2))&(start+clocks[0]<t)
            hot = (events.float()*torch.rand((b,t),device=device)).argmax(1,keepdim=True)
            picks = torch.cat((clocks[0][:,:2].expand(b,2),hot,
                                (torch.rand((b,10),device=device)*(t-start)).long()),1)
        row = torch.arange(b,device=device)[:,None]
        idx = ids[:,None]
        at = picks+start
        main,log,e = main[row,picks],log[row,picks],extra[row,picks]
        delta = main[:,:,None] if evaluation else torch.stack((main,main+e[...,:6],main+e[...,6:12]),2)
        delta = delta*scales[hand]
        unit = scales[0][:3]
        p = x[:,None,None,:,:3]*unit+origin+delta[...,:3]
        R = rotation(delta[...,3:])@d['r'][idx,start][:,:,None]
        twist = torch.tanh(e[...,13:19])*speed
        mass = .225+.105*z[...,0].clamp(-1,1)
        mu = .32+.24*z[...,1].clamp(-1,1)
        P,Q,v,omega,_ = advance(p,R,twist[:,:,None].expand(*p.shape[:-1],6),
                            d['cells'][ids,None,None],d['counts'][ids,None,None],
                            mass[:,None,None],mu[:,None,None],arena=not hand,impulse=impulse)
        state = d['x'][idx,at+1]
        target = state[...,:3]*unit+origin
        diff = P-target[:,:,None]
        truth = d['r'][idx,at+1][:,:,None]
        tr = (Q*truth).sum((-1,-2))
        if evaluation:
            mm = torch.linalg.vector_norm(diff[:,:,0],dim=-1)*1000.
            deg = torch.rad2deg(torch.acos(((tr[:,:,0]-1)*.5).clamp(-1.,1.)))
            return mm,deg
        prior = d['prior'][idx,at]
        prior_r = prior[...,3:9].reshape(*prior.shape[:-1],2,3)
        def robust(a):
            return (a.square()+1.e-4).sqrt().mean(-1)
        pre = robust((p[:,:,0]-prior[...,:3]*unit-origin)/scales[hand][:3])
        pre = pre+.25*robust((R[:,:,0,:,:2,:]-prior_r).flatten(-2))
        incoming = robust((twist-prior[...,9:]*physical)/speed)
        outgoing = torch.cat((v[:,:,0],omega[:,:,0]),-1)
        post = robust((outgoing-state[...,9:]*physical)/speed)
        pos = robust(diff/scales[hand][:3])
        angle = ((3-tr).clamp(min=0.)+.0025).sqrt()
        branch = pos+(.32 if hand else .51)*angle
        loss = branch[:,:,0]+.25*branch.min(2).values+.05*branch.mean(2)
        loss = loss+.16*pre+.22*incoming+.14*post
        xy = (diff[:,:,0,:,:2].detach()/scales[hand][0]).square().sum(-1)
        loss = loss+.005*((xy+.0001)*torch.exp(-2*log)+2*log)
        hit = d['hit'][idx,ts].float()
        ce = F.binary_cross_entropy_with_logits(edge,hit,reduction='none')
        contact = (ce*(1+19*hit)*d['edges'][ids,None]*(start+clocks[hand]<t)[...,None,None]).mean()
        return loss.mean()+.06*contact+(loss[:,-1,0].mean() if hand else 0.)

    def loss():
        return sample(free,False)+.65*sample(arm,True)
    def validate():
        mm,deg = sample(val,False,True)
        tip,yaw = sample(dev,True,True)
        tip,yaw = tip[:,-1,0].mean(),yaw[:,-1,0].mean()
        score = mm.mean()+1.5*deg.mean()+3.*tip+1.5*yaw
        return dict(xyz_mm=mm.mean().item(),deg=deg.mean().item(),target_mm=tip.item(),
                    target_deg=yaw.item(),score=score.item())
    meta = dict(parent='constrained',seed=21022,impulse=impulse,frames=360,free_batch=10,
                push_batch=40,selection='mm + 1.5 deg + 3 endpoint mm + 1.5 endpoint deg')
    optimize(out,net,loss,validate,meta,device,steps,.00027)
    from .validation import validate_model
    w = load(out/'weights.npz')
    result = validate_model(src,base,w,impulse)
    w['gain'] = np.array(result['gain'],'f')
    np.savez_compressed(out/'weights.npz',**w)
    write(out/'validation.json',result)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--no-impulse',action='store_true')
    a = p.parse_args()
    if a.steps<100:
        p.error('Expect at least 100 updates')
    train(a.src,a.base,a.out,a.steps,a.device,not a.no_impulse)
