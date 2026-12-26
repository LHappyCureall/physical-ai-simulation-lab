"""V90. Recurrent contact features and phase-wise spin transfer above frozen V86."""
import numpy as np
import torch
from torch import nn

from recovery_lab import world as prior
from recovery_lab.world import apply, batch, describe, integrate, project, yaw
from stage_lab.contact import patch
from pathlib import Path

DIR = Path(__file__).resolve().parents[1]/'reference/relay/world'


def features(args,base,detail):
    """Summarize the facing target tiles at the predicted start of each stroke."""
    obs,u,guide,props,tiles,count = args
    signed,even,inertia,_ = describe(*args,base)
    n,t = u.shape[:2]
    k = tiles.shape[1]
    pose = torch.cat((obs[:,None,0],guide[:,:-1,0]),1)
    change = torch.cat((torch.zeros_like(base[:,:1,:2]),base[:,:-1,:2]),1)
    offset = u[...,:2]-pose[...,:2]-change
    angle = yaw(pose[...,3:])+torch.cat((torch.zeros_like(base[:,:1,6]),base[:,:-1,6]),1)
    move = (u[...,2:4]-u[...,:2]).reshape(-1,2)
    length = move.norm(dim=1).clamp_min(1.e-7)
    front = move/length[:,None]
    r,_,weights,_ = patch(tiles.repeat_interleave(t,0),count.repeat_interleave(t),angle.flatten(),
                        front,offset.reshape(-1,2),length,length.new_zeros(4))
    w = weights[:,:k]
    side = (r[:,:k,1]*front[:,0:1]-r[:,:k,0]*front[:,1:2])*32.
    face = (r[:,:k,:2]*front[:,None]).sum(-1)*15.
    odd = torch.stack(((w*side).sum(1),(w*side*face).sum(1),(w*side.pow(3)).sum(1)),-1)
    context = torch.stack((w.sum(1),(w*face).sum(1),(w*side.square()).sum(1)),-1)
    odd = torch.cat((signed,detail['tail']*1000.,odd.reshape(n,t,3)),-1)
    context = torch.cat((even,detail['score'][...,None],context.reshape(n,t,3)),-1)
    return odd.clamp(-3.,3.),context.clamp(-3.,3.),inertia,detail['inc'],detail['spin']


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = prior.World().requires_grad_(False)
        self.gru = nn.GRU(33,24,batch_first=True)
        self.readout = nn.Linear(24,28)
        self.register_buffer('gain',torch.tensor(.5))
        self.register_buffer('threshold',torch.tensor(.5))

    def evolve(self,base,signals,*,balance=True,event=True,history=True):
        odd,context,inertia,inc0,spin0 = signals
        # Each action and its lateral reflection share the recurrent cell.
        pair = torch.cat((torch.cat((odd,context),-1),torch.cat((-odd,context),-1)),0)
        inp = pair if history else pair.reshape(-1,1,pair.shape[-1])
        hidden,_ = self.gru(inp)
        a,b = self.readout(hidden.reshape(*pair.shape[:2],-1)).chunk(2)
        signed = ((a-b)*.5).tanh()
        shared = (a+b)*.5
        shape = (*base.shape[:2],3,3)
        peak = base[...,9]+.0004*signed[...,0]
        # Dampen noisy increments separately for three post-peak intervals.
        retain = torch.sigmoid(shared[...,10:13])
        raw = retain[...,None]*inc0+.00060*signed[...,1:10].reshape(shape)
        # Estimate a distinct reversal score at 25, 50 and 100 ms.
        logits = shared[...,22:25]+.4*context[...,13:14]
        gates = torch.sigmoid(5.*(logits-self.threshold)) if event else logits*0.
        raw_tail = peak[...,None]+raw[...,0].cumsum(-1)
        opposite = -.00020*torch.tanh(peak/.00012)
        transfer = gates*(opposite[...,None]-raw_tail)
        changes = torch.diff(transfer,dim=-1,prepend=torch.zeros_like(transfer[...,:1]))
        # Internal exchange shifts the rest by the opposite angular impulse.
        raw = raw+torch.stack((changes,-changes,changes*0.),-1)
        metric = shared[...,13:22].clamp(-2.,2.).reshape(shape)
        increments = project(raw,metric) if balance else raw
        tail,area = integrate(peak,increments[...,0])
        spin = (area/inertia).clamp(-2.5,2.5)
        residual = (.21*signed[...,25]+.05*gates.mean(-1)*signed[...,26]+
                    .045*(spin-spin0).clamp(-1.,1.)-.025*torch.sigmoid(shared[...,27])*odd[...,0])
        angle = (base[...,6]+self.gain*residual).clamp(-.54,.54)
        half = .5*(yaw(base[...,2:6])+angle-base[...,6])
        q = torch.stack((half*0.,half*0.,half.sin(),half.cos()),-1)
        pred = torch.cat((base[...,:2],q,angle[...,None],base[...,7:9],peak[...,None]),-1)
        return pred,dict(inc=increments,tail=tail,spin=spin,raw=raw,score=logits[...,2],
                         gate=gates,phase_logits=logits)

    def forward(self,obs,u,guide,props,tiles,count,*,details=False):
        args = obs,u,guide,props,tiles,count
        base,detail = self.prior(*args,details=True)
        output = self.evolve(base,features(args,base,detail))
        return output if details else output[0]


def load(path=DIR/'weights.npz'):
    with np.load(path,allow_pickle=False) as z:
        if 'gru.weight_ih_l0' not in z:
            return prior.load(path)
        net = World().double()
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
