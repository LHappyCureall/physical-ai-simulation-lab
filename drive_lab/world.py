"""V78. Predict effective angular transfer and spin-down on top of frozen V74."""
import numpy as np
import torch
from torch import nn
from stage_lab import world as prior
from stage_lab.world import apply, batch, dot, yaw
from pose_lab.geometry import CELL
from . import robot


def decay(peak, rate):
    """Signed Lz at 25, 50 and 100 ms under positive drag, plus its 100 ms integral."""
    e = torch.exp(-rate*.025)
    l25 = peak*e
    l50 = l25*e
    l100 = l50*e.square()
    return torch.stack((l25,l50,l100),-1), (peak-l100)/rate


def describe(obs,u,guide,props,tiles,count,base):
    """Only simultaneous and past nominal poses enter the features at each index."""
    before = torch.cat((obs[:,None],guide[:,:-1]),1)
    shift = guide[...,:2]-before[...,:2]
    motion = u[...,2:4]-u[...,:2]
    length = motion.norm(dim=-1).clamp_min(1.e-6)
    dx = motion/length[...,None]
    dy = torch.stack((-dx[...,1],dx[...,0]),-1)
    mu,mass,impulse = [q[:,None].expand_as(length) for q in props.unbind(1)]
    offset = u[...,:2]-before[:,:,0,:2]
    turn = yaw(guide[...,3:])-yaw(before[...,3:])
    r = guide[:,:,1:,:2]-guide[:,:,:1,:2]
    gap = r.norm(dim=-1)
    normal = r/gap.clamp_min(.001)[...,None]
    rel = shift[:,:,1:]-shift[:,:,:1]
    side = dot(normal,dy[:,:,None])
    gate = torch.sigmoid((.09-gap)*100)
    rot = (turn[:,:,1:].sin()*gate).sum(-1)
    neighbor = shift[:,:,1:].norm(dim=-1)
    valid = torch.arange(tiles.shape[1],device=tiles.device)<count[:,None]
    radius2 = ((dot(tiles,tiles)*valid).sum(1)/count+CELL**2/6)[:,None]
    inertia = radius2*mass.clamp(min=.04)
    last = torch.cat((torch.zeros_like(length[:,:1]),base[:,:-1,6]),1)
    nominal = torch.atan2(turn[:,:,0].sin(),turn[:,:,0].cos())+base[:,:,6]-last
    signed = torch.stack((nominal*2.,dot(offset,dy)*28,dot(shift[:,:,0],dy)*35,
        base[:,:,9]*1000,base[:,:,6]*8.,last*8.,rot*2.,(gate*side).sum(-1),
        (side*neighbor).sum(-1)*55,(side*dot(normal,rel)*gate).sum(-1)*40),-1)
    context = torch.stack((length*10,dot(offset,dx)*13,dot(shift[:,:,0],dx)*16,
        (mu-.3)*6,(mass-.22)*10,impulse*3,nominal.abs()*2,neighbor.sum(-1)*50,
        (gap.amin(-1)-.075)*35,(dot(normal,rel)*gate).sum(-1)*25,
        (radius2.expand_as(mu)-.001)*2000,(gate*dot(normal,dx[:,:,None])).sum(-1)),-1)
    return signed.clamp(-3,3),context.clamp(-3,3),inertia,nominal


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = prior.World().requires_grad_(False)
        self.exchange = nn.Sequential(nn.Linear(22,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,6))
        self.memory = nn.Parameter(torch.tensor(.4))
        self.register_buffer('gain',torch.tensor(.6))

    def evolve(self,base,features,*,transfer=True):
        signed,context,inertia,nominal = features
        x = torch.cat((signed,context),-1)
        reflected = torch.cat((-signed,context),-1)
        a,b = self.exchange(torch.cat((x,reflected),0)).chunk(2)
        odd,even = ((a-b)*.5).tanh(),(a+b)*.5
        # Effective contact-window spin changes. The paddle and floor can add torque.
        impulse = .13*torch.nn.functional.softplus(even[...,0])
        arms = .012*odd[...,1:3]
        change = impulse[...,None]*arms
        peak = base[...,9]+.00050*odd[...,3]
        if transfer:
            peak = peak+.25*change[...,0]
        rate = 1.+12.*torch.nn.functional.softplus(even[...,4])
        tail,integral = decay(peak,rate)
        spin = (integral/inertia).clamp(-1.6,1.6)
        step = .13*odd[...,5]
        if transfer:
            step = step+.040*(spin-nominal).clamp(-1.,1.)-.011*(1000*change[...,1]).tanh()
        memory = torch.zeros_like(step[:,0])
        updates = []
        keep = self.memory.sigmoid()
        for d in step.unbind(1):
            memory = keep*memory+d
            updates.append(memory)
        adjustment = torch.stack(updates,1)*self.gain
        corrected = (base[...,6]+adjustment).clamp(-.54,.54)
        half = (yaw(base[...,2:6])+corrected-base[...,6])*.5
        q = torch.stack([half*0,half*0,half.sin(),half.cos()],-1)
        pred = torch.cat((base[...,:2],q,corrected[...,None],base[...,7:9],peak[...,None]),-1)
        aux = torch.cat((impulse[...,None],change,tail,spin[...,None],rate[...,None]),-1)
        return pred,aux

    def forward(self,obs,u,guide,props,tiles,count,*,details=False):
        args = obs,u,guide,props,tiles,count
        base = self.prior(*args)
        out = self.evolve(base,describe(*args,base))
        return out if details else out[0]


def load(path=robot.WORLD):
    """The old checkpoint remains a directly callable frozen control."""
    with np.load(path,allow_pickle=False) as z:
        if 'law' in z:
            return prior.load(path)
        net = World().double()
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
