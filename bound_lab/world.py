"""V82. Signed spin reversal and recurrent angular impulse balance on frozen V78."""
import numpy as np
import torch
from torch import nn
from drive_lab import world as prior
from drive_lab.world import apply, batch, dot, yaw
from . import robot


def project(raw):
    """Orthogonally enforce target spin + other momentum = external angular impulse."""
    defect = (raw[...,0]+raw[...,1]-raw[...,2])/3.
    return raw-torch.stack([defect,defect,-defect],-1)


def integrate(peak,change):
    """Endpoint angular momentum and trapezoidal integral over 25, 25 and 50 ms."""
    tail = peak[...,None]+change.cumsum(-1)
    previous = torch.cat((peak[...,None],tail[...,:2]),-1)
    area = .0125*(previous+tail)
    return tail,area.sum(-1)+area[...,2]


def describe(obs,u,guide,props,tiles,count,base):
    signed,context,inertia,turn = prior.describe(obs,u,guide,props,tiles,count,base)
    # Include same-step command timing and lagged signed spin. No measured future states.
    speed = (u[...,2:4]-u[...,:2]).norm(dim=-1)/u[...,4].clamp_min(.1)
    return signed,torch.cat((context,speed[...,None]*3.),-1),inertia,turn


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = prior.World().requires_grad_(False)
        self.impulses = nn.Sequential(nn.Linear(26,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,12))
        self.memory = nn.Parameter(torch.tensor(.25))
        self.register_buffer('gain',torch.tensor(1.))

    def evolve(self,base,features,*,balance=True,history=True):
        signed,context,inertia,turn = features
        lag = torch.cat((torch.zeros_like(signed[:,:1,:3]),signed[:,:-1,[0,3,6]]),1)
        odd = torch.cat((signed,lag if history else lag*0.),-1)
        a,b = self.impulses(torch.cat((torch.cat((odd,context),-1),
                                        torch.cat((-odd,context),-1)),0)).chunk(2)
        value = ((a-b)*.5).tanh()
        peak = base[...,9]+.00095*value[...,0]
        raw = .0018*value[...,1:10].reshape(*turn.shape,3,3)
        increments = project(raw) if balance else raw
        tail,area = integrate(peak,increments[...,0])
        # No sign constraint. An impulse can cancel the peak and reverse subsequent motion.
        spin = (area/inertia).clamp(-2.5,2.5)
        reversal = -peak*tail[...,2]*1.e6
        error = (spin-turn).clamp(-1.,1.)
        steps = .14*value[...,10]+.035*error+.045*value[...,11]*torch.sigmoid(5.*reversal)
        memory = torch.zeros_like(steps[:,0])
        keep = torch.sigmoid(self.memory) if history else 0.
        shifts = []
        for step in steps.unbind(1):
            memory = keep*memory+step
            shifts.append(memory)
        correction = (base[...,6]+self.gain*torch.stack(shifts,1)).clamp(-.54,.54)
        half = .5*(yaw(base[...,2:6])+correction-base[...,6])
        q = torch.stack((half*0.,half*0.,half.sin(),half.cos()),-1)
        pred = torch.cat((base[...,:2],q,correction[...,None],base[...,7:9],peak[...,None]),-1)
        return pred,dict(tail=tail,inc=increments,spin=spin,raw=raw)

    def forward(self,obs,u,guide,props,tiles,count,*,details=False):
        args = obs,u,guide,props,tiles,count
        base = self.prior(*args)
        output = self.evolve(base,describe(*args,base))
        return output if details else output[0]


def load(path=robot.WORLD):
    with np.load(path,allow_pickle=False) as z:
        if 'impulses.0.weight' not in z:
            return prior.load(path)
        net = World().double()
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
