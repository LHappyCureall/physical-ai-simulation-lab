"""V86. Signed reversals with a learned metric for angular impulse balance."""
import numpy as np
import torch
from torch import nn

from bound_lab import world as prior
from bound_lab.world import apply, batch, describe, integrate, yaw
from . import robot


def project(raw, logits):
    """Minimum diagonal-metric correction enforcing target + rest = external.

    For C=[1,1,-1] and diagonal D with positive entries summing to one,
    z = y - D C^T (C D C^T)^-1 C y. The head learns correction allocation.
    """
    defect = raw[...,0]+raw[...,1]-raw[...,2]
    direction = torch.stack((defect,defect,-defect),-1)
    return raw-torch.softmax(logits,-1)*direction


def features(args, base, detail):
    signed,context,inertia,_ = describe(*args,base)
    # One-step lag of angular features, subject to the recorded causal horizon.
    spin = (detail['tail']*1000.).clamp(-3.,3.)
    now = torch.cat((signed,spin),-1)
    lag = torch.cat((torch.zeros_like(now[:,:1,:4]),now[:,:-1,[0,3,6,12]]),1)
    return torch.cat((now,lag),-1),context,inertia,detail['inc'],detail['spin']


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = prior.World().requires_grad_(False)
        self.reverse = nn.Sequential(nn.Linear(30,32),nn.Tanh(),nn.Linear(32,24),
                                     nn.Tanh(),nn.Linear(24,16))
        self.memory = nn.Parameter(torch.tensor(.25))
        self.register_buffer('gain',torch.tensor(.5))
        self.register_buffer('threshold',torch.tensor(0.))

    def evolve(self,base,signals,*,balance=True,event=True):
        signed,even,inertia,inc0,spin0 = signals
        # A mirror pair preserves parity of scores and flips signed impulses.
        a,b = self.reverse(torch.cat((torch.cat((signed,even),-1),
                                      torch.cat((-signed,even),-1)),0)).chunk(2)
        odd = ((a-b)*.5).tanh()
        shared = (a+b)*.5
        peak = base[...,9]+.00045*odd[...,0]
        raw = inc0+.00055*odd[...,1:10].reshape(*peak.shape,3,3)
        # Predict the sign reversal at 100 ms, allowing a new impulse to
        # cancel existing spin. The event head never sees the measured peak.
        score = shared[...,10]
        gate = torch.sigmoid(5.*(score-self.threshold)) if event else score*0.
        endpoint = peak+raw[...,0].sum(-1)
        opposite = -.00022*torch.tanh(peak/.00012)
        transfer = gate*(opposite-endpoint)
        delta = torch.stack((.10*transfer,.30*transfer,.60*transfer),-1)
        correction = torch.stack((delta,delta*0.,delta*0.),-1)
        raw = raw+correction
        logits = shared[...,11:14].clamp(-2.,2.)[...,None,:]
        increments = project(raw,logits) if balance else raw
        tail,area = integrate(peak,increments[...,0])
        spin = (area/inertia).clamp(-2.5,2.5)
        residual = (.12*odd[...,14]+.04*gate*odd[...,15]+.055*(spin-spin0).clamp(-1.,1.))
        carry = torch.zeros_like(residual[:,0])
        keep = torch.sigmoid(self.memory)
        steps = []
        for delta in residual.unbind(1):
            carry = keep*carry+delta
            steps.append(carry)
        angle = (base[...,6]+self.gain*torch.stack(steps,1)).clamp(-.54,.54)
        half = .5*(yaw(base[...,2:6])+angle-base[...,6])
        q = torch.stack((half*0.,half*0.,half.sin(),half.cos()),-1)
        pred = torch.cat((base[...,:2],q,angle[...,None],base[...,7:9],peak[...,None]),-1)
        return pred,dict(inc=increments,tail=tail,spin=spin,raw=raw,score=score,gate=gate)

    def forward(self,obs,u,guide,props,tiles,count,*,details=False):
        args = obs,u,guide,props,tiles,count
        base,detail = self.prior(*args,details=True)
        output = self.evolve(base,features(args,base,detail))
        return output if details else output[0]


def load(path=robot.WORLD):
    """Support the exact frozen V82 checkpoint for matched candidate scoring."""
    with np.load(path,allow_pickle=False) as z:
        if 'reverse.0.weight' not in z:
            return prior.load(path)
        net = World().double()
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()
