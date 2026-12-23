"""Recurrent momentum corrections of the V76 nominal verifier, in XY and SO(3)."""
import numpy as np
import torch
from torch import nn
from cycle_lab.world import yaw
from .contact import dot,patch,solve
from . import robot


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.law = nn.Parameter(torch.zeros(4))
        self.response = nn.Sequential(nn.Linear(22,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,6))

    def forward(self,obs,u,guide,props,tiles,count,*,solver=True):
        mu,mass,force = props.unbind(1)
        previous = obs[:,0]
        delta = torch.zeros_like(mu)
        drift = torch.zeros_like(previous[:,:2])
        carry = torch.zeros_like(previous[:,:3])
        result = []
        for action,path in zip(u.unbind(1),guide.unbind(1)):
            step = path[:,0,:2]-previous[:,:2]
            move = action[:,2:4]-action[:,:2]
            length = move.norm(dim=-1).clamp_min(1.e-7)
            forward = move/length[:,None]
            left = torch.stack([-forward[:,1],forward[:,0]],1)
            start = yaw(previous[:,3:])
            base = yaw(path[:,0,3:])
            turn = base-start
            offset = action[:,:2]-previous[:,:2]-drift
            if solver:
                fields = patch(tiles,count,start+delta,forward,offset,length,self.law)
                v,w,l,_ = solve(*fields,length/action[:,4],mu,self.law)
            else:
                v=w=l=mass.new_zeros((len(obs),3))
            # Local frame components separate lateral motion from hand travel.
            gap = (path[:,1:,:2]-path[:,0:1,:2]).norm(dim=-1).amin(-1)
            signed = torch.stack([turn.sin()*2,dot(offset,left)*22,dot(step,left)*35,
                 dot(drift,left)*100,delta*4,dot(v[:,:2],left)*50,w[:,2]*.8,
                 dot(w[:,:2],forward)*1.5,l[:,2]*550,carry[:,2]*2000],1)
            context = torch.stack([turn.cos(),(mu-.31)*4,(mass-.22)*9,force*3,
                 dot(step,forward)*15,length*10,(gap-.075)*18,dot(drift,forward)*90,
                 dot(v[:,:2],forward)*10,dot(w[:,:2],left),v[:,2]*200,
                 dot(carry[:,:2],left)*2000],1)
            f = torch.cat((signed,context),1).clamp(-3,3)
            a,b = self.response(torch.cat((f,torch.cat((-f[:,:10],f[:,10:]),1)))).tanh().chunk(2)
            even,odd = (a+b)*.5,(a-b)*.5
            # L = sum r cross J plus a learned residual in the stroke frame.
            horizontal = (odd[:,0:1]*forward+even[:,1:2]*left)*.00025
            residual = torch.cat((horizontal,.0016*odd[:,2:3]),1)
            carry = l*mass[:,None]+residual
            delta = (.86*delta+.054*odd[:,3]+.012*w[:,2]+28.*carry[:,2]).clamp(-.48,.48)
            drift = (drift+.0028*(even[:,4:5]*forward+odd[:,5:6]*left)).clamp(-.015,.015)
            # Settled pose on the flat table. Transient dynamics remain spatial.
            half = (base+delta)*.5
            q = torch.stack([half*0,half*0,half.sin(),half.cos()],1)
            result.append(torch.cat([drift,q,delta[:,None],carry],1))
            previous = path[:,0]
        return torch.stack(result,1)


def load(path=robot.WORLD):
    net = World().double()
    with np.load(path,allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()


@torch.inference_mode()
def batch(net,observed,commands,paths,mu,mass,impulse,layout):
    n,size = len(paths),max(map(len,paths))
    def stack(rows):
        return np.stack([np.asarray(row)[np.minimum(np.arange(size),len(row)-1)] for row in rows])
    x = (np.repeat(observed[None],n,0),stack(commands),stack(paths),
         np.tile([mu,mass,impulse],(n,1)),np.repeat(np.asarray(layout[0])[None],n,0),
         np.full(n,len(layout[0])))
    values = net(*(torch.as_tensor(v,dtype=torch.double) for v in x)).numpy()
    out = []
    for row,update in zip(paths,values):
        p = np.array(row,dtype=float,copy=True)
        v = update[:len(p)]
        p[:,0,:2] += v[:,:2]
        p[:,0,3:] = v[:,2:6]
        out.append((p,v[:,6]))
    return out


def apply(weights,observed,commands,path,mu,mass,impulse,layout):
    return batch(weights,observed,[commands],[path],mu,mass,impulse,layout)[0]
