"""Trainable planar contact correction around frozen 6-DoF proposals."""
import numpy as np
import torch
from torch import nn
from . import robot


def dot(a,b):
    return (a*b).sum(-1)


def yaw(q):
    x,y,z,w = q.unbind(-1)
    return torch.atan2(2*(z*w+x*y),1-2*(z*z+y*y))


def contact(speed,lever,mu,mass,params):
    """Three projected Gauss-Seidel sweeps on a compliant paddle contact."""
    drive,friction,radius,soft = params.tanh().unbind()
    r = -.032
    inv = mass.reciprocal()
    ii = inv/(.032+.009*radius)**2
    diag = inv*(1.08+.06*soft)
    a,b,c = diag+lever.square()*ii,-lever*r*ii,diag+r*r*ii
    limit = (1+.55*friction)*mu
    rhs = speed*(1+.35*drive)
    jt = torch.zeros_like(speed)
    for _ in range(3):
        jn = ((rhs-b*jt)/a).relu()
        jt = (-b*jn/c).clamp(-limit*jn,limit*jn)
    return jn*inv,jt*inv,(r*jt-lever*jn)*ii


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.law = nn.Parameter(torch.zeros(4))
        self.residual = nn.Sequential(nn.Linear(22,24),nn.Tanh(),nn.Linear(24,12),nn.Tanh(),nn.Linear(12,7))

    def forward(self,obs,commands,guide,props,*,solver=True,recur=True):
        mu,m,imp = props.unbind(-1)
        memory = obs.new_zeros((len(obs),4))
        drift = obs.new_zeros((len(obs),2))
        twist = torch.zeros_like(m)
        prev = obs[:,0]
        out = []
        for u,p in zip(commands.unbind(1),guide.unbind(1)):
            raw = p[:,0]
            move = u[:,2:4]-u[:,:2]
            length = move.norm(dim=-1).clamp_min(1.e-6)
            front = move/length[:,None]
            side = torch.stack((-front[:,1],front[:,0]),-1)
            offset = u[:,:2]-prev[:,:2]-drift
            lever = dot(offset,side).clamp(-.08,.08)
            speed = ((dot(offset,front)+length+.039)/u[:,4]).clamp(.0,.36)
            speed = speed*torch.sigmoid((.05-lever.abs())*240)
            vn,vt,omega = contact(speed,lever,mu,m,self.law)
            if not solver:
                vn,vt,omega = (torch.zeros_like(m) for _ in range(3))
            step = raw[:,:2]-prev[:,:2]
            base = yaw(raw[:,3:])
            turn = base-yaw(prev[:,3:])
            gap = (p[:,1:,:2]-raw[:,None,:2]).norm(dim=-1).amin(-1)
            f = torch.stack(((mu-.3)*5,(m-.22)*8,(imp-.2)*4,lever*25,speed*4,
                 length*9,dot(step,front)*14,dot(step,side)*40,turn.sin()*2,1-turn.cos(),
                 vn*4,vt*14,omega*.3,dot(drift,front)*100,dot(drift,side)*100,
                 twist*3,(gap-.08)*15,dot(offset,front)*12),-1)
            a = self.residual(torch.cat((f.clamp(-3,3),memory),-1)).tanh()
            # Neural residual and contact share a single state and terminal loss.
            ds = .005*a[:,0:1]*front+(.005*a[:,1:2]+.015*vt[:,None])*side
            drift = (drift+ds.clamp(-.0095,.0095)).clamp(-.0179,.0179)
            twist = (.88*twist+.19*a[:,2]+.023*omega).clamp(-.54,.54)
            memory = a[:,3:]
            # Reconstruct the settled pose on the table from the corrected heading.
            half = (base+twist)*.5
            zero = torch.zeros_like(half)
            q = torch.stack((zero,zero,half.sin(),half.cos()),-1)
            out.append(torch.cat((drift,q,twist[:,None]),-1))
            if not recur:
                drift,memory,twist = drift*0,memory*0,twist*0
            prev = raw
        return torch.stack(out,1)


def load(path=robot.WORLD):
    net = World().double()
    with np.load(path,allow_pickle=False) as z:
        net.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return net.eval()


@torch.inference_mode()
def batch(net,observed,commands,paths,mu,mass,impulse):
    """One CPU call for the entire ragged verifier shortlist."""
    size = max(map(len,paths))
    def stack(rows):
        return np.stack([np.asarray(row)[np.minimum(np.arange(size),len(row)-1)] for row in rows])
    n = len(paths)
    x = (np.repeat(observed[None],n,0),stack(commands),stack(paths),
         np.tile([mu,mass,impulse],(n,1)))
    data = net(*(torch.as_tensor(v,dtype=torch.double) for v in x)).numpy()
    results = []
    for row,update in zip(paths,data):
        p = np.array(row,dtype=float,copy=True)
        v = update[:len(p)]
        p[:,0,:2] += v[:,:2]
        p[:,0,3:] = v[:,2:6]
        results.append((p,v[:,6]))
    return results


def apply(weights,observed,commands,path,mu,mass,impulse):
    return batch(weights,observed,[commands],[path],mu,mass,impulse)[0]
