"""Contact graph for free flight, oriented footprints and angular impulses.

All inputs to the transition are estimated pose, twist and a known catalogue.
Neither previous nor future contact labels enter the model at inference.
"""
import torch
from torch import nn
from .spec import FPS, LIMIT

DT=1/FPS
DECAY=(1-.08/240)**8
STEP=sum((1-.08/240)**k for k in range(1,9))/240
# Six unordered object edges followed by four boundary edges per body.
I,J=torch.triu_indices(4,4,1)
I=torch.cat((I,torch.arange(4).repeat_interleave(4)))
J=torch.cat((J,torch.arange(4,8).repeat(4)))
WALLS=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
BOUNDS=torch.tensor(LIMIT,dtype=torch.float32)


def dot(a,b):
    return (a*b).sum(-1)


def perp(a):
    return torch.stack((-a[...,1],a[...,0]),-1)


def axes(theta):
    return torch.stack((theta.cos(),theta.sin()),-1)


def support(attr,axis,normal):
    c,s=dot(axis,normal).abs(),dot(perp(axis),normal).abs()
    return torch.where(attr[...,0]>0,c*attr[...,1]+s*attr[...,2],attr[...,1])


def closest(delta,axis,attr):
    side=perp(axis)
    def clip(v,lim):
        return v.clamp(-lim,lim)[:,None]
    return delta-axis*clip(dot(delta,axis),attr[:,1])-side*clip(dot(delta,side),attr[:,2])


def separation(delta,aa,ab,qa,qb,wall,wn):
    """Separating axes for two boxes, and closest point for a disc and box."""
    xa,xb=axes(qa),axes(qb)
    candidates=torch.stack((xa,perp(xa),xb,perp(xb)),dim=1)
    proj=dot(delta[:,None],candidates)
    gaps=proj.abs()-support(aa[:,None],xa[:,None],candidates)-support(ab[:,None],xb[:,None],candidates)
    pick=gaps.argmax(1,keepdim=True)
    n=candidates.gather(1,pick[...,None].expand(-1,-1,2)).squeeze(1)
    n=torch.where((dot(n,delta)<0)[:,None],-n,n)
    v=torch.where((aa[:,0]>0)[:,None],closest(delta,xa,aa),delta)
    v=torch.where((ab[:,0]>0)[:,None],closest(delta,xb,ab),v)
    both=(aa[:,0]>0)&(ab[:,0]>0)
    normal=torch.where(both[:,None],n,nn.functional.normalize(v,dim=1))
    normal=torch.where((normal.square().sum(1)<.5)[:,None],n,normal)
    normal=torch.where(wall[:,None],wn,normal)
    gap=dot(delta,normal)-support(aa,xa,normal)-support(ab,xb,normal)
    return gap,normal


def edges(s,attrs):
    p,v=s[...,:2],s[...,2:4]
    r=torch.where(attrs[...,0]>0,attrs[...,1:3].norm(dim=-1),attrs[...,1])
    d=p[:,J[:6]]-p[:,I[:6]]
    relative=v[:,J[:6]]-v[:,I[:6]]
    margin=d.norm(dim=-1)-r[:,I[:6]]-r[:,J[:6]]-DT*relative.norm(dim=-1)
    wall_gap=(BOUNDS.repeat_interleave(2)-(p@WALLS.T)-r[...,None]-DT*(v@WALLS.T).abs())
    b,k=(torch.cat((margin,wall_gap.flatten(1)),1)<.005).nonzero(as_tuple=True)
    i,j=I[k],J[k]
    wall=j>=4
    wn=WALLS[j%4]
    a=s[b,i]
    z=s[b,j%4]
    aa=attrs[b,i]
    ab=torch.where(wall[:,None],attrs.new_tensor([0.,0.,0.,1.,.1,.8]),attrs[b,j%4])
    # The wall is a zero-radius static endpoint at the projection of A.
    d=torch.where(wall[:,None],(BOUNDS*wn.abs()-a[:,:2])*wn.abs(),z[:,:2]-a[:,:2])
    z=torch.where(wall[:,None],0.,z)
    dv=z[:,2:4]-a[:,2:4]
    qa,qb=a[:,4],z[:,4]
    g,n=separation(d,aa,ab,qa,qb,wall,wn)
    g1,n1=separation(d+STEP*dv,aa,ab,qa+STEP*a[:,5],qb+STEP*z[:,5],wall,wn)
    # Use the initial normal for a common reference frame at both endpoints.
    tangent=perp(n)
    inva=aa[:,3].reciprocal()
    invb=torch.where(wall,0.,ab[:,3].reciprocal())
    features=[wall.float(),g*50,g1*50,dot(dv,n),dot(dv,tangent),dot(n1,n),dot(n1,tangent)]
    for x,attr in ((a,aa),(z,ab)):
        # Encode the footprint modulo its rotational symmetry.
        sym=torch.where(attr[:,1]==attr[:,2],4.,2.)
        relative=sym*(x[:,4]-torch.atan2(n[:,1],n[:,0]))
        features.extend((attr[:,0],attr[:,1]*25,attr[:,2]*25,attr[:,3]*4,
                         attr[:,4]*2,attr[:,5],relative.sin()*attr[:,0],
                         relative.cos()*attr[:,0],x[:,5]*.04))
    return (b,i,j,n,inva,invb,torch.stack(features,1))


def ballistic(s):
    return torch.cat((s[...,:2]+STEP*s[...,2:4],DECAY*s[...,2:4],
                      (s[...,4]+STEP*s[...,5])[...,None],DECAY*s[...,5:6]),-1)


class ContactGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(25,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                nn.Linear(64,6))

    def forward(self,s,attrs):
        b,i,j,n,inva,invb,x=edges(s,attrs)
        output=self.edge(x)
        # Use a hard contact in the forward pass with a smooth training surrogate.
        prob=output[:,0].sigmoid()
        mask=(prob>.5).float()
        if self.training:
            mask=mask+(prob-prob.detach())
        scale=mask/(inva+invb)
        local=output[:,1:3].clamp(-2.,2.)
        momentum=(local[:,:1]*n+local[:,1:]*perp(n))*scale[:,None]
        offset=output[:,5].sigmoid()*DT
        delta=torch.zeros_like(s)
        for idx,sign,inv,spin in ((i,-1.,inva,3),(j,1.,invb,4)):
            dv=sign*inv[:,None]*momentum
            dw=output[:,spin].clamp(-1.5,1.5)*25*mask*(inv>0)
            msg=torch.cat((dv*offset[:,None],dv,(dw*offset)[:,None],dw[:,None]),1)
            delta.index_put_((b,idx%4),msg,accumulate=True)
        raw=ballistic(s)+delta
        # Keep a bad rollout bounded. Wall impulses are still learned.
        theta=raw[...,4]
        extent=torch.stack([support(attrs,axes(theta),axis) for axis in WALLS[::2]],-1)
        limit=BOUNDS-extent
        return torch.cat((raw[...,:2].clamp(-limit,limit),raw[...,2:4].clamp(-2.,2.),
                          theta[...,None],raw[...,5:6].clamp(-50,50)),-1)


@torch.no_grad()
def forecast(model,start,attrs,steps):
    model.eval()
    path=[start]
    for _ in range(steps):
        path.append(model(path[-1],attrs))
    return torch.stack(path,1)
