"""60 Hz recurrent rigid integration. All dimensions are SI in world coordinates."""
import torch
from torch import nn
from .manifold import build
from pose_lab.geometry import CELL, FLOOR, HEIGHT
from pose_lab.physx import HALF

DT = 1/60


def dot(a,b):
    return (a*b).sum(-1, keepdim=True)


def mv(a,x):
    return (a*x.unsqueeze(-2)).sum(-1)


def rotation(vector):
    theta = (dot(vector,vector)+1.e-12).sqrt()
    xyz = vector*(torch.sin(.5*theta)/theta)
    x,y,z = xyz.unbind(-1)
    t = torch.cos(.5*theta[...,0])
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*t),2*(x*z+y*t),
                        2*(x*y+z*t),1-2*(x*x+z*z),2*(y*z-x*t),
                        2*(x*z-y*t),2*(y*z+x*t),1-2*(x*x+y*y)),-1).reshape(*x.shape,3,3)


class Residual(nn.Sequential):
    """Shared contact-edge network. Zero output exactly recovers the base solver."""
    def __init__(self):
        super().__init__(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4),nn.Tanh())
        nn.init.zeros_(self[4].bias)
        nn.init.zeros_(self[4].weight)


def material(cells,valid,z):
    mass = .225+.105*z[...,0:1].clamp(-1,1)
    mu = .32+.24*z[...,1:2].clamp(-1,1)
    x,y = cells.unbind(-1)
    weights = valid/valid.sum(-1,keepdim=True)
    xx,yy,xy = ((weights*f).sum(-1,keepdim=True) for f in (x*x,y*y,x*y))
    side = (CELL**2+HEIGHT**2)/12
    a,b,c,d = mass*(side+yy),mass*(side+xx),-mass*xy,mass*(CELL**2/6+xx+yy)
    zero = a*0
    def tensor(a,b,c,d):
        return torch.cat((a,c,zero,c,b,zero,zero,zero,d),-1).reshape(*a.shape[:-1],3,3)
    det = a*b-c*c
    return mass,mu,tensor(a,b,c,d),tensor(b/det,a/det,-c/det,1/d)


def transform(R,tensor):
    return R@tensor@R.transpose(-1,-2)


def bounds(R,cells,valid):
    local = cells[...,:1]*R[...,None,:,0]+cells[...,1:]*R[...,None,:,1]
    radius = .5*(CELL*R.abs().sum(-1)+(HEIGHT-CELL)*R[...,2].abs())
    lo = local.masked_fill(~valid[...,None],2.).amin(-2)-radius
    hi = local.masked_fill(~valid[...,None],-2.).amax(-2)+radius
    return lo,hi


class Engine:
    """Parallel projected Jacobi impulses over shared points and external supports."""
    def __init__(self,n,device,dtype=torch.float32,hand=False,iterations=4):
        self.i,self.j = torch.triu_indices(n,n,offset=1,device=device)
        self.hand,self.iterations = hand,iterations
        rows = torch.arange(n,device=device)
        # Four slots for each body-plane and body-body interaction.
        a = torch.cat((rows,self.i,rows if hand else rows[:0]))
        b = torch.cat((rows,self.j,rows if hand else rows[:0]))
        self.a,self.b = a.repeat_interleave(4),b.repeat_interleave(4)
        self.left = (rows[:,None]==self.a).to(dtype)
        self.right = (rows[:,None]==self.b).to(dtype)*(self.a!=self.b)
        self.pair = (self.a!=self.b)[None,:,None]
        self.paddle = ((torch.arange(len(self.a),device=device)>=4*(n+len(self.i)))[None,:,None])
        self.up = torch.tensor([0.,0.,1.],device=device,dtype=dtype)
        self.eye = torch.eye(3,device=device,dtype=dtype)
        self.n = n

    def step(self,state,force,shape,net=None,single=False,tool=None,diagnostics=False,settle=False):
        p,R,v,L = state
        cells,valid,mass,mu,inertia,inv = shape
        world = transform(R,inv)
        v = (1-.05*DT)*v+DT*(force/mass-9.81*self.up)
        L = (1-.10*DT)*L
        spin = mv(world,L)
        floor,pt,axis,g = build(p,R,cells,valid,self.i,self.j,single)
        points = [floor,pt]
        normals = [self.up.expand_as(floor),axis]
        gaps = [floor[...,2]-FLOOR,g]
        if self.hand:
            from .paddle import tool_patch
            q,n,dist = tool_patch(p,R,cells,valid,tool[0],single)
            points.append(q)
            normals.append(n)
            gaps.append(dist)
        point = torch.cat(points,1).flatten(1,2)
        normal = torch.cat(normals,1).flatten(1,2)
        gap = torch.cat(gaps,1).reshape(len(p),-1,1)
        left = lambda x:x.index_select(1,self.a)
        right = lambda x:x.index_select(1,self.b)
        ra,rb = point-left(p),point-right(p)
        cross = torch.linalg.cross
        invmass = 1/left(mass)+self.pair/right(mass)
        friction = .5*(left(mu)+torch.where(self.pair,right(mu),.32*(~self.paddle)))
        def relative(v,omega):
            out = left(v)+cross(left(omega),ra)-self.pair*(right(v)+cross(right(omega),rb))
            if self.hand:
                out = out-self.paddle*tool[1][:,None,:]
            return out
        def apply(j):
            dv = ((self.left-self.right)@j)/mass
            dL = self.left@cross(ra,j)-self.right@cross(rb,j)
            return dv,dL
        initial = relative(v,spin)
        approach = dot(initial,normal)
        active = (gap<.0004) | ((gap<.035) & (approach*DT+gap<0))
        count = (self.left+self.right)@active.to(p.dtype)
        degree = torch.maximum(left(count),right(count)).clamp_min(1)
        def angular_mobility(w,r):
            moment = cross(r,normal)
            return dot(moment,mv(w,moment))
        eff = invmass+angular_mobility(left(world),ra)+self.pair*angular_mobility(right(world),rb)
        # Average tangential effective mass approximated by a half-mass step.
        bounce = torch.where(self.pair,.22,.135)*(~self.paddle)
        relax = 1.
        slip = 1.
        if net is not None:
            tangent = initial-approach*normal
            features = torch.cat((approach,dot(tangent,tangent).add(1.e-8).sqrt(),
                gap*100,friction,invmass*.1,eff*.05,degree*.25,self.pair.expand_as(gap),
                self.paddle.expand_as(gap),ra*20,self.pair*rb*20,dot(spin.index_select(1,self.a),normal)*.1),-1)
            adjust = net(features.clamp(-4.,4.))
            friction = friction*(1+.55*adjust[...,0:1])
            bounce = bounce*(1+.85*adjust[...,1:2])
            relax = 1+.4*adjust[...,2:3]
            slip = 1+.55*adjust[...,3:4]
        bias = gap.clamp(min=0)/DT+.22*gap.clamp(-.012,0)/DT
        bias = bias+bounce*torch.minimum(approach+.20,torch.zeros_like(approach))
        rate = .88*active/degree
        rn = rate*relax/eff
        rt = .45*rate*slip/invmass
        j = initial*0
        rel = initial
        for it in range(self.iterations):
            vn = dot(rel,normal)
            old = dot(j,normal)
            load = (old-rn*(vn+bias)).clamp_min(0)
            t = j-normal*old-rt*(rel-vn*normal)
            t = t*(friction*load*torch.rsqrt(dot(t,t)+1.e-16)).clamp_max(1.)
            j = normal*load+t
            dv,dL = apply(j)
            if it+1<self.iterations:
                rel = initial+relative(dv,mv(world,dL))
                if self.hand:
                    rel = rel+self.paddle*tool[1][:,None,:]
        v,L = v+dv,L+dL
        # Advance R at fixed post-impulse spatial angular momentum.
        w = mv(world,L)
        half = rotation(.5*DT*w)@R
        w = mv(transform(half,inv),L)
        R1 = rotation(DT*w)@R
        R1 = .5*R1@(3*self.eye-R1.transpose(-1,-2)@R1)
        # At low energy static friction supports the last state. Release on
        # a drive, a neighbor impulse, flight or appreciable spin.
        base = (floor[...,2].amin(-1,keepdim=True)-FLOOR)<.0004
        flat = R[...,2,:].abs().amax(-1,keepdim=True)>.9998
        other = (self.left+self.right)@(load*(self.pair|self.paddle))
        quiet = base & flat & (dot(v,v)<.0025) & (dot(w,w)<2.25) & (other<.0001) & (dot(force,force)<1.e-6)
        if settle:
            # A body already resting on a face can receive an artificial
            # downward speed from an incomplete support solve. Check the
            # pre-gravity twist as well. A shove or a collision releases it.
            old_v = state[2]
            asleep = (dot(old_v,old_v)<.025**2) & (dot(spin,spin)<.70**2)
            face = R[...,2,:].abs().amax(-1,keepdim=True)>.998
            quiet = quiet | (base & face & asleep & (other<.0001) & (dot(force,force)<1.e-6))
        R1 = torch.where(quiet[...,None],R,R1)
        v = torch.where(quiet,0.,v)
        L = torch.where(quiet,0.,L)
        lo,hi = bounds(R1,cells,valid)
        tentative = p+DT*v
        xy = tentative[...,:2]
        height = FLOOR-lo[...,2:]
        vz = torch.where(tentative[...,2:]<height,v[...,2:].clamp_min(0),v[...,2:])
        horiz = v[...,:2]
        if not self.hand:
            clipped = torch.maximum(-HALF-lo[...,:2],torch.minimum(xy,HALF-hi[...,:2]))
            horiz = torch.where((xy-clipped)*horiz>0,-.26*horiz,horiz)
            xy = clipped
        result = (torch.cat((xy,torch.maximum(tentative[...,2:],height)),-1),R1,
                  torch.cat((horiz,vz),-1),L)
        if not diagnostics:
            return result
        return result,dict(impulse=j,normal=normal,point=point,load=load,friction=friction,
                           active=active,dv=dv,dL=dL,quiet=quiet)
