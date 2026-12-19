"""Contact-implicit recurrent neural dynamics, with a variable physical step."""
import torch
from recursive_lab.engine import Engine as Patch, dot, mv, rotation, transform, bounds
from recursive_lab.manifold import build
from pose_lab.geometry import FLOOR
from pose_lab.physx import HALF
from .solver import solve, residual, cone


def spin_moment(head, feat, j, normal, shared, rate):
    """Bound the shared contact-point shift and the torsional impulse radius."""
    features = torch.cat((feat, 10.*j, .1*rate), -1)
    a, b, c = head(features.clamp(-4., 4.)).split(1, -1)
    along = dot(shared, normal)
    tangent = shared-along*normal
    shift = (.002*a*normal*torch.tanh(50.*along)
             +.003*b*tangent/(dot(tangent,tangent)+.0004).sqrt())
    twist = dot(rate, normal)
    torsion = .0015*c*dot(j, normal)*normal*twist/(1.+twist.square()).sqrt()
    return torch.linalg.cross(shift, j)+torsion


def skew(r):
    x,y,z = r.unbind(-1)
    o = x*0.
    return torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*r.shape,3)


def factors(inv):
    """Explicit block Cholesky for the tile inertia in body coordinates."""
    a = inv[...,0,0].sqrt()
    b = inv[...,1,0]/a
    c = (inv[...,1,1]-b.square()).sqrt()
    d = inv[...,2,2].sqrt()
    o = a*0.
    return torch.stack((a,o,o,b,c,o,o,o,d),-1).reshape_as(inv)


class Engine(Patch):
    def contact(self,args,mode,diagnostics):
        x = solve(*args,newton=7 if mode=='tight' else 3,krylov=10 if mode=='tight' else 5,
                  scaled=mode!='unscaled')
        return x,{}

    def step(self,state,force,shape,net,dt=1/60,mode='fixed',diagnostics=False,tool=None):
        p,R,v,L = state
        cells,valid,mass,mu,inertia,inv = shape
        v0 = (1-.05*dt)*v+dt*(force/mass-9.81*self.up)
        L0 = (1-.10*dt)*L
        A = R@factors(inv)
        spin = mv(A,mv(A.transpose(-1,-2),L0))
        floor,pairs,axes,gaps = build(p,R,cells,valid,self.i,self.j)
        pts = [floor,pairs]
        normals = [self.up.expand_as(floor),axes]
        distances = [floor[...,2]-FLOOR,gaps]
        if self.hand:
            from recursive_lab.paddle import tool_patch
            tip,axis,sep = tool_patch(p,R,cells,valid,tool[0],False,getattr(self,'tool_size',None))
            pts.append(tip)
            normals.append(axis)
            distances.append(sep)
        point = torch.cat(pts,1).flatten(1,2)
        normal = torch.cat(normals,1).flatten(1,2)
        gap = torch.cat(distances,1).reshape(len(p),-1,1)
        left = lambda x:x.index_select(1,self.a)
        right = lambda x:x.index_select(1,self.b)
        ra,rb = point-left(p),point-right(p)
        ma,mb = left(mass),right(mass)
        invmass = 1/ma+self.pair/mb
        coef = .5*(left(mu)+torch.where(self.pair,right(mu),.32))
        relative = left(v0)+torch.linalg.cross(left(spin),ra)
        relative = relative-self.pair*(right(v0)+torch.linalg.cross(right(spin),rb))
        if self.hand:
            relative = relative-self.paddle*tool[1][:,None,:]
            coef = torch.where(self.paddle,.5*left(mu),coef)
        vn = dot(relative,normal)
        vt = relative-vn*normal
        slip = (dot(vt,vt)+1.e-10).sqrt()
        active = (gap<.0006) | ((gap<.037) & (vn*dt+gap<0))
        count = (self.left+self.right)@active.to(p.dtype)
        degree = torch.maximum(left(count),right(count)).clamp_min(1)
        # B is the point Jacobian times a square root of inverse mass.
        # Pack only two nonzero body blocks per contact before the batched solve.
        def block(arm,mass,root):
            return torch.cat((self.eye*torch.rsqrt(mass.unsqueeze(-1)),-skew(arm)@root),-1)
        ba,bb = block(ra,ma,left(A)),block(rb,mb,right(A))
        B = (ba.unsqueeze(-2)*self.left.T[None,:,None,:,None]
             -bb.unsqueeze(-2)*self.right.T[None,:,None,:,None]).reshape(len(p),-1,6*self.n)
        eff = ((normal.unsqueeze(-2)@ba).square().sum(-1)+
               self.pair*(normal.unsqueeze(-2)@bb).square().sum(-1))
        feat = torch.cat((vn,slip,gap*100,coef,invmass*.1,eff*.05,degree*.25,
                          self.pair.expand_as(gap),self.paddle.expand_as(gap),ra*20,self.pair*rb*20,
                          dot(left(spin),normal)*.1),-1)
        a = net(feat.clamp(-4.,4.)) if net is not None else torch.zeros_like(feat[...,:4])
        friction = coef*(1+.5*a[...,0:1])
        bounce = torch.where(self.pair,.22,.135)*(1+.8*a[...,1:2])
        compliance_inv = active*(2.8+1.9*a[...,2:3])/invmass
        if self.hand:
            # The kinematic tool carries no body DOFs and never rebounds.
            bounce = bounce*(~self.paddle)
            compliance_inv = torch.where(self.paddle,active*9./invmass,compliance_inv)
        # Lag the dilatancy correction at the free tangential speed.
        bias = gap.clamp_min(0.)/dt+.2*gap.clamp(-.01,0.)/dt
        bias = bias+bounce*(vn+.16).clamp_max(0.)+friction*slip*(.8+.4*a[...,3:4])
        u = relative+normal*bias
        args = (B,u,normal,friction,compliance_inv)
        x,counts = self.contact(args,mode,diagnostics)
        delta = x.reshape(len(p),self.n,6)
        vel = v0+delta[...,:3]*torch.rsqrt(mass)
        # Map the normalized rotational increment back into world momentum.
        momentum = L0+mv(transform(R,inertia),mv(A,delta[...,3:]))
        if getattr(net,'spin',None) is not None:
            # One correction per contact. Opposite torques on internal pairs
            # preserve scene angular momentum and do not alter linear impulses.
            j = compliance_inv*cone(-u-(B@x).reshape_as(u),normal,friction)
            shared = torch.where(self.pair,.5*(ra+rb),ra)
            rate = left(spin)-self.pair*right(spin)
            moment = spin_moment(net.spin,feat,j,normal,shared,rate)
            momentum = momentum+(self.left-self.right)@moment
        omega = mv(transform(R,inv),momentum)
        half = rotation(.5*dt*omega)@R
        Omega = mv(transform(half,inv),momentum)
        next_R = rotation(dt*Omega)@R
        next_R = .5*next_R@(3*self.eye-next_R.transpose(-1,-2)@next_R)
        base = (floor[...,2].amin(-1,keepdim=True)-FLOOR)<.0004
        flat = R[...,2,:].abs().amax(-1,keepdim=True)>.9998
        pair_contact = (self.left+self.right)@(active & (self.pair|self.paddle)).to(p.dtype)
        rest = (base & flat & (dot(v,v)<.0004) & (dot(spin,spin)<.36) &
                (pair_contact==0) & (dot(force,force)<1.e-8))
        next_R = torch.where(rest[...,None],R,next_R)
        vel = torch.where(rest,0.,vel)
        momentum = torch.where(rest,0.,momentum)
        lo,hi = bounds(next_R,cells,valid)
        target = p+dt*vel
        xy = target[...,:2]
        clipped = torch.maximum(-HALF-lo[...,:2],torch.minimum(xy,HALF-hi[...,:2]))
        vx = torch.where((xy-clipped)*vel[...,:2]>0,-.26*vel[...,:2],vel[...,:2])
        if self.hand:
            clipped,vx = xy,vel[...,:2]
        z = FLOOR-lo[...,2:]
        vz = torch.where(target[...,2:]<z,vel[...,2:].clamp_min(0.),vel[...,2:])
        result = (torch.cat((clipped,torch.maximum(target[...,2:],z)),-1),next_R,
                  torch.cat((vx,vz),-1),momentum)
        if not diagnostics:
            return result
        F,j = residual(x,*args)
        start,_ = residual(x*0,*args)
        norm = lambda q:q.square().sum((1,2)).sqrt()
        pair = (dot(normal,j).reshape(len(p),-1,4)[:,self.n:self.n+len(self.i)]>1.e-7)
        return result,dict(**counts,initial=norm(start),residual=norm(F),pair_points=pair.sum((1,2)),
                           multi_pairs=(pair.sum(-1)>1).sum(1))
