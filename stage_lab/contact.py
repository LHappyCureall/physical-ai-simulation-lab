"""V74 differentiable 3D patch contacts for a sliding, initially level polycube."""
import torch
from pose_lab.geometry import CELL,HEIGHT,PADDLE


def dot(a,b):
    return (a*b).sum(-1)


def patch(tiles,count,heading,front,offset,travel,parameters):
    """Project scanned tiles into space and build paddle and table constraints."""
    c,s = heading.cos(),heading.sin()
    R = torch.stack([c,s,-s,c],-1).reshape(-1,2,2)
    xy = tiles@R
    ok = torch.arange(tiles.shape[1],device=count.device)<count[:,None]
    side = torch.stack((-front[:,1],front[:,0]),-1)
    along = dot(xy,front[:,None])
    lateral = dot(xy,side[:,None])-dot(offset,side)[:,None]
    half = .5*CELL*dot(R,front[:,None]).abs().sum(-1)
    size = front.new_tensor(PADDLE[:2])*.5
    cross_gap = lateral.abs()-half[:,None]-dot(side.abs(),size)[:,None]
    entry = along-(half+dot(front.abs(),size)+dot(offset,front))[:,None]
    logit = (-entry-2.*cross_gap.relu())/.007
    weight = logit.masked_fill(~ok,-torch.inf).softmax(1)
    weight = weight*torch.sigmoid(-cross_gap/.003)*torch.sigmoid((travel[:,None]-entry)/.004)
    # Inertia per unit mass from equal cuboids and the parallel axis theorem.
    x,y = xy.unbind(-1)
    def mean(v):
        return (v*ok).sum(1)/count
    a = mean(y*y)+(CELL**2+HEIGHT**2)/12
    d = mean(x*x)+(CELL**2+HEIGHT**2)/12
    b = -mean(x*y)
    det = (a*d-b*b).clamp_min(1.e-12)
    iz = mean(x*x+y*y)+CELL**2/6
    zero = torch.zeros_like(a)
    inv = torch.stack((d/det,-b/det,zero,-b/det,a/det,zero,zero,zero,1/iz),1).reshape(-1,3,3)
    inv = inv/(1.+.24*parameters[0].tanh())
    h = torch.ones_like(x)[:,:,None]
    # Face and floor moment arms differ in height. Spin couples through the
    # off-diagonal inertia and both contact sets share a single rigid twist.
    r = torch.cat((torch.cat([xy-front[:,None]*half[:,None,None],
                   h*(.003+.004*parameters[1].tanh())],-1),
                   torch.cat([xy,-h*(HEIGHT*.5)],-1)),1)
    normal = torch.cat([torch.cat((h*front[:,None],h*0),2),
                        torch.cat((h.expand(-1,-1,2)*0,h),2)],1)
    return r,normal,torch.cat((weight,ok/count[:,None]),1),inv


def solve(r,n,weights,inv,speed,mu,parameters,steps=4):
    """Relaxed block Jacobi with a normal half-line and 2D Coulomb disks.

    Impulses are per unit mass. Return COM velocity, angular velocity, angular
    momentum per unit mass and the individual impulse vectors.
    """
    drive = speed*(1.+.25*parameters[2].tanh())
    wanted = n*drive[:,None,None]*(1.-n[:,:,2:])
    friction = mu*(1.+.35*parameters[3].tanh())
    v0 = torch.stack([speed*0,speed*0,speed*0-9.81/240],1)
    impulse = torch.zeros_like(r)
    def twist(j):
        spin = torch.linalg.cross(r,j).sum(1)
        return v0+j.sum(1),(inv@spin[:,:,None]).squeeze(-1),spin
    # Conservative block bound for the inverse effective mass.
    scale = .72*weights/(1.+dot(r,r)*inv.diagonal(dim1=1,dim2=2).amax(1)[:,None])
    for _ in range(steps):
        v,w,_ = twist(impulse)
        slip = wanted-v[:,None]-torch.linalg.cross(w[:,None],r)
        proposal = impulse+scale[:,:,None]*slip
        signed = dot(proposal,n)
        normal = signed.relu()
        tangent = proposal-n*signed[:,:,None]
        length = (dot(tangent,tangent)+1.e-16).sqrt()
        projection = (normal*friction[:,None]/length).clamp_max(1.)
        impulse = n*normal[:,:,None]+tangent*projection[:,:,None]
    return (*twist(impulse),impulse)
