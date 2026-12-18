"""Compliant Coulomb-cone contact in mass-normalized velocity coordinates.

B maps normalized twists to point velocities, u includes gap stabilization.
Minimize ||x||²/2 + sum_c w_c ||P_c(-u_c - B_c x)||²/2.
At stationarity x = B.T @ j, with j_c = w_c P_c(-u_c - B_c x).
The derivative of a cone projection is symmetric PSD within a branch.
"""
import torch


def dot(a,b):
    return (a*b).sum(-1,keepdim=True)


def cone(y,n,mu,eye=None):
    """Euclidean projection onto ||t|| <= mu * normal and its spatial derivative."""
    a = dot(y,n)
    t = y-a*n
    radius = torch.sqrt(dot(t,t).clamp_min(1.e-24))
    axis = t/radius
    scale = 1./(1.+mu.square())
    height = (a+mu*radius).clamp_min(0.)*scale
    direction = n+mu*axis
    inside = radius<=mu*a
    result = torch.where(inside,y,height*direction)
    if eye is None:
        return result
    def outer(x):
        return x.unsqueeze(-1)*x.unsqueeze(-2)
    slide = ((height>0)*scale).unsqueeze(-1)*outer(direction)
    transverse = eye-outer(n)-outer(axis)
    slide = slide+(mu*height/radius).clamp_max(1.).unsqueeze(-1)*transverse
    return result,torch.where(inside.unsqueeze(-1),eye,slide)


def pcg(H,rhs,iterations,scaled=True):
    """Independent CG coefficients per world, shared device kernels across worlds."""
    d = H.diagonal(dim1=-2,dim2=-1).unsqueeze(-1).reciprocal() if scaled else 1.
    x = torch.zeros_like(rhs)
    r = rhs
    p = r*d
    rz = (r*p).sum(1,keepdim=True)
    for k in range(iterations):
        Hp = H@p
        alpha = rz/(p*Hp).sum(1,keepdim=True).clamp_min(1.e-26)
        x = x+alpha*p
        if k+1<iterations:
            r = r-alpha*Hp
            z = r*d
            new = (r*z).sum(1,keepdim=True)
            p = z+(new/rz.clamp_min(1.e-26))*p
            rz = new
    return x


def residual(x,B,u,n,mu,w,identity=None,eye=None):
    y = -u-(B@x).reshape_as(u)
    if identity is None:
        j = w*cone(y,n,mu)
        return x-B.transpose(1,2)@j.flatten(1).unsqueeze(-1),j
    projection,deriv = cone(y,n,mu,eye)
    j = w*projection
    grad = x-B.transpose(1,2)@j.flatten(1).unsqueeze(-1)
    dB = (w.unsqueeze(-1)*deriv)@B.reshape(*u.shape,-1)
    H = identity+B.transpose(1,2)@dB.flatten(1,2)
    return grad,H,j


@torch.no_grad()
def minimize(B,u,n,mu,w,newton,krylov,scaled):
    batch,rows,rank = B.shape
    x = B.new_zeros(batch,rank,1)
    eye = torch.eye(3,device=B.device,dtype=B.dtype)
    identity = torch.eye(rank,device=B.device,dtype=B.dtype)
    factors = torch.arange(4,device=B.device,dtype=B.dtype)
    alpha = torch.where(factors==3,0.,2.**(-factors))
    for _ in range(newton):
        r,H,_ = residual(x,B,u,n,mu,w,identity,eye)
        delta = pcg(H,r,krylov,scaled)
        # A small parallel line search includes rejecting a step. Compare
        # against the original potential, not just the linearized system.
        trials = x-delta*alpha
        y = -u[:,None]-(B@trials).transpose(1,2).reshape(batch,4,-1,3)
        proj = cone(y,n[:,None],mu[:,None])
        values = trials.square().sum(1)+(w[:,None]*proj.square()).sum((-1,-2))
        best = values.argmin(1)[:,None,None]
        x = trials.gather(-1,best.expand(-1,rank,-1))
    return x


class Implicit(torch.autograd.Function):
    """IFT adjoint at the computed root, holding the active features fixed."""
    @staticmethod
    def forward(ctx,B,u,n,mu,w,newton,krylov,scaled):
        x = minimize(B,u,n,mu,w,newton,krylov,scaled)
        ctx.save_for_backward(x,B,u,n,mu,w)
        return x

    @staticmethod
    def backward(ctx,gradient):
        x,B,u,n,mu,w = ctx.saved_tensors
        identity = torch.eye(B.shape[2],device=B.device,dtype=B.dtype)
        eye = torch.eye(3,device=B.device,dtype=B.dtype)
        _,H,_ = residual(x.detach(),B,u,n,mu,w,identity,eye)
        # A direct batched SPD adjoint is affordable for 24 training unknowns.
        chol,info = torch.linalg.cholesky_ex(H)
        first = torch.linalg.solve_triangular(chol,gradient,upper=False)
        adjoint = torch.linalg.solve_triangular(chol.transpose(1,2),first,upper=True)
        with torch.enable_grad():
            inputs = tuple(q.detach().requires_grad_(True) for q in (B,u,n,mu,w))
            F,_ = residual(x.detach(),*inputs)
            gradients = torch.autograd.grad(F,inputs,-adjoint)
        return *gradients,None,None,None


def solve(B,u,n,mu,w,newton=3,krylov=5,scaled=True):
    if torch.is_grad_enabled() and any(t.requires_grad for t in (B,u,n,mu,w)):
        return Implicit.apply(B,u,n,mu,w,newton,krylov,scaled)
    return minimize(B,u,n,mu,w,newton,krylov,scaled)
