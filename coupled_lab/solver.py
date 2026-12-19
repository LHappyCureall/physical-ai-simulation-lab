"""Body-block Newton–PCG for compliant cone contact.

The contact law, energy and spatial derivatives match V25. Each Jacobi block
retains all translation/rotation couplings of one body. Counts refer to live
worlds. Masked lanes still execute the same CUDA graph as unconverged lanes.
"""
import torch

from implicit_lab.solver import cone, residual, solve as scalar_solve


BUDGET = {'scalar': (3, 5), 'block': (3, 5), 'adaptive': (5, 6), 'tight': (7, 10)}


def _factor(H, eye):
    # I + B.T W DP B is SPD. Symmetrize roundoff before Cholesky. A failed
    # factorization on a finite input falls back to diagonal scaling per block.
    L, status = torch.linalg.cholesky_ex((H+H.transpose(-1, -2))*.5)
    diagonal = H.diagonal(dim1=-2, dim2=-1).clamp_min(1.).sqrt()
    return torch.where((status == 0)[..., None, None], L, diagonal.unsqueeze(-1)*eye)


def inverse_blocks(H):
    """Extract H_bb and form H_bb^-1 = L_b^-T L_b^-1 once per Newton step."""
    batch, rank, _ = H.shape
    blocks = H.reshape(batch, rank//6, 6, rank//6, 6)
    blocks = blocks.diagonal(dim1=1, dim2=3).movedim(-1, 1)
    eye = torch.eye(6, dtype=H.dtype, device=H.device)
    L = _factor(blocks, eye)
    inverse = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False)
    return inverse.transpose(-1, -2)@inverse


def _norm2(x):
    return x.square().sum(1, keepdim=True)


def pcg(H, rhs, iterations, active=None, eta=None):
    """Solve H d = rhs. Optional forcing criterion uses the Euclidean residual."""
    inverse = inverse_blocks(H)
    def apply(r):
        return (inverse@r.reshape(len(r), -1, 6, 1)).reshape_as(r)
    x = torch.zeros_like(rhs)
    r = rhs
    p = apply(r)
    rz = (r*p).sum(1, keepdim=True)
    if eta is not None:
        limit = eta.square()*_norm2(rhs)
        count = torch.zeros_like(active, dtype=torch.long)
    for k in range(iterations):
        Hp = H@p
        alpha = rz/(p*Hp).sum(1, keepdim=True).clamp_min(1.e-26)
        if eta is not None:
            alpha = torch.where(active, alpha, 0.)
            count = count+active
        x = x+alpha*p
        if k+1 < iterations:
            r = r-alpha*Hp
            z = apply(r)
            new = (r*z).sum(1, keepdim=True)
            p = z+(new/rz.clamp_min(1.e-26))*p
            rz = new
            if eta is not None:
                active = active & (_norm2(r) > limit)
    return x, count if eta is not None else None


@torch.no_grad()
def _minimize(B, u, n, mu, w, mode):
    batch, _, rank = B.shape
    outer, inner = BUDGET[mode]
    adaptive = mode == 'adaptive'
    x = B.new_zeros(batch, rank, 1)
    eye = torch.eye(3, device=B.device, dtype=B.dtype)
    identity = torch.eye(rank, device=B.device, dtype=B.dtype)
    powers = torch.arange(4, device=B.device, dtype=B.dtype)
    alpha = torch.where(powers == 3, 0., 2.**(-powers))
    if adaptive:
        used = torch.zeros((batch, 1, 1), dtype=torch.long, device=B.device)
        work = torch.zeros_like(used)
    for k in range(outer):
        F, H, _ = residual(x, B, u, n, mu, w, identity, eye)
        if adaptive:
            norm = _norm2(F).sqrt()
            if k == 0:
                base = norm.clamp_min(1.e-6)
            ratio = norm/base
            active = ratio > .001
            eta = (.08*ratio.sqrt()).clamp(.002, .08)
            delta, count = pcg(H, F, inner, active, eta)
            used = used+active
            work = work+count
        else:
            delta, _ = pcg(H, F, inner)

        # A zero step protects the original potential even for an inexact step.
        trials = x-delta*alpha
        y = -u[:, None]-(B@trials).transpose(1, 2).reshape(batch, 4, -1, 3)
        projection = cone(y, n[:, None], mu[:, None])
        values = trials.square().sum(1)+(w[:, None]*projection.square()).sum((-1, -2))
        index = values.argmin(1)[:, None, None]
        x = trials.gather(-1, index.expand(-1, rank, -1))
    counts = (used.flatten(), work.flatten()) if adaptive else None
    return x, counts


class _Root(torch.autograd.Function):
    """Implicit adjoint at the computed root, with fixed active features."""
    @staticmethod
    def forward(ctx, x, B, u, n, mu, w):
        ctx.save_for_backward(x, B, u, n, mu, w)
        return x

    @staticmethod
    def backward(ctx, gradient):
        x, B, u, n, mu, w = ctx.saved_tensors
        eye = torch.eye(3, dtype=x.dtype, device=x.device)
        identity = torch.eye(B.shape[2], dtype=x.dtype, device=x.device)
        _, H, _ = residual(x, B, u, n, mu, w, identity, eye)
        L = _factor(H, identity)
        y = torch.linalg.solve_triangular(L, gradient, upper=False)
        adjoint = torch.linalg.solve_triangular(L.transpose(1, 2), y, upper=True)
        with torch.enable_grad():
            inputs = tuple(q.detach().requires_grad_(True) for q in (B, u, n, mu, w))
            F, _ = residual(x.detach(), *inputs)
            gradients = torch.autograd.grad(F, inputs, -adjoint)
        return None, *gradients


def solve(B, u, n, mu, w, mode='adaptive', diagnostics=False):
    """Return normalized twist corrections, optionally with per-world iteration counts."""
    if mode not in BUDGET or B.shape[-1] % 6:
        raise ValueError('Expected a known mode and six unknowns per rigid body')
    args = B, u, n, mu, w
    counts = None
    if mode == 'scalar':
        x = scalar_solve(*args)
    else:
        x, counts = _minimize(*args, mode)
        if torch.is_grad_enabled() and any(t.requires_grad for t in args):
            x = _Root.apply(x, *args)
    if not diagnostics:
        return x
    if counts is None:
        outer, inner = BUDGET[mode]
        used = torch.full((len(B),), outer, dtype=torch.long, device=B.device)
        counts = used, used*inner
    return x, dict(outer=counts[0], inner=counts[1])
