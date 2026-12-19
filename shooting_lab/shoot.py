"""Parallel multiple shooting of one or two settled pushes on CUDA.

Independent stage states share a physical action across all five material
hypotheses. A scaled continuity constraint joins the stages. Final evaluation
always reintegrates the original initial condition without an intermediate reset
to a free optimization variable.
"""
import numpy as np
import torch
from adjoint_lab.gpu import _capture
from .surrogate import pack_layout, planar, network
from coupled_lab.planner import PROB

N = 16
M = len(PROB)
STEPS = 4


def precondition(g, v, moment):
    """Inverse diagonal plus rank-one block on each four-coordinate stroke.

    D approximates RMS sensitivity and the outer product penalizes repeatedly
    moving in the same high-curvature direction. Apply via Sherman-Morrison.
    """
    diag = (v+.000002**2).sqrt()+.00025
    d, b = g/diag, moment/diag
    return d-b*(moment*d).sum(-1, keepdim=True)/(.004+(moment*b).sum(-1, keepdim=True))


def commands(start, x):
    # Parameterize the start relative to the central hypothesis only.
    cx, cy = start[..., 0, 0, :2].unbind(-1)
    end, offset, side, duration = x.unbind(-1)
    begin = (cx-.086).clamp(.30, .608)
    y = (cy+offset).clamp(-.115, .115)
    finish = torch.maximum(begin+.035, (cx+end).clamp_max(.643))
    return torch.stack((begin, y, finish, (y+side).clamp(-.115, .115), duration), -1)


def seeds(obs, goal, h, previous):
    """Seed 16 independent queues with straight, short and lateral pushes."""
    lateral = np.array([[0., 0.], [-.013, .018], [.013, -.018], [-.007, -.022], [.007, .022]])
    move = (goal-obs[0, :2])/h
    base = np.zeros((h, N, 4))
    for k in range(h):
        shifts = np.repeat([-.019, 0., .016], 5)
        if k:
            shifts = -shifts
        base[k, :15, 0] = np.clip(move[0]-.052+shifts, -.041, .045)
        base[k, :15, 1:3] = np.tile(lateral, (3, 1))*(-1 if k else 1)
        base[k, :15, 2] = np.clip(base[k, :15, 2]+np.clip(move[1], -.015, .015), -.030, .030)
        base[k, :15, 3] = np.repeat([.46, .43, .40], 5)
        base[k, 15] = [-.039, 0., 0., .46]
    if previous is not None:
        # Re-anchor a shifted feasible continuation to the measured RGB-D pose.
        x0, y0, x1, y1, duration = previous[0]
        base[0, 15] = [np.clip(x1-x0-.086, -.041, .045),
                       np.clip(y0-previous[1], -.019, .019), np.clip(y1-y0, -.030, .030), duration]
    return base


class ShootingGraph:
    def __init__(self, h, net):
        self.net, self.h = net, h
        new = lambda *size: torch.zeros(*size, device='cuda', dtype=torch.float32)
        vec = lambda x: torch.as_tensor(x, device='cuda', dtype=torch.float32)
        self.start, self.origin, self.goal = new(N, M, 3, 3), new(3, 2), new(2)
        self.z, self.cells = new(M, 2), new(3, 7, 2)
        self.u = new(h, N, 4)
        self.pre = new(1)
        self.d, self.scale = vec([.009, .005, .008, .024]), vec([1., 1., .025])
        self.lo = vec([-.041, -.019, -.030, .34])
        self.hi = vec([.045, .019, .030, .46])
        self.p = vec(PROB)
        self.problem, self.result = _capture(self.solve)

    def transition(self, start, u):
        # start [stage, candidate, hypothesis, object, pose component]
        cmd = commands(start, u)
        a = cmd.unsqueeze(-2).expand(-1, -1, M, -1)
        cells = self.cells.expand(a.numel()//5, -1, -1, -1)
        z = self.z.expand(a.shape[0], a.shape[1], -1, -1)
        end = self.net(start.reshape(-1, 3, 3), a.reshape(-1, 5), cells, z.reshape(-1, 2))
        return end.reshape_as(start), cmd

    def solve(self):
        u = self.u
        repeat = self.start.unsqueeze(0)
        # Independent internal state at each scenario's guessed midpoint.
        middle = .5*(self.start[:, :, :1, :2]+self.goal)
        target = torch.cat((middle, self.start[:, :, :1, 2:]), -1)
        knot = torch.cat((target, self.start[:, :, 1:]), -2)
        dual = torch.zeros_like(knot)
        m, v = torch.zeros_like(u), torch.zeros_like(u)
        gaps = []
        for k in range(STEPS):
            x = u.detach().requires_grad_()
            y = knot.detach().requires_grad_()
            starts = torch.stack((self.start, y)) if self.h == 2 else repeat
            end, _ = self.transition(starts, x)
            diff = end[-1, :, :, 0, :2]-self.goal
            drift = end[..., 1:, :2]-self.origin[1:]
            # Smooth surrogate. The exact placement and discrete CVaR are
            # recomputed on the dynamically feasible rollout before execution.
            norm = lambda d: (d.square().sum(-1)+.002**2).sqrt()
            err = norm(diff)@self.p
            moved = norm(drift)
            tail = moved.amax((0, 2, 3))
            loss = err+.36*(moved[-1].sum(-1)@self.p)+1.2*(tail-.020).relu()
            if self.h == 2:
                residual = (end[0]-y)*self.scale
                rho = 18.+12.*k
                loss = loss+((dual*residual+.5*rho*residual.square()).sum((-1, -2))@self.p)
                gaps.append(norm_xy(residual))
                # Stage-local discrete adjoints, including continuity multipliers.
                gu, gy = torch.autograd.grad(loss.sum(), (x, y))
                with torch.no_grad():
                    dual = (dual+.4*rho*residual).clamp(-.8, .8)
                    adjust = gy/(rho*self.p[None, :, None, None]*self.scale.square())
                    bound = .014/self.scale
                    knot = y-.68*adjust.clamp(-bound, bound)
            else:
                gu, = torch.autograd.grad(loss.sum(), (x,))
            with torch.no_grad():
                g = gu*self.d
                m, v = .5*m+.5*g, .5*v+.5*g.square()
                raw = g/.005
                direction = self.pre*precondition(g, v, m)+(1.-self.pre)*raw
                direction = direction/direction.abs().amax(-1, keepdim=True).clamp_min(1.)
                u = (x-(1.-.18*k)*self.d*direction).clamp(self.lo, self.hi)
        # Recheck initial and updated candidates. Causal shooting from the
        # actual start enforces exact continuity for the accepted path.
        with torch.no_grad():
            options = torch.cat((self.u, u), 1)
            first, c = self.transition(repeat.repeat(1, 2, 1, 1, 1), options[:1])
            if self.h == 2:
                last, d = self.transition(first, options[1:])
                defect = norm_xy(first[0, N:]-knot)
                return torch.cat((first, last)), torch.cat((c, d)), torch.stack((gaps[0], defect))
            return first, c, c.new_zeros(2)

    @torch.no_grad()
    def search(self, obs, origin, goal, layout, points, previous, pre):
        src = (planar(obs), origin[:, :2], goal, points[:, 0, :2],
               pack_layout(layout), seeds(obs, goal, self.h, previous))
        for buf, a in zip((self.start, self.origin, self.goal, self.z, self.cells, self.u), src):
            buf.copy_(torch.as_tensor(a, dtype=buf.dtype))
        self.pre.fill_(float(pre))
        self.problem.replay()
        paths, queues, gap = (x.cpu().numpy().astype(float) for x in self.result)
        if not all(np.isfinite(x).all() for x in (paths, queues, gap)):
            raise RuntimeError('Nonfinite shooting result')
        xyz = np.zeros((*paths.shape[:-1], 7))
        xyz[..., :2], xyz[..., 2] = paths[..., :2], obs[:, 2]
        xyz[..., 5], xyz[..., 6] = np.sin(paths[..., 2]/2), np.cos(paths[..., 2]/2)
        return queues.transpose(1, 0, 2), xyz.transpose(1, 2, 0, 3, 4), gap


def norm_xy(d):
    return d[..., :2].norm(dim=-1).mean()*1000.


def build(weights):
    net = network(weights).cuda()
    return {h: ShootingGraph(h, net) for h in (1, 2)}
