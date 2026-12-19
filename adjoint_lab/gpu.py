"""Graph-replayed batched implicit contacts and discrete trajectory adjoints.

The forward beam retains only four physical state tensors per tick. Backward
recomputes the local contact solve, differentiating its residual at the
computed root. No graph spans a stroke and no derivatives of PCG are stored.
"""
from time import perf_counter
import numpy as np
import torch

from coupled_lab.engine import Engine
from coupled_lab.planner import PROB
from implicit_lab.planner import LIMIT, ALPHA
from pose_lab.geometry import PADDLE
from pose_lab.protocol import Z
from recursive_lab.model import inputs, network, poses

TICKS = 60
WIDTH = 20
SCENARIOS = len(PROB)


def trajectory(commands):
    """Differentiable pose_lab.protocol.path. Shape [stroke, tick, xyz]."""
    t = torch.arange(TICKS+1, device=commands.device, dtype=commands.dtype)/TICKS
    start, end = commands[:, None, :2], commands[:, None, 2:4]
    duration = commands[:, 4:5]
    phase = (t/duration).clamp(0., 1.)
    lift = ((t-duration)/.16).clamp(0., 1.)
    z = Z+(.19-Z)*lift.square()*(3-2*lift)
    xy = start+(end-start)*(.5-.5*torch.cos(torch.pi*phase)).unsqueeze(-1)
    curve = torch.cat((xy, z.unsqueeze(-1)), -1)
    return torch.stack((curve[:, :-1], TICKS*curve.diff(dim=1)), 2)


def endpoint_loss(xy, goal, origin, desired):
    """Joint objective with discrete assignment and clearance frozen locally."""
    prob = xy.new_tensor(PROB)
    target = (xy[-1, :, 0]-goal).norm(dim=-1)
    placement = (xy[-1, :, 1:]-desired).norm(dim=-1).sum(-1)
    drift = (xy[:, :, 1:]-origin[None, None, 1:]).norm(dim=-1).amax((0, 2))
    order = drift.argsort(descending=True, stable=True)
    weight = prob[order]
    tail = torch.minimum(weight, (1.-ALPHA-weight.cumsum(0)+weight).clamp_min(0.))
    cvar = (tail*drift[order]).sum()/(1.-ALPHA)
    return prob@(target+.36*placement)+1.20*torch.relu(cvar-LIMIT)


def _capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, capture_error_mode='thread_local'):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, output


def _copy(buffers, values):
    for dest, value in zip(buffers, values, strict=True):
        dest.copy_(value)


class Step:
    """One static CUDA graph for all beam lanes, or one selected queue's VJP."""
    def __init__(self, layout, net, reverse):
        batch = SCENARIOS if reverse else WIDTH*SCENARIOS
        n = len(layout)
        x = np.zeros((batch, n, 7))
        x[..., 0] = .4+.12*np.arange(n)
        x[..., 2], x[..., 6] = Z, 1.
        state, shape = inputs(x, layout, np.zeros((1, n, 8)))
        device = lambda xs: tuple(v.contiguous().cuda() for v in xs)
        self.state, self.shape = device(state), device(shape)
        self.tool = torch.zeros(2, batch, 3, dtype=torch.float64, device='cuda')
        force = torch.zeros_like(self.state[0])
        engine = Engine(n, 'cuda', torch.float64, hand=True)
        engine.tool_size = self.tool.new_tensor(PADDLE)*.5
        self.cot = tuple(torch.zeros_like(v) for v in self.state)
        if reverse:
            for v in (*self.state, self.tool):
                v.requires_grad_()

        def run():
            with torch.set_grad_enabled(reverse):
                result = engine.step(self.state, force, self.shape, net, mode='adaptive', tool=self.tool)
                if reverse:
                    return torch.autograd.grad(result, (*self.state, self.tool), self.cot)
                _copy(self.state, result)
        # CUDA replays raw addresses. Keep even read-only indexing tensors alive.
        self.engine, self.force = engine, force
        self.graph, self.output = _capture(run)


class Runner:
    """A single-stream runner. Reuse the same buffers across MPC decisions."""
    def __init__(self, layout, weights):
        torch.cuda.synchronize()
        start = perf_counter()
        self.net = network(weights).cuda().requires_grad_(False)
        self.n = len(layout)
        self.cells = max(map(len, layout))
        self.fwd = Step(layout, self.net, False)
        mid = perf_counter()
        self.rev = Step(layout, self.net, True)
        self.timings = dict(forward_ms=1000*(mid-start), backward_ms=1000*(perf_counter()-mid))
        self.record = False
        self.tapes = []

    @torch.no_grad()
    def predict(self, states, commands, layout, points, weights):
        count, scenarios, n, _ = states.shape
        if (not 1 <= count <= WIDTH or scenarios != SCENARIOS or n != self.n
                or self.cells != max(map(len, layout)) or commands.shape != (count, 5)):
            raise ValueError('Invalid batch dimensions for captured graph')
        ids = np.arange(WIDTH) % count
        s = states[ids].reshape(-1, n, 7)
        state, shape = inputs(s, layout, np.tile(points, (WIDTH, 1, 1)))
        step = self.fwd
        _copy(step.state, state)
        _copy(step.shape, shape)
        curve = trajectory(torch.tensor(commands[ids], device='cuda', dtype=torch.float64))
        tool = curve.permute(1, 2, 0, 3).repeat_interleave(scenarios, dim=2)
        if self.record:
            tape = tuple(v.new_empty((TICKS, *v.shape)) for v in step.state)
            self.tapes.append((commands, states, tape, tool))
        for k in range(TICKS):
            if self.record:
                for slot, value in zip(tape, step.state):
                    slot[k].copy_(value)
            step.tool.copy_(tool[k])
            step.graph.replay()
        p, r = (v[:count*scenarios].cpu().numpy() for v in step.state[:2])
        end = poses(p, r).reshape(states.shape)
        if not np.isfinite(end).all():
            raise ArithmeticError('Nonfinite GPU trajectory')
        return end

    def gradient(self, queue, endpoints, goal, origin, desired):
        # Evaluate the small terminal loss on CPU, keeping one cotangent per
        # material hypothesis and per stroke. Endpoints are [sigma,H,body,7].
        cmd = torch.tensor(queue, dtype=torch.float64, requires_grad=True)
        xy = torch.tensor(endpoints.transpose(1, 0, 2, 3)[..., :2], requires_grad=True)
        loss = endpoint_loss(xy, *map(torch.as_tensor, (goal, origin[:, :2], desired)))
        seeds = torch.autograd.grad(loss, xy)[0].cuda()
        step = self.rev
        cot = step.cot
        with torch.no_grad():
            _copy(step.shape, (v[:SCENARIOS] for v in self.fwd.shape))
            for v in cot:
                v.zero_()
            du = step.tool.new_empty((len(queue), TICKS, *step.tool.shape))
            for h in reversed(range(len(queue))):
                commands, states, tape, tool = self.tapes[h]
                match = np.all(commands == queue[h], axis=1)
                if h:
                    match &= np.all(states == endpoints[:, h-1], axis=(1, 2, 3))
                i = np.flatnonzero(match)[0]
                lanes = slice(i*SCENARIOS, (i+1)*SCENARIOS)
                # The next stroke starts from rest with the preceding p and R.
                cot[0][..., :2].add_(seeds[h])
                cot[2].zero_()
                cot[3].zero_()
                for k in reversed(range(TICKS)):
                    _copy(step.state, (v[k, lanes] for v in tape))
                    step.tool.copy_(tool[k, :, lanes])
                    step.graph.replay()
                    _copy(cot, step.output[:4])
                    du[h, k].copy_(step.output[4])
        return torch.autograd.grad(trajectory(cmd), cmd, du.sum(3).cpu())[0].numpy()
