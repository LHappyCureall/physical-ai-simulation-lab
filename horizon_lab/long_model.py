"""V39/V40 causal SO(3) correction from open-loop trajectories and swept contacts."""
import math

import torch
from torch import nn
from torch.nn.functional import normalize

from sequence_lab.long_model import dot, flatten, norm

WIDTH = 32
LOCAL, INTERACTION = 27, 14
MAX_RAD = math.pi/3


def conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def product(a, b):
    """Quaternion composition in XYZW convention."""
    u, r = a[..., :3], a[..., 3:]
    v, s = b[..., :3], b[..., 3:]
    return torch.cat((r*v+s*u+torch.linalg.cross(u, v), r*s-dot(u, v)), -1)


def principal(q):
    # Both signs must yield the same principal logarithm, including a pi tie.
    w = q[..., 3:]
    axis = q.gather(-1, q.abs().argmax(-1, keepdim=True))
    return q*torch.where(w == 0., axis, w).sign()


def logarithm(q):
    u = principal(q)
    sine = norm(u[..., :3])
    return (2.*torch.atan2(sine, u[..., 3:])/sine.clamp_min(1.e-9))*u[..., :3]


def exponential(vector):
    half = .5*norm(vector)
    return torch.cat((.5*torch.sinc(half/math.pi)*vector, torch.cos(half)), -1)


def local(q, v):
    """Express a world vector in the reference body's coordinates."""
    return product(product(conjugate(q), torch.cat((v, torch.zeros_like(v[..., :1])), -1)), q)[..., :3]


def swept(previous, current, q):
    """Summarize plausible neighbors over the last predicted 100 ms segment.

    Edges point toward other centers. Closeness, direction and orbital motion
    are contact proxies. No event labels, true radii or measured impulses enter.
    """
    n = previous.shape[-2]
    d0 = previous.unsqueeze(-3)-previous.unsqueeze(-2)
    delta = current.unsqueeze(-3)-current.unsqueeze(-2)-d0
    tau = (-dot(d0, delta)/dot(delta, delta).clamp_min(1.e-10)).clamp(0., 1.)
    nearest = d0+tau*delta
    weight = ((.16-norm(nearest))/.08).clamp(0., 1.)
    weight = weight.masked_fill(torch.eye(n, device=q.device, dtype=torch.bool)[..., None], 0.)
    count = weight.sum(-2)
    unit = normalize(nearest, dim=-1)
    moment = torch.linalg.cross(unit, delta)/.08
    aggregate = (torch.cat((unit, moment), -1)*weight).sum(-2)/count.clamp_min(1.)
    return torch.cat((count, local(q, aggregate[..., :3]), local(q, aggregate[..., 3:])), -1)


def preprocess(a, b, initial, z, force, hz):
    """Produce [world*body, time, d] batches, with t=0 excluded from outputs."""
    worlds, ticks, n, d = a.shape
    if (d != 7 or n < 2 or ticks < 1 or b.shape != a.shape or initial.shape != (worlds, n, 7)
            or z.shape != (worlds, n, 8) or hz not in (60, 120)
            or force.shape != (worlds, ticks*(hz//10), n, 3)):
        raise ValueError('Expected two trajectories and complete 100 ms force bins')
    a, b, initial, z, force = (torch.as_tensor(x, dtype=torch.float32)
                                for x in (a, b, initial, z, force))
    impulse = force.reshape(worlds, ticks, hz//10, n, 3).sum(2)/hz
    p, r = normalize(a[..., 3:], dim=-1), normalize(b[..., 3:], dim=-1)
    p, r = principal(p), principal(r)
    mid = normalize(p+r*torch.where(dot(p, r) < 0, -1., 1.), dim=-1)
    gravity = torch.zeros_like(a[..., :3])
    gravity[..., 2] = 1.
    t = torch.arange(1, ticks+1, dtype=a.dtype).view(1, ticks, 1, 1)
    fields = [z[:, None, :, :2].expand(-1, ticks, -1, -1),
              torch.log1p(.1*t).expand(worlds, -1, n, -1)/4.,
              local(mid, gravity), local(mid, impulse)/.2,
              logarithm(product(conjugate(mid), r)),
              local(mid, a[..., :3]-b[..., :3])/.15]
    edges = []
    for expert in (a, b):
        old = torch.cat((initial[:, None], expert[:, :-1]), 1)
        delta = logarithm(product(expert[..., 3:], conjugate(old[..., 3:])))
        fields.extend((local(mid, delta), local(mid, expert[..., :3]-old[..., :3])/.08))
        edges.append(swept(old[..., :3], expert[..., :3], mid))
    return flatten(torch.cat(fields+edges, -1).clamp(-4., 4.)), flatten(mid)


class AngularResidual(nn.Module):
    """Right-multiply by Exp of a bounded tangent vector in body coordinates."""
    def __init__(self, edges=True):
        super().__init__()
        self.edges = edges
        self.gru = nn.GRU(LOCAL+INTERACTION, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, mid, hidden=None):
        if not self.edges:
            features = torch.cat((features[..., :LOCAL], torch.zeros_like(features[..., LOCAL:])), -1)
        x, hidden = self.gru(features, hidden)
        delta = self.head(x)
        tangent = MAX_RAD*delta/(1.+dot(delta, delta)).sqrt()
        return normalize(product(mid, exponential(tangent)), dim=-1), hidden


def angles(predicted, truth):
    """Smoothed SO(3) geodesic in radians, with bounded slope near agreement."""
    q = product(conjugate(predicted), truth)
    return 2.*torch.atan2((dot(q[..., :3], q[..., :3])+1.e-8).sqrt(), q[..., 3:].abs())
