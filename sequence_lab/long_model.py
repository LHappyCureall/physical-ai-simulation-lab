"""Causal, shared-body readout over two independently evolving 6-DOF forecasts."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 24
INPUTS = 20


def dot(a, b):
    return (a*b).sum(-1, keepdim=True)


def norm(x):
    return x.norm(dim=-1, keepdim=True)


def features(a, b, initial, z, impulse):
    """Convert [world, time, body, d] to [world*body, time, d].

    Features use current and past expert poses only. The contact proxy is the
    nearest predicted body-center distance. Quaternion signs carry no information.
    """
    worlds, ticks, n, d = a.shape
    if (d != 7 or n < 2 or ticks < 1 or b.shape != a.shape or initial.shape != (worlds, n, 7)
            or z.shape != (worlds, n, 8) or impulse.shape != (worlds, ticks, n, 3)):
        raise ValueError('Mismatched expert paths or observations')
    mass_mu = z[:, None, :, :2].expand(-1, ticks, -1, -1)
    elapsed = torch.arange(1, ticks+1, dtype=a.dtype, device=a.device).view(1, ticks, 1, 1)
    fields = [mass_mu, torch.log1p(.1*elapsed).expand(worlds, -1, n, -1)/4.,
              norm(impulse[..., :2])/.15, impulse[..., 2:]/.24,
              norm(a[..., :3]-b[..., :3])/.15, 1.-dot(a[..., 3:], b[..., 3:]).square(),
              dot(a[..., :2]-b[..., :2], impulse[..., :2])/.02]
    for expert in (a, b):
        old = torch.cat((initial[:, None], expert[:, :-1]), 1)
        p = expert[..., :3]
        delta = p-old[..., :3]
        gap = torch.cdist(p, p).masked_fill(torch.eye(n, device=a.device, dtype=torch.bool),
                                            float('inf')).amin(-1, keepdim=True)
        fields.extend((norm(p[..., :2])/.3, p[..., 2:]/.1, norm(delta)/.06,
                       1.-dot(expert[..., 3:], old[..., 3:]).square(),
                       dot(p[..., :2], delta[..., :2])/.012, gap/.20))
    return flatten(torch.cat(fields, -1).clamp(-4., 4.))


def flatten(x):
    return x.transpose(1, 2).flatten(0, 1).contiguous()


def combine(a, b, output):
    """Normalized shortest-arc blend, plus a bounded horizontal correction.

    The arena is centered at (0, 0). Multiplying by the disagreement factor
    makes the readout reproduce identical expert predictions exactly.
    """
    p, q = a[..., :3], a[..., 3:]
    other = b[..., 3:]
    cosine = dot(q, other)
    # At a relative angle of exactly pi both arcs are shortest. Break that
    # tie without letting q versus -q affect the reported physical pose.
    def hemisphere(x):
        return x.gather(-1, x.abs().argmax(-1, keepdim=True)).sign()

    sign = torch.where(cosine == 0., hemisphere(q)*hemisphere(other), cosine.sign())
    x, r, gain = output.tanh().split(1, -1)
    mid = torch.lerp(p, b[..., :3], .5+.5*x)
    spread = (norm(p-b[..., :3])/.12).clamp_max(1.)
    xy = mid[..., :2]*(1.+.25*gain*spread)
    rot = F.normalize(torch.lerp(q, sign*other, .5+.5*r), dim=-1)
    return torch.cat((xy, mid[..., 2:], rot), -1)


class Fusion(nn.Module):
    """The matched control resets the very same GRU at every output frame."""
    def __init__(self, memory=True):
        super().__init__()
        self.memory = memory
        self.cell = nn.GRU(INPUTS, WIDTH, batch_first=True)
        self.head = nn.Linear(WIDTH, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, a, b, carry=None):
        if self.memory:
            h, carry = self.cell(x, carry)
        else:
            h = self.cell(x.reshape(-1, 1, INPUTS))[0].reshape(*x.shape[:-1], WIDTH)
            carry = None
        return combine(a, b, self.head(h)), carry


def cost(prediction, truth):
    """Mean normalized position and smooth geodesic error in radians."""
    p = norm(prediction[..., :3]-truth[..., :3])
    cosine = dot(prediction[..., 3:], F.normalize(truth[..., 3:], dim=-1)).abs().clamp_max(1.)
    sine = (1.-cosine.square()+1.e-6).sqrt()
    return (10.*p+2.*torch.atan2(sine, cosine)).mean()
