"""Planar, action-conditioned graph dynamics for a variable number of spheres.

The edge network is shared over unordered pairs. It learns contact occurrence,
normal impulse magnitude and impact time. Free flight and wall bounces are
analytic. Opposite edge messages conserve momentum before wall correction.
"""
import torch
from torch import nn

DT = 1/30


def geometry(state, previous, attrs, action):
    p = state[..., :2]
    m, r = attrs.unbind(-1)
    v = state[..., 2:] + action / m[...,None]
    i, j = torch.triu_indices(p.shape[1], p.shape[1], offset=1, device=p.device)
    d, u = p[:,j]-p[:,i], v[:,j]-v[:,i]
    radii = r[:,i]+r[:,j]
    speed2 = (u*u).sum(-1).clamp_min(1e-9)
    du = (d*u).sum(-1)
    nearest = (-du/speed2).clamp(0., DT)
    dist = torch.linalg.vector_norm(d,dim=-1)
    miss = torch.linalg.vector_norm(d + nearest[...,None]*u,dim=-1) - radii
    # Broad phase includes near misses and contacts. No future poses enter here.
    active = (miss < .018) & (du < 0)
    b, k = active.nonzero(as_tuple=True)
    i,j = i[k], j[k]
    rr = radii[b,k]
    gap = dist[b,k]-rr
    delta,rel = d[b,k],u[b,k]
    radial = -du[b,k]/dist[b,k].clamp_min(1e-6)
    tangent2 = speed2[b,k]-radial.square()
    # Head-on collisions have zero tangent. Avoid sqrt'(0) during unrolling.
    tangential = torch.where(tangent2 > 0, tangent2.clamp_min(1e-20).sqrt(), 0.)
    reduced = (1/m[b,i]+1/m[b,j]).reciprocal()
    history = previous[...,2:] - state[...,2:]
    change = torch.linalg.vector_norm(history[b,i]-history[b,j],dim=-1)
    features = torch.stack((miss[b,k]*100, gap*30, radial, tangential,
                            rr*10, reduced*10, change, nearest[b,k]/DT),-1)
    return p, v, m, r, b, i, j, features, delta, rel, reduced


def reflect(p, v, r):
    extent = .6 - r[...,None]
    sign = p.sign()
    outside = p.abs() - extent
    bounce = (outside > 0) & (sign*v > 0)
    pos = torch.where(bounce, sign*(extent-.8*outside), p)
    return torch.cat((torch.minimum(extent,torch.maximum(-extent,pos)),
                      torch.where(bounce,-.8*v,v)), -1)


class ImpulseGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(8,48), nn.SiLU(), nn.Linear(48,48),
                                  nn.SiLU(), nn.Linear(48,3))

    def forward(self, state, previous, attrs, action):
        p,v,m,r,b,i,j,feat,d,u,reduced = geometry(state,previous,attrs,action)
        logit, gain, when = self.edge(feat).unbind(-1)
        tau = when.sigmoid()
        normal = nn.functional.normalize(d + u*(DT*tau[:,None]),dim=-1)
        closing = (-(normal*u).sum(-1)).clamp_min(0)
        impulse = (logit > 0) * gain.sigmoid()*2*reduced*closing
        message = normal*impulse[:,None]
        shift = DT*(1-tau[:,None])*message
        both = torch.cat((shift,message),-1)
        dv = torch.zeros_like(state)
        dv.index_put_((b,i), -both/m[b,i,None], accumulate=True)
        dv.index_put_((b,j), both/m[b,j,None], accumulate=True)
        return reflect(p+DT*v+dv[...,:2], v+dv[...,2:], r)


@torch.no_grad()
def rollout(model, initial, attrs, action):
    """Only the initial state and known future impulses are given at test time."""
    previous = state = initial
    states = [state]
    for impulse in action.unbind(1):
        if model is None:
            v = state[...,2:] + impulse/attrs[...,0:1]
            next_state = reflect(state[...,:2]+DT*v,v,attrs[...,1])
        else:
            next_state = model(state, previous, attrs, impulse)
        states.append(next_state)
        previous, state = state, next_state
    return torch.stack(states,dim=1)
