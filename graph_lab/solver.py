"""Shared contact constraints, projected impulses and contact-graph inference."""
import numpy as np
from impact_lab.contacts import OFFSET, BOUNCE, features
from impact_lab.rollout import response


def proximity(p, attrs, limit):
    """Return mask of all near pair and wall constraints on the pre-step geometry."""
    i, j = np.triu_indices(p.shape[1], 1)
    r = attrs[..., 1]
    d = p[:, i]-p[:, j]
    pairs = (d*d).sum(-1) < (r[:, i]+r[:, j]+OFFSET)**2
    walls = abs(p) > np.asarray(limit)-r[..., None]-OFFSET
    return pairs, walls


def joint_solve(matrix, rhs, iterations=48):
    """Nonnegative impulses by damped simultaneous Jacobi projections.

    Column j corresponds to a unit change in the separating speed of contact j.
    This is a diagonal change of variables on the mass-weighted normal matrix.
    """
    step = 1./np.maximum(1., abs(matrix).sum(-1).max(-1)[:, None, None])
    value = np.maximum(rhs, 0.)
    for _ in range(iterations):
        value = np.maximum(value+step*(rhs-matrix@value), 0.)
    return value


def build(p, free, attrs, contact, hz, limit, width=None):
    """J maps velocities to normal separation. Lift maps impulses to body changes."""
    b, n = p.shape[:2]
    m, r, cat = attrs.astype(float).transpose(2, 0, 1)
    pair, walls = proximity(p, attrs, limit)
    topology = np.concatenate((pair, walls.reshape(b, -1)), axis=1)
    count = topology.sum(1)
    width = width or max(1, int(count.max()))
    if count.max() > width:
        raise ValueError('Constraint width exceeded')
    i, j = np.triu_indices(n, 1)
    w, k = np.where(topology)
    slot = np.arange(len(w))-np.repeat(np.cumsum(count)-count, count)
    is_pair = k < len(i)
    a = np.concatenate((i, np.arange(n).repeat(2)))[k]
    z = np.concatenate((j, np.full(n*2, n, int)))[k]
    jac = np.zeros((b, width, n+1, 2))
    normal, gap = np.zeros((len(w), 2)), np.zeros(len(w))
    for use in (is_pair, ~is_pair):
        h, l, u = w[use], a[use], z[use]
        if use is is_pair:
            diff = p[h, l]-p[h, u]
            length = np.linalg.norm(diff, axis=-1)
            normal[use] = diff/np.maximum(length[:, None], 1e-10)
            gap[use] = length-r[h, l]-r[h, u]
        else:
            axis = (k[use]-len(i)) % 2
            normal[use] = -np.eye(2)[axis]*np.sign(p[h, l, axis])[:, None]
            gap[use] = np.broadcast_to(limit, (2,))[axis]-r[h, l]-abs(p[h, l, axis])
    jac[w, slot, a] = normal
    jac[w, slot, z] = -normal
    jac = jac[:, :, :n].reshape(b, width, 2*n)
    minv_jt = jac.transpose(0, 2, 1)/m.repeat(2, axis=-1)[..., None]
    diag = np.einsum('bek,bke->be', jac, minv_jt)
    lift = minv_jt/np.maximum(diag[:, None], 1e-12)
    matrix = jac@lift
    c = -(jac@free.reshape(b, 2*n, 1))[w, slot, 0]
    g = gap*hz
    cat = np.column_stack((cat, np.full(b, 3))).astype(int)
    ca, cz = cat[w, a], cat[w, z]
    speed, shift = response(ca, cz, c, g, contact)
    hit = (c > g) & (c > BOUNCE)
    # Separating bodies may receive an impulse from a neighbour within the tick.
    # Let their existing outward speed absorb the coupling before adding a reaction.
    rhs = np.zeros((b, width, 2))
    rhs[w, slot, 0] = np.where(hit, c+speed, c-np.maximum(g, 0.))
    rhs[w, slot, 1] = np.where((c > g) | ((c <= 0) & (g < 0)), c+shift, c-g)
    solved = joint_solve(matrix, rhs)
    links = matrix.copy()
    links[:, np.arange(width), np.arange(width)] = 0.
    local, _ = features(ca, cz, c, g)
    x = np.zeros((b, width, 14))
    x[w, slot] = np.column_stack((local, c, g, hit, diag[w, slot]*.1, solved[w, slot]))
    return x, links, solved, lift


def infer(x, links, solved, network):
    """Two rounds on the line graph. Signed weights encode how impulses interact."""
    def layer(name, inputs):
        return inputs @ network[name+'.weight'].T+network[name+'.bias']
    x, links = x.astype('f'), links.astype('f')
    h = np.tanh(layer('embed', x))
    for key in ('first', 'second'):
        h = np.tanh(layer(key, np.concatenate((h, links@h, abs(links)@h), axis=-1)))
    residual = layer('out', h)*np.asarray([.02, .02])
    active = (abs(links).sum(-1, keepdims=True) > 1e-8)
    return np.maximum(0., solved+np.clip(residual, -.15, .15)*active)


def solver(network=None):
    def solve(p, free, attrs, contact, hz, limit):
        x, links, impulse, lift = build(p, free, attrs, contact, hz, limit)
        if network is not None:
            impulse = infer(x, links, impulse, network)
        delta = (lift@impulse).reshape(*p.shape, 2)
        return free+delta[..., 0], free+delta[..., 1]
    return solve
