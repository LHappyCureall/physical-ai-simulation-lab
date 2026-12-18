"""Pure NumPy inference. Open loop takes only initial state, attributes and commands."""
from pathlib import Path

import numpy as np

from .contacts import features, BOUNCE, OFFSET
from .protocol import DRAG, HZ, LIMIT, RESTITUTION, WALL_E


def weights(path):
    with np.load(Path(path), allow_pickle=False) as z:
        return dict(z)


def response(i, j, c, g, model):
    """Separation velocity and within-step displacement / dt in the contact normal."""
    if isinstance(model, str):
        coeff = np.asarray((*RESTITUTION, WALL_E))
        e = (coeff[i]+coeff[j])/2
        speed = e*c
        if model == 'analytic':
            # Newton restitution, semi-implicit drift and minimum penetration repair.
            shift = np.maximum(speed, -g)
            release = np.maximum(-c, -g)
        elif model == 'nominal':
            # Stronger, data-informed baseline with exact material parameters.
            shift = (e-1)*g
            release = -c + np.maximum(0., -.7*g+.125*c)
        else:
            raise ValueError(model)
    else:
        x, scale = features(i, j, c, g)
        h = x
        for k in (0, 2, 4):
            h = h @ model[f'net.{k}.weight'].T + model[f'net.{k}.bias']
            if k != 4:
                h = np.tanh(h)
        e = x[:, :4] @ model['table']
        speed = e[:, 0]*c + .005*h[:, 0]*scale*x[:, 7]
        shift = (e[:, 1]-1)*g + .002*h[:, 1]*scale*x[:, 7]
        a, b = model['release']
        release = -c + np.maximum(0., -a*g+b*c+.02*h[:, 2]*scale)
    bounce = c > BOUNCE
    speed = np.where(bounce, np.clip(speed, 0, c), np.maximum(0., -c))
    shift = np.where(bounce, shift, np.where(c <= 0, release, -g))
    return speed, shift


def rollout(initial, attrs, actions, model, observations=None, *, hz=HZ, limit=LIMIT, coupled=None):
    """Optionally refresh from observations[t] *after* returning the forecast at t."""
    worlds, ticks, n, _ = actions.shape
    if (initial.shape != (worlds, n, 4) or attrs.shape != (worlds, n, 3)
            or not all(np.isfinite(x).all() for x in (initial, attrs, actions))
            or np.any(attrs[..., :2] <= 0)
            or not np.isin(attrs[..., 2], np.arange(len(RESTITUTION))).all()):
        raise ValueError('Expected finite states, commands and positive mass/radius')
    result = np.empty((worlds, ticks+1, n, 4), np.float32)
    result[:, 0] = initial
    p, v = initial[..., :2].astype(float), initial[..., 2:].astype(float)
    m, r, cat = attrs.astype(float).transpose(2, 0, 1)
    cat = cat.astype(int)
    i, j = np.triu_indices(n, 1)
    radius = r[:, i]+r[:, j]
    wall = np.broadcast_to(np.asarray(limit), (2,))-r[..., None]
    acc = actions.astype(float)/m[:, None, :, None]/hz
    for t in range(ticks):
        if observations is not None and t in observations:
            obs = observations[t]
            if obs.shape != initial.shape or not np.isfinite(obs).all():
                raise ValueError('Invalid observed state')
            p, v = obs[..., :2].astype(float), obs[..., 2:].astype(float)
        v = (v+acc[:, t])*(1-DRAG/hz)
        move = v.copy()
        # Edges are formed from predicted positions before integrating motion.
        d = p[:, i]-p[:, j]
        sq = d[..., 0]**2+d[..., 1]**2
        w, k = np.where(sq < (radius+OFFSET)**2)
        u, a, axis = np.where(abs(p) > wall-OFFSET)
        if len(w)+len(u):
            dist = np.sqrt(sq[w, k])
            norm = d[w, k]/np.maximum(dist[:, None], 1e-12)
            wn = -np.eye(2)[axis]*np.sign(p[u, a, axis])[:, None]
            left, right = i[k], j[k]
            gap = np.concatenate((dist-radius[w, k], wall[u, a, axis]-abs(p[u, a, axis])))*hz
            c = np.concatenate((-((v[w, left]-v[w, right])*norm).sum(1),
                                -(v[u, a]*wn).sum(1)))
            mask = (c > gap) | ((c <= 0) & (gap < 0))
            if coupled is not None and len(w)+len(u) > 1:
                incidence = np.concatenate((w*n+left, w*n+right, u*n+a))
                counts = np.bincount(incidence, minlength=worlds*n).reshape(worlds, n)
                multi = (counts > 1).any(-1)
                if multi.any():
                    v[multi], move[multi] = coupled(p[multi], v[multi], attrs[multi], model,
                                                    hz, limit)
                    mask &= ~multi[np.concatenate((w, u))]
            if mask.any():
                ca = np.concatenate((cat[w, left], cat[u, a]))
                cb = np.concatenate((cat[w, right], np.full(len(u), 3, int)))
                speed, shift = response(ca[mask], cb[mask], c[mask], gap[mask], model)
                normal = np.concatenate((norm, wn))[mask]
                dv = (c[mask]+speed)[:, None]*normal
                dx = (c[mask]+shift)[:, None]*normal
                part = m[w, right]/(m[w, left]+m[w, right])
                share = np.concatenate((part, np.ones(len(u))))[mask, None]
                lidx = (np.concatenate((w, u))[mask], np.concatenate((left, a))[mask])
                pair = mask[:len(w)]
                ridx = w[pair], right[pair]
                count = int(pair.sum())
                # Simultaneous edges use a single additive pass, never serial ground truth.
                for field, delta in ((v, dv), (move, dx)):
                    np.add.at(field, lidx, share*delta)
                    np.add.at(field, ridx, (share[:count]-1)*delta[:count])
        p += move/hz
        result[:, t+1, :, :2] = p
        result[:, t+1, :, 2:] = v
    if not np.isfinite(result).all():
        raise FloatingPointError('Unstable forecast')
    return result


def error(state, forecast):
    """Mean Euclidean position error over bodies, per future tick and world, in mm."""
    d = state[:, 1:, :, :2].astype(float)-forecast[:, 1:, :, :2]
    return 1000*np.linalg.norm(d, axis=-1).mean(-1)


def read(path):
    with np.load(path) as data:
        return tuple(data[k] for k in ('state', 'attrs', 'actions'))
