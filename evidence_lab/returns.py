"""V162. Price target contacts from repeated interventions and learned drift risk."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from choice_lab.returns import CONTEXT, DIM, MEMBERS, context, design, proximity
from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/evidence/returns'
WEIGHTS = ROOT/'weights.npz'
RISK_DIM = 16
LOCAL_DIM = CONTEXT+6
LIMIT = .50
SCALES = (.75, 1., 1.5, 2.5)
MIN_PRICE = .75


def high(x):
    """Continuous high-friction membership from the online estimate."""
    return .5+.5*np.tanh((x[:, 1]-.355)/.070)


def hazard(x):
    """Pre-contact geometry, nominal neighbor motion and friction interactions."""
    grip = 2.*high(x)-1.
    drift = np.tanh((x[:, 55]-9.)/7.)
    push = np.tanh((x[:, 29]-x[:, 33])/.025)
    closure = np.tanh((x[:, 57]-x[:, 55])/6.)
    side = np.tanh(abs(x[:, 34])/.012)
    approach = np.tanh((.075-x[:, 41:43].min(1))/.025)
    gap = np.tanh((.075-x[:, 43:45].min(1))/.020)
    travel = np.tanh((x[:, 26]-.055)/.04)
    impulse = np.tanh((x[:, 3]-.12)/.10)
    return np.column_stack((np.ones(len(x)), grip, drift, push, closure, side, approach, gap,
                            travel, impulse, grip*drift, grip*push, grip*closure, grip*gap,
                            drift*closure, approach*push))


def coordinates(x):
    """Distances preserve both state similarity and contact identity."""
    state = np.column_stack((x[:, 1]/.13, x[:, 26]/.044, abs(x[:, 64])/.030,
                             x[:, 55]/12., x[:, 3]/.20))
    return np.column_stack((state, x[:, 29]/.020, x[:, 33]/.020, abs(x[:, 34])/.008,
                            x[:, 57]/5., abs(x[:, 59])/.012, x[:, 41:43].min(1)/.015))


def risk(net, x):
    """Predict any 20 mm breach. Keep repeated physical failures in local memory."""
    logit = hazard(x)@net['guard'].T
    global_p = .5+.5*np.tanh(.5*logit)
    d = coordinates(x)[:, None, :]-net['contacts']
    w = 2.*np.exp(-.5*np.einsum('ijk,ijk->ij', d, d))
    # One global pseudo-observation plus two observed outcomes per nearby command.
    p = (global_p+(w@net['cost'])[:, None])/(1.+w.sum(1, keepdims=True))
    mean = p.mean(1)
    return mean, np.minimum(1., mean+p.std(1))


@lru_cache(maxsize=2)
def load(path=None):
    with np.load(WEIGHTS if path is None else path, allow_pickle=False) as f:
        net = dict(f)
    n = net.get('repeat_sd', np.empty(0)).size
    shapes = dict(actor=(MEMBERS, DIM), contexts=(n, CONTEXT), repeat_sd=(n,),
                  guard=(MEMBERS, RISK_DIM), contacts=(2*n, LOCAL_DIM), cost=(2*n,),
                  price=(), scale=())
    if (n < 4 or set(net) != set(shapes) or any(net[k].shape != shape or
            not np.isfinite(net[k]).all() for k, shape in shapes.items()) or
            (net['repeat_sd'] < 0.).any() or not np.isin(net['cost'], [0., .5, 1.]).all() or
            float(net['price']) < MIN_PRICE or float(net['scale']) not in SCALES):
        raise ValueError('Invalid V162 policy or risk memory')
    for a in net.values():
        a.flags.writeable = False
    return net


def estimates(net, x, mode='full'):
    """Compare target actions from one state. No scene, outcome or later pose is used."""
    if (x.ndim != 2 or x.shape[1] != 65 or len(x) < 2 or np.any(x[:, 0] != 3.)
            or np.any(x[:, 27:29]) or not np.isfinite(x).all()
            or not np.allclose(x[:, :27], x[0, :27], atol=1.e-8, rtol=0.)):
        raise ValueError('Expected one third-push target decision')
    samples = design(x)@net['actor'].T
    samples -= samples.mean(0)
    q, sd = samples.mean(1), samples.std(1)
    prob, upper = risk(net, x)
    exposure = (1.+high(x))*upper
    cost = float(net['price'])*(exposure-exposure.min())
    restricted = (upper > .20) | (exposure > exposure.min()+.05)
    if mode == 'norisk':
        prob.fill(0.)
        upper.fill(0.)
        cost.fill(0.)
        restricted.fill(False)
    penalty = cost-cost.mean()
    mean = q-penalty
    agreement = ((samples-penalty[:, None])*mean[:, None] > 0.).mean(1)
    density, noise = proximity(net, context(x[0]))
    margin = float(net['scale'])*((.32+.72*(1.-density))*sd+.002+.05*min(noise, .60))
    excess = np.sign(mean)*np.maximum(abs(mean)-margin, 0.)
    # A risky command may lose credit, never earn a new bonus.
    excess[restricted] = np.minimum(excess[restricted], 0.)
    supported = density >= .08
    if not supported or mode == 'norl':
        excess.fill(0.)
    return [dict(mean=float(mean[i]), sd=float(sd[i]), support=supported,
                 confidence=float(agreement[i]), margin=float(margin[i]), excess=float(excess[i]),
                 density=density, repeat_sd=noise, return_mean=float(q[i]),
                 contact_risk=float(prob[i]), risk_upper=float(upper[i]),
                 risk_cost=float(cost[i]), restricted=bool(restricted[i])) for i in range(len(x))]


def update(net, x, rows, mode='full'):
    """Only the third push can change. Preserve the original V148 fee for replay."""
    if not rows:
        return []
    if (x.shape != (len(rows), 65) or not np.isfinite(x).all()
            or np.any(x[:, 0] != x[0, 0]) or x[0, 0] not in (1., 2., 3., 4.)):
        raise ValueError('Invalid decision batch')
    target = [i for i, r in enumerate(rows) if r['target']]
    active = {}
    if x[0, 0] == 3. and len(target) >= 2:
        active = dict(zip(target, estimates(net, x[target], mode), strict=True))
    for i, r in enumerate(rows):
        old = {k: r[k] for k in ('gain', 'dual', 'prob')}
        stats = active.get(i, dict(mean=0., sd=0., support=False, confidence=0., margin=0.,
                                   excess=0., density=0., repeat_sd=0., return_mean=0.,
                                   contact_risk=0., risk_upper=0., risk_cost=0., restricted=False))
        gain = float(np.clip(old['gain']+LIMIT*np.tanh(stats['excess']/.075), -1., 1.))
        r.update(prior=old, gain=gain, branch=dict(**stats, change=gain-old['gain'], liberal=False))
    return rows


def predict(cache, mode, *args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    prior = credit.values(cache['credit148'], cache['utility143'], x)
    return update(cache['stable164'], x, prior, mode)
