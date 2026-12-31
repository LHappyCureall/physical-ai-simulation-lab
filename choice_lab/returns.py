"""V158. Third-push policy improvement using only pre-contact measurements."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/choice/returns'
WEIGHTS = ROOT/'weights.npz'
MEMBERS = 64
DIM = 16
CONTEXT = 5
LIMIT = .36
SCALES = (.75, 1., 1.5)


def design(x):
    """Mirror-invariant features of each proposed contact in V138 coordinates."""
    if x.ndim != 2 or x.shape[1] != 65 or not np.isfinite(x).all():
        raise ValueError('Expected finite V138 inputs')
    friction = np.tanh((x[:, 1]-.33)/.12)
    reach = np.tanh((x[:, 26]-.04)/.04)
    travel = np.tanh((x[:, 29]-x[:, 33]-x[:, 26]+.06)/.025)
    lever = np.tanh(x[:, 34]/.017)
    side = np.tanh((x[:, 40]-x[:, 34])/.02)
    gap = np.tanh((x[:, 41:43].min(1)-.08)/.025)
    clearance = np.tanh((x[:, 45:47].min(1)-.07)/.02)
    displaced = np.tanh(x[:, 55]/12.)
    drift = np.tanh((x[:, 57]-x[:, 55])/8.)
    residual = np.tanh(x[:, 58]/.02)
    off_axis = np.tanh(abs(x[:, 59])/.013)
    progress = np.tanh(x[:, 62]/.025)
    return np.column_stack((travel, travel*friction, travel*reach, lever**2,
                            lever*side, side**2, gap, clearance, drift, displaced*drift,
                            residual, off_axis, progress, progress*friction,
                            np.tanh(x[:, 59]*x[:, 64]/.0003), residual**2))


def context(x):
    """Five state quantities shared by all candidate commands at this decision."""
    return np.array([x[1]/.13, x[26]/.044, abs(x[64])/.030, x[55]/12., x[3]/.20])


@lru_cache(maxsize=2)
def load(path=None):
    with np.load(WEIGHTS if path is None else path, allow_pickle=False) as z:
        net = dict(z)
    if set(net) != {'actor', 'contexts', 'repeat_sd', 'scale'} or any(
            not np.isfinite(a).all() for a in net.values()):
        raise ValueError('Invalid V158 ensemble')
    n = net['repeat_sd'].size
    noise = net['repeat_sd']
    if (net['actor'].shape != (MEMBERS, DIM) or net['contexts'].shape != (n, CONTEXT)
            or n < 4 or noise.shape != (n,) or np.any((noise < 0.) & (noise != -1.))
            or not np.any(noise >= 0.) or net['scale'].shape != ()
            or float(net['scale']) not in SCALES):
        raise ValueError('Invalid V158 dimensions or calibration')
    for a in net.values():
        a.flags.writeable = False
    return net


def proximity(net, state):
    """Use training layouts only. Shrink the local repeat estimate toward its mean."""
    d = net['contexts']-state
    similarity = np.exp(-.5*np.sum(d*d, axis=1))
    density = float(np.partition(similarity, -4)[-4:].mean())
    known = net['repeat_sd'] >= 0.
    sd = net['repeat_sd'][known]
    w = similarity[known]
    variability = float((w@sd+sd.mean())/(1.+w.sum()))
    return density, variability


def estimates(net, x, mode):
    """Return per-action advantages centered inside the current target shortlist."""
    if (len(x) < 2 or np.any(x[:, 0] != 3.) or np.any(x[:, 27:29])
            or not np.allclose(x[:, :27], x[0, :27], atol=1.e-8, rtol=0.)):
        raise ValueError('Expected one third-push decision with multiple target commands')
    samples = design(x)@net['actor'].T
    samples -= samples.mean(0)
    mean, sd = samples.mean(1), samples.std(1)
    density, noise = proximity(net, context(x[0]))
    # Bootstrap spread captures model disagreement. The second term uses
    # between-execution variability of the paired return under fresh cameras.
    margin = float(net['scale'])*((.32+.72*(1.-density))*sd+.002+.05*min(noise, .60))
    if mode == 'fixed':
        margin = 1.28*sd+.015
    elif mode == 'unbounded':
        margin = np.zeros(len(x))
    agreement = (samples*mean[:, None] > 0.).mean(1)
    excess = np.sign(mean)*np.maximum(abs(mean)-margin, 0.)
    supported = density >= .08
    if not supported or mode == 'norl':
        excess.fill(0.)
    return [dict(mean=float(mean[i]), sd=float(sd[i]), support=supported,
                 confidence=float(agreement[i]), margin=float(margin[i]), excess=float(excess[i]),
                 density=density, repeat_sd=noise) for i in range(len(x))]


def update(net, x, rows, mode='full'):
    if not rows:
        return []
    if (x.shape != (len(rows), 65) or not np.isfinite(x).all()
            or np.any(x[:, 0] != x[0, 0]) or x[0, 0] not in (1., 2., 3., 4.)):
        raise ValueError('Invalid candidate batch')
    target = [i for i, r in enumerate(rows) if r['target']]
    scores = {}
    if x[0, 0] == 3. and len(target) >= 2:
        scores = dict(zip(target, estimates(net, x[target], mode), strict=True))
    for i, r in enumerate(rows):
        old = {k: r[k] for k in ('gain', 'dual', 'prob')}
        stats = scores.get(i, dict(mean=0., sd=0., support=False, confidence=0.,
                                  margin=0., excess=0., density=0., repeat_sd=0.))
        gain = float(np.clip(old['gain']+LIMIT*np.tanh(stats['excess']/.075), -1., 1.))
        r.update(prior=old, gain=gain, branch=dict(**stats, change=gain-old['gain'],
                                                  liberal=mode == 'unbounded'))
    return rows


def predict(cache, mode, *args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    prior = credit.values(cache['credit148'], cache['utility143'], x)
    return update(cache['stable160'], x, prior, mode)
