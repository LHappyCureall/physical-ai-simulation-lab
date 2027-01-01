"""V165. Compete with the unmodified winner on the verified target shortlist."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from brake_lab.utility import charge
from choice_lab.returns import CONTEXT, DIM, MEMBERS, context, design, proximity
from evidence_lab.returns import LOCAL_DIM, MIN_PRICE, RISK_DIM, coordinates, high, risk
from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/carry/returns'
WEIGHTS = ROOT/'weights.npz'
SCALES = (.65, 1., 1.5, 2.5)
LIMIT = .50
POLICIES = ('full', 'norepeat')


def pack(networks):
    return {key+'_'+name: value for key in POLICIES for name, value in networks[key].items()}


@lru_cache(maxsize=2)
def load(path=None):
    with np.load(WEIGHTS if path is None else path, allow_pickle=False) as f:
        arrays = dict(f)
    result = {}
    for key in POLICIES:
        net = {k.removeprefix(key+'_'): v for k, v in arrays.items() if k.startswith(key+'_')}
        n = net.get('repeat_sd', np.empty(0)).size
        shapes = dict(actor=(MEMBERS, DIM), critic=(MEMBERS, DIM, 3), contexts=(n, CONTEXT),
                      repeat_sd=(n,), guard=(MEMBERS, RISK_DIM), contacts=(2*n, LOCAL_DIM),
                      cost=(2*n,), price=(), scale=())
        if (n < 4 or net.keys() != shapes.keys() or any(net[k].shape != shape or
                not np.isfinite(net[k]).all() for k, shape in shapes.items()) or
                (net['repeat_sd'] < 0.).any() or not np.isin(net['cost'], [0., .5, 1.]).all()
                or float(net['price']) < MIN_PRICE or float(net['scale']) not in SCALES
                or (key == 'norepeat' and (net['repeat_sd'].any() or (net['cost'] == .5).any()))):
            raise ValueError('Invalid continuation model')
        for value in net.values():
            value.flags.writeable = False
        result[key] = net
    if pack(result).keys() != arrays.keys():
        raise ValueError('Unexpected policy data')
    return result


def default(reason):
    return dict(mean=0., sd=0., support=False, confidence=0., margin=0., excess=0.,
                density=0., repeat_sd=0., return_mean=0., contact_risk=0., risk_upper=0.,
                risk_cost=0., restricted=False, immediate=0., future=0., terminal=0.,
                actor=0., reason=reason, compared_to=None, change=0., liberal=False)


def project(net, x):
    """Evaluate once per proposal. Delay credit until the risk and approach screens are priced."""
    if (x.ndim != 2 or x.shape[1] != 65 or len(x) < 2 or np.any(x[:, 0] != 3.)
            or np.any(x[:, 27:29]) or not np.isfinite(x).all()
            or not np.allclose(x[:, :27], x[0, :27], atol=1.e-8, rtol=0.)):
        raise ValueError('Expected third-push target proposals from one observed state')
    a = design(x)
    parts = np.einsum('nd,mdk->nmk', a, net['critic'])
    logits = a@net['actor'].T
    density, noise = proximity(net, context(x[0]))
    prob, upper = risk(net, x)
    exposure = (1.+high(x))*upper
    return [dict(parts=parts[i], actor=logits[i], contact_risk=float(prob[i]),
                 risk_upper=float(upper[i]), exposure=float(exposure[i]), density=density,
                 repeat_sd=noise, scale=float(net['scale']), price=float(net['price']))
            for i in range(len(x))]


def compare_to(proposals, winner, mode='full'):
    """Paired uncertainty cancels common-mode variations in a bootstrap member."""
    base = proposals[winner]
    rows = {}
    for i, p in proposals.items():
        delta = p['parts']-base['parts']
        parts = delta.mean(0)
        values = delta.sum(1)
        cost = p['price']*(p['exposure']-base['exposure'])
        actor = float((p['actor']-base['actor']).mean())-cost
        mean = float(values.mean())-cost
        sd = float(values.std())
        density, noise = p['density'], p['repeat_sd']
        margin = p['scale']*((.32+.72*(1.-density))*sd+.004+.10*min(noise, .60))
        confidence = float(np.mean(values > cost))
        restricted = p['risk_upper'] > .20 or p['exposure']-base['exposure'] > .05
        # Keep the established proposal unless a proper challenger clears every check.
        reason = ('incumbent' if i == winner else 'disabled' if mode == 'norl' else
                  'coverage' if density < .08 else 'contact' if restricted else
                  'actor' if actor <= 0. else 'uncertain' if mean <= margin or confidence < .60
                  else 'credit')
        rows[i] = dict(mean=mean, sd=sd, support=density >= .08, confidence=confidence,
                       margin=margin, excess=mean-margin if reason == 'credit' else 0.,
                       density=density, repeat_sd=noise, return_mean=float(values.mean()),
                       contact_risk=p['contact_risk'], risk_upper=p['risk_upper'],
                       risk_cost=cost, restricted=restricted, immediate=float(parts[0]),
                       future=float(parts[1]), terminal=float(parts[2]), actor=actor,
                       reason=reason, compared_to=winner, change=0., liberal=False)
    return rows


def estimates(net, x, mode='full'):
    """Offline two-action competition against the first assigned command."""
    return list(compare_to(dict(enumerate(project(net, x))), 0, mode).values())


def update(networks, x, rows, mode='full'):
    """Attach temporary projected features. compete() consumes these before logging."""
    if not rows:
        return []
    if (x.shape != (len(rows), 65) or not np.isfinite(x).all()
            or np.any(x[:, 0] != x[0, 0]) or x[0, 0] not in (1., 2., 3., 4.)):
        raise ValueError('Invalid decision batch')
    for r in rows:
        r.update(prior={k: r[k] for k in ('gain', 'dual', 'prob')}, branch=default('outside'))
    targets = [i for i, r in enumerate(rows) if r['target']]
    if x[0, 0] == 3. and len(targets) >= 2:
        net = networks['norepeat' if mode == 'norepeat' else 'full']
        for i, p in zip(targets, project(net, x[targets]), strict=True):
            rows[i]['_carry'] = p
    return rows


def compete(rows, mode):
    """Price only valid challengers to the no-update winner. Never penalize the incumbent."""
    active = {}
    valid = []
    for i, r in enumerate(rows):
        if r is None:
            continue
        a = r['rl']
        item = a.pop('_carry', None)
        if r['blocked']:
            a['branch'] = default('blocked')
            continue
        if r['rl_m'] != charge(a, True) or not np.isfinite(r['total_m']):
            raise ValueError('Invalid pre-competition price')
        valid.append(i)
        if item is not None:
            active[i] = item
    if not active:
        return
    winner = min(valid, key=lambda i: rows[i]['total_m'])
    if winner not in active or len(active) < 2:
        for i, p in active.items():
            branch = default('other body' if winner not in active else 'singleton')
            branch.update(contact_risk=p['contact_risk'], risk_upper=p['risk_upper'])
            rows[i]['rl']['branch'] = branch
        return
    for i, stats in compare_to(active, winner, mode).items():
        row = rows[i]
        a = row['rl']
        a['branch'] = stats
        if stats['excess'] <= 0.:
            continue
        gain = min(1., a['gain']+LIMIT*float(np.tanh(stats['excess']/.12)))
        stats['change'] = gain-a['gain']
        a['gain'] = gain
        new_charge = charge(a)
        delta = new_charge-row['rl_m']
        if delta > 0. or stats['restricted']:
            raise ValueError('Unsafe competition update')
        row['total_m'] += delta
        row['fee_m'] += delta
        row['rl_m'] = new_charge


def predict(cache, mode, *args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    prior = credit.values(cache['credit148'], cache['utility143'], x)
    return update(cache['stable168'], x, prior, mode)
