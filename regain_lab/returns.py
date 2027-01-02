"""V176. Bounded target-contact competition at every post-probe decision."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from brake_lab.utility import charge
from choice_lab.returns import CONTEXT, DIM, MEMBERS, context, design
from evidence_lab.returns import LOCAL_DIM, MIN_PRICE, RISK_DIM, coordinates, hazard, high
from phase_lab import safe
from pulse_lab import returns as paired
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/regain/returns'
WEIGHTS = ROOT/'weights.npz'
SCALES = (.375, .625, 1., 1.5, 2.5)
OBSERVED = (2, 4, 5)
CONTROLS = ('full', 'norepeat')
# Observational values have less authority than matched interventional contrasts.
LIMIT = {2: .25, 3: .50, 4: .30, 5: .30}
N_STATE = 13


def state(x):
    """Pre-contact controls shared by all proposals. No outcome enters a feature."""
    return np.column_stack((np.ones(len(x)), np.tanh((x[:, 1]-.34)/.10),
                            np.tanh((x[:, 2]-.23)/.07), np.tanh(x[:, 3]/.20),
                            np.tanh(x[:, 4]/.08), np.tanh(x[:, 26]/.05),
                            np.tanh(x[:, 55]/12.), np.tanh(x[:, 63]/.04),
                            np.tanh(abs(x[:, 64])/.020), np.tanh(x[:, 5]/50.),
                            np.tanh(abs(x[:, 6])/25.), np.abs(x[:, 16]),
                            np.tanh((x[:, 26]-.012)/.006)))


def pack(networks):
    return {f'{key}_{push}_{name}': a for key, stages in networks.items()
            for push, net in stages.items() for name, a in net.items()}


@lru_cache(maxsize=2)
def load(path=None):
    with np.load(WEIGHTS if path is None else path, allow_pickle=False) as z:
        arrays = dict(z)
    result = {}
    for key in CONTROLS:
        stages = result[key] = {}
        for push in LIMIT:
            prefix = f'{key}_{push}_'
            net = {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}
            n = net.get('repeat_sd', np.empty(0)).size
            contacts = 2*n if push == 3 else n
            width = DIM if push == 3 else N_STATE+DIM
            shapes = dict(actor=(MEMBERS, DIM), critic=(MEMBERS, width, 3),
                          contexts=(n, CONTEXT), repeat_sd=(n,), guard=(MEMBERS, RISK_DIM),
                          contacts=(contacts, LOCAL_DIM), cost=(contacts,), price=(), scale=())
            if push != 3:
                shapes.update(baseline=(N_STATE, 3), enabled=(), prior_breach=(), layout=(n,))
            if (n < 4 or net.keys() != shapes.keys() or any(net[k].shape != s
                    or not np.isfinite(net[k]).all() for k, s in shapes.items())
                    or (net['repeat_sd'] < 0.).any() or float(net['scale']) not in SCALES
                    or float(net['price']) < MIN_PRICE or not np.isin(net['cost'], [0., .5, 1.]).all()
                    or (push != 3 and (net['enabled'] not in (0., 1.) or
                                       not 0. <= net['prior_breach'] <= 1.))
                    or ((key == 'norepeat' or push != 3) and
                        (net['repeat_sd'].any() or (net['cost'] == .5).any()))):
                raise ValueError('Invalid V176 stage weights')
            if push != 3:
                ids = net['layout']
                if (ids.dtype.kind != 'i' or ids.min() != 0 or ids.max() >= n or ids.max() < 3
                        or np.any(np.bincount(ids) == 0)):
                    raise ValueError('Missing observed training starts')
            for a in net.values():
                a.flags.writeable = False
            stages[push] = net
    if pack(result).keys() != arrays.keys():
        raise ValueError('Unexpected checkpoint key')
    return result


def source(push):
    return 'paired' if push == 3 else 'observed'


def default(reason, push=3):
    return dict(paired.default(reason), push=push, source=source(push))


def forecast(net, x):
    features = np.column_stack((state(x), design(x)))
    return np.einsum('nd,mdk->nmk', features, net['critic'])


def risk(net, x):
    """One unit of local evidence per layout, divided among its recorded contacts."""
    p = .5+.5*np.tanh(.5*(hazard(x)@net['guard'].T))
    ids = net['layout']
    d = coordinates(x)[:, None, :]-net['contacts']
    w = np.exp(-.5*np.einsum('ijk,ijk->ij', d, d))/np.bincount(ids)[ids]
    prob = (p+(w@net['cost'])[:, None])/(1.+w.sum(1, keepdims=True))
    mean = prob.mean(1)
    return mean, np.minimum(1., mean+prob.std(1))


def coverage(net, x):
    """A duplicate trace cannot fill another nearest-layout slot."""
    d = net['contexts']-context(x)
    ids = net['layout']
    similarity = np.zeros(ids.max()+1)
    np.maximum.at(similarity, ids, np.exp(-.5*np.einsum('ij,ij->i', d, d)))
    return float(np.partition(similarity, -4)[-4:].mean())


def project(net, x):
    if (x.ndim != 2 or x.shape[1] != 65 or len(x) < 2 or np.any(x[:, 27:29])
            or not np.isfinite(x).all() or x[0, 0] not in (1., 2., 3., 4.)
            or not np.allclose(x[:, :27], x[0, :27], atol=1.e-8, rtol=0.)
            or not np.allclose(x[:, 55], x[0, 55], atol=1.e-8, rtol=0.)
            or not np.allclose(x[:, 63:], x[0, 63:], atol=1.e-8, rtol=0.)):
        raise ValueError('Expected target commands from one observed decision')
    push = 6-int(x[0, 0])
    if push == 3:
        return [dict(p, push=3) for p in paired.project(net, x)]
    y = forecast(net, x)
    actor = design(x)@net['actor'].T
    density = coverage(net, x[0])
    prob, upper = risk(net, x)
    exposure = (1.+high(x))*upper
    return [dict(parts=y[i], actor=actor[i], push=push, density=density, repeat_sd=0.,
                 enabled=bool(net['enabled']), contact_risk=float(prob[i]), risk_upper=float(upper[i]),
                 exposure=float(exposure[i]), scale=float(net['scale']), price=float(net['price']))
            for i in range(len(x))]


def compare_to(proposals, winner, mode='full'):
    base = proposals[winner]
    push = base['push']
    rows = {}
    for i, p in proposals.items():
        if push != p['push']:
            raise ValueError('Mixed push indices')
        delta = p['parts']-base['parts']
        parts = delta.mean(0)
        values = delta.sum(1)
        increase = p['exposure']-base['exposure']
        cost = p['price']*max(0., increase)
        actor = float((p['actor']-base['actor']).mean())-cost
        raw = float(values.mean())
        mean, sd = raw-cost, float(values.std())
        density = p['density']
        repeat, support = paired.downside(p, base) if push == 3 and i != winner else (0., 0.)
        # Calibrate the empirical and bootstrap penalties together. Retain the
        # signed-return test and never pay a bonus for a risk reduction alone.
        margin = p['scale']*(repeat+(.32+.72*(1.-density))*sd+.004)
        confidence = float(np.mean(values > cost+p['scale']*repeat))
        restricted = p['risk_upper'] > .20 or increase > .05
        reason = ('incumbent' if i == winner else 'disabled' if mode == 'norl' else
                  'rollback' if not p.get('enabled', True) else
                  'coverage' if density < .08 else 'contact' if restricted else
                  'actor' if actor <= 0. else 'repeat' if push == 3 and mean <= p['scale']*repeat else
                  'uncertain' if mean <= margin or confidence < .65 else 'credit')
        rows[i] = dict(push=push, source=source(push), mean=mean, sd=sd, support=density >= .08,
                       confidence=confidence, margin=margin, excess=mean-margin if reason == 'credit' else 0.,
                       density=density, repeat_sd=p['repeat_sd'], return_mean=raw,
                       repeat_margin=p['scale']*repeat, repeat_support=support,
                       contact_risk=p['contact_risk'], risk_upper=p['risk_upper'],
                       risk_cost=cost, restricted=restricted, immediate=float(parts[0]),
                       future=float(parts[1]), terminal=float(parts[2]), actor=actor,
                       reason=reason, compared_to=winner, change=0., liberal=False)
    return rows


def estimates(net, x, mode='full'):
    return list(compare_to(dict(enumerate(project(net, x))), 0, mode).values())


def update(networks, x, rows, mode='full'):
    if not rows:
        return []
    if (x.shape != (len(rows), 65) or not np.isfinite(x).all()
            or np.any(x[:, 0] != x[0, 0]) or x[0, 0] not in (1., 2., 3., 4.)):
        raise ValueError('Invalid decision batch')
    push = 6-int(x[0, 0])
    for row in rows:
        row.update(prior={k: row[k] for k in ('gain', 'dual', 'prob')}, branch=default('outside', push))
    targets = [i for i, r in enumerate(rows) if r['target']]
    if len(targets) >= 2:
        net = networks['norepeat' if mode == 'norepeat' else 'full'][push]
        for i, p in zip(targets, project(net, x[targets]), strict=True):
            rows[i]['_regain'] = p
    return rows


def compete(rows, mode):
    active, valid = {}, []
    for i, r in enumerate(rows):
        if r is None:
            continue
        a = r['rl']
        item = a.pop('_regain', None)
        if r['blocked']:
            a['branch'] = default('blocked', a['branch']['push'])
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
            branch = default('other body' if winner not in active else 'singleton', p['push'])
            branch.update(contact_risk=p['contact_risk'], risk_upper=p['risk_upper'])
            rows[i]['rl']['branch'] = branch
        return
    for i, stats in compare_to(active, winner, mode).items():
        row = rows[i]
        a = row['rl']
        a['branch'] = stats
        if stats['excess'] <= 0.:
            continue
        gain = min(1., a['gain']+LIMIT[stats['push']]*float(np.tanh(stats['excess']/.12)))
        stats['change'] = gain-a['gain']
        a['gain'] = gain
        new_charge = charge(a)
        delta = new_charge-row['rl_m']
        if delta > 0. or stats['restricted'] or stats['return_mean'] <= 0.:
            raise ValueError('Unsafe competition update')
        row['total_m'] += delta
        row['fee_m'] += delta
        row['rl_m'] = new_charge


def predict(cache, mode, *args):
    if not args[-1]:
        return []
    x = safe.features(*args)
    rows = credit.values(cache['credit148'], cache['utility143'], x)
    return update(cache['stable176'], x, rows, mode)
