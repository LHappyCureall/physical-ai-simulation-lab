"""V172. Let only supported third-push gains displace the nominal MPC winner."""
from pathlib import Path

import numpy as np

from brake_lab.utility import charge
from carry_lab import returns as prior
from choice_lab.returns import CONTEXT, DIM, MEMBERS, context, design
from evidence_lab.returns import coordinates, high, risk
from phase_lab import safe
from repeat_lab import credit

ROOT = Path(__file__).resolve().parents[1]/'reference/pulse/returns'
WEIGHTS = ROOT/'weights.npz'
SCALES = prior.SCALES
LIMIT = .50
pack = prior.pack


def load(path=None):
    """Reuse the V165 schema and validation, including single-execution checks."""
    return prior.load(WEIGHTS if path is None else path)


def default(reason):
    return dict(prior.default(reason), repeat_margin=0., repeat_support=0.)


def project(net, x):
    """Reuse the paired critic and contact head, with a different actor and price."""
    projected = prior.project(net, x)
    # First five columns encode state, last six encode each contact.
    local = coordinates(x)[:, CONTEXT:]
    memory = net['contacts'][:, CONTEXT:]
    diffs = memory[1::2]-memory[::2]
    radius = net['repeat_sd']/np.sqrt(2.)
    d = net['contexts']-context(x[0])
    vicinity = np.exp(-.5*np.einsum('ij,ij->i', d, d))
    for row, action in zip(projected, local, strict=True):
        row.update(action=action, diffs=diffs, radius=radius, vicinity=vicinity)
    return projected


def downside(p, base):
    """Local empirical half-range of paired returns for similar action changes."""
    d = p['action']-base['action']
    contrasts = p['diffs']
    # Orientation of the pair does not change its observed half-range.
    norm2 = np.einsum('ij,ij->i', contrasts, contrasts)+d@d
    similarity = 2.*(contrasts@d)/np.maximum(norm2, 1.e-12)
    weight = p['vicinity']*similarity**2
    support = float(weight.sum())
    spread = p['radius']
    # A pseudo-observation prevents treating a novel direction as noise-free.
    return float((weight@spread+spread.mean())/(1.+support)), support


def compare_to(proposals, winner, mode='full'):
    """Apply the same conservative test online and in the paired diagnostic."""
    base = proposals[winner]
    rows = {}
    for i, p in proposals.items():
        delta = p['parts']-base['parts']
        parts = delta.mean(0)
        values = delta.sum(1)
        # The risk model can veto or charge a challenger, never reward a discount.
        increase = p['exposure']-base['exposure']
        cost = p['price']*max(0., increase)
        actor = float((p['actor']-base['actor']).mean())-cost
        raw = float(values.mean())
        mean, sd = raw-cost, float(values.std())
        density = p['density']
        repeat, support = (0., 0.) if i == winner else downside(p, base)
        margin = repeat+p['scale']*((.32+.72*(1.-density))*sd+.004)
        confidence = float(np.mean(values > cost+repeat))
        restricted = p['risk_upper'] > .20 or increase > .05
        reason = ('incumbent' if i == winner else 'disabled' if mode == 'norl' else
                  'coverage' if density < .08 else 'contact' if restricted else
                  'actor' if actor <= 0. else 'repeat' if mean <= repeat else
                  'uncertain' if mean <= margin or confidence < .65 else 'credit')
        rows[i] = dict(mean=mean, sd=sd, support=density >= .08, confidence=confidence,
                       margin=margin, excess=mean-margin if reason == 'credit' else 0.,
                       density=density, repeat_sd=p['repeat_sd'], return_mean=raw,
                       repeat_margin=repeat, repeat_support=support,
                       contact_risk=p['contact_risk'], risk_upper=p['risk_upper'],
                       risk_cost=cost, restricted=restricted, immediate=float(parts[0]),
                       future=float(parts[1]), terminal=float(parts[2]), actor=actor,
                       reason=reason, compared_to=winner, change=0., liberal=False)
    return rows


def estimates(net, x, mode='full'):
    return list(compare_to(dict(enumerate(project(net, x))), 0, mode).values())


def update(networks, x, rows, mode='full'):
    """Delay the winner comparison until all descent vetoes have been priced."""
    if not rows:
        return []
    if (x.shape != (len(rows), 65) or not np.isfinite(x).all()
            or np.any(x[:, 0] != x[0, 0]) or x[0, 0] not in (1., 2., 3., 4.)):
        raise ValueError('Invalid decision batch')
    for row in rows:
        row.update(prior={k: row[k] for k in ('gain', 'dual', 'prob')}, branch=default('outside'))
    targets = [i for i, r in enumerate(rows) if r['target']]
    if x[0, 0] == 3. and len(targets) >= 2:
        net = networks['norepeat' if mode == 'norepeat' else 'full']
        for i, p in zip(targets, project(net, x[targets]), strict=True):
            rows[i]['_pulse'] = p
    return rows


def compete(rows, mode):
    active, valid = {}, []
    for i, r in enumerate(rows):
        if r is None:
            continue
        a = r['rl']
        item = a.pop('_pulse', None)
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
    return update(cache['stable172'], x, rows, mode)
