"""V132 controls on recorded approaches. No controller or training updates."""
import numpy as np

from anchor_lab.spin_timing import comparison
from descent_lab import incident, spin_timing
from pose_lab.audit import read
from rescue_lab.planner import risk as cautious
from unified_lab.arm_score import _scan
from . import tail, tail_fit


def components(root, cases, draws, training, loss):
    """Zero selected mechanisms at inference on the same primary suffixes."""
    rows, _ = spin_timing.records(root, cases)
    if not rows:
        return []
    net = tail.load()

    def stack(key):
        return np.stack([r[key] for r in rows])

    base = net['prior']['prior']['prior']['prior']['prior']['prior']
    s = tail.signals(base, *(stack(k) for k in tail_fit.INPUTS))
    o = tail.observe(*(stack(k) for k in tail.PAST), stack('props'))
    z = tail.predict(net, s, o)
    actual = stack('actual')[:, :, 0, 3:]
    y = tail_fit.distance(z['quaternion'], actual)
    variants = dict(no_memory=dict(memory=np.zeros_like(net['memory'])),
                    no_calibration_update=dict(intercept=np.array(training['tune_log_odds'])))
    for j, name in enumerate(('no_direct', 'no_accumulated', 'no_lever')):
        gain = net['gain'].copy()
        gain[:, j] = 0.
        variants[name] = dict(gain=gain)
    variants = {k:tail.predict(dict(net, **v), s, o, parent=z['parent'])
                for k, v in variants.items()}

    results = []
    for k in range(4):
        take = stack('h') > k
        if not take.any():
            results.append(dict(windows=0))
            continue
        ids = stack('index')[take]
        truth = [r['windows'][k] for r in rows if r['h'] > k]
        error, p = y[take, k], z['prob'][take, k]
        np.testing.assert_allclose(error, [r['rotation_after_deg'] for r in truth], atol=1.e-5, rtol=0.)
        np.testing.assert_allclose(p, [r['tail_prob'] for r in truth], atol=1.e-6, rtol=0.)
        out = dict(windows=len(ids))
        event = error > tail.TAIL
        for label, view in variants.items():
            result = {}
            if label != 'no_calibration_update':
                altered = tail_fit.distance(view['quaternion'][take, k], actual[take, k])
                result['angle_deg'] = comparison(ids, altered, error, draws)
            if label in ('no_memory', 'no_calibration_update'):
                q = view['prob'][take, k]
                result['expected'] = float(q.sum())
                result['log_loss'] = comparison(ids, loss(q, event), loss(p, event), draws)
                result['brier'] = comparison(ids, (q-event)**2, (p-event)**2, draws)
            out[label] = result
        results.append(out)
    return results


def choice(plan, previous):
    """Substitute V127 probabilities on this approach only. Preserve all other fees."""
    d = plan['descent128']
    pool = plan['horizon']['finalists']
    rows = d['rows']
    valid = []
    for i, (a, b) in enumerate(zip(rows, previous, strict=True)):
        if (a is None) != (b is None):
            raise ValueError('Changed feasibility')
        if not a:
            continue
        if a['blocked'] != b['blocked']:
            raise ValueError('Changed hard safety decision')
        for k in ('gap_mm', 'tilt', 'tilt_prob', 'mass', 'turns_deg', 'spread_deg'):
            np.testing.assert_allclose(a[k], b[k], rtol=0., atol=1.e-6)
        if not a['blocked']:
            valid.append(i)
    current = min(valid, key=lambda i:rows[i]['total_m'], default=None)
    if current != d['proposed']:
        raise ValueError('Wrong preflight proposal')

    def price(i):
        return rows[i]['total_m'] + (previous[i]['angular_m']-rows[i]['angular_m'])

    old = min(valid, key=price, default=None)
    selected = d['selected']

    def flagged(values):
        if selected is None:
            return None
        r = values[selected]
        warning = dict(radius_deg=r['radius'], tail_prob=r['prob'])
        return bool(cautious(dict(horizon=dict(warning=warning))))

    changed = (current != old and
               pool[current]['commands'][0] != pool[old]['commands'][0])
    return dict(proposed=current, proposed_v127=old, issued=selected,
                changed_contact=changed, available=len(valid), checked=sum(bool(r) for r in rows),
                flagged_v127=flagged(previous), flagged_v131=flagged(rows))


def ranking(root, cases):
    """Examine V131 sensitivity on the recorded V132 physically verified pool."""
    cache = incident.weights()
    records, layouts = [], {}
    for c in cases:
        split, case = c['split'], c['case']
        folder = root/'paired'/split
        if split not in layouts:
            sha = read(folder/'manifest.json')['scan_sha256']
            layouts[split] = _scan(folder/'scan.npz', sha)[2]
        stem = folder/f'full-{case:03d}'
        log = read(stem.with_suffix('.json'))
        if (log['split'], log['case'], log['mode']) != (split, case, 'full'):
            raise ValueError('Unexpected shortlist identity')
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
            data = {k:z[k] for k in ('observed', 'actions', 'goal')}
        for j, p in enumerate(log['plans']):
            if 'descent128' not in p:
                continue
            past = incident.history(log, data, j)
            previous = incident.review(p, data['observed'][j], layouts[split], data['goal'], cache, past)
            records.append(dict(split=split, case=case, push=j+1, **choice(p, previous)))
    issued = [r for r in records if r['issued'] is not None]
    return dict(searches=len(records), checked=sum(r['checked'] for r in records),
                multiple=sum(r['available'] > 1 for r in records),
                changed_proposal=sum(r['proposed'] != r['proposed_v127'] for r in records),
                changed_contact=sum(r['changed_contact'] for r in records),
                issued=len(issued), warnings_v127=sum(r['flagged_v127'] for r in issued),
                warnings_v131=sum(r['flagged_v131'] for r in issued),
                new_warnings=sum(r['flagged_v131'] and not r['flagged_v127'] for r in issued),
                cleared_warnings=sum(r['flagged_v127'] and not r['flagged_v131'] for r in issued),
                records=records)
