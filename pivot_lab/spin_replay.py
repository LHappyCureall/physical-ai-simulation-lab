"""Audit recursive RGB-D corrections, signed momentum branches and queue sensitivity."""
import numpy as np

from anchor_lab.spin_timing import comparison
from descent_lab import incident, spin_timing, planner
from pose_lab.audit import read
from rescue_lab.planner import risk as cautious
from unified_lab.arm_score import _scan
from . import spin, spin_fit


def alternatives(net,s,o,z):
    """Recompose the endpoint after removing one source of information."""
    p = z['parent']
    blind = spin.predict(net,s,o,parent=p,blind=True)
    frozen = dict(net,memory=np.zeros_like(net['memory']))
    reset = spin.predict(frozen,s,o,parent=p)
    untuned = spin.predict(dict(net,temperature=1.),s,o,parent=p)
    # Keep the physics guide and inherited correction identical.
    mass = z['angular_mass']
    mode = np.eye(3)[mass.argmax(-1)]
    delta = np.clip(np.degrees((spin.integral(z['angular_curves'])-
                    spin.integral(p['angular'][...,0,2])[...,None])/s['inertia'][...,None]),-45.,45.)

    def recompose(weights,coefficient):
        terms = z['terms'].copy()
        changes = z['angular_yaw_deg'] + (coefficient-1.)*.25*delta
        terms[...,1] = np.cumsum((changes*weights).sum(-1),axis=1)
        terms[...,2] = coefficient*np.cumsum((delta*weights).sum(-1),axis=1)
        angle = np.clip((terms*net['gain'][:terms.shape[1]]).sum(-1),-30.,30.)
        return spin.rotate(p['quaternion'],np.radians(angle))

    np.testing.assert_allclose(recompose(mass,1.),z['quaternion'],atol=1.e-10,rtol=0.)
    return dict(no_new_vision=blind['quaternion'],no_memory=reset['quaternion'],
                no_temperature=untuned['quaternion'],single_branch=recompose(mode,1.),
                no_integral=recompose(mass,0.)),blind['prob']


def signed(mass,branches,measured,previous,ids,draws):
    if not np.isfinite(mass).all() or (mass<0.).any() or not np.allclose(mass.sum(-1),1.):
        raise ValueError('Invalid signed hypothesis mass')
    peak = (mass*branches).sum(-1)
    truth = measured[:,4]
    target = spin_fit.labels(measured)
    confusion = np.zeros((3,3),int)
    np.add.at(confusion,(target,mass.argmax(-1)),1)
    return dict(observed=np.bincount(target,minlength=3).tolist(),expected=mass.sum(0).tolist(),
                confusion=confusion.tolist(),correct=int(confusion.trace()),
                brier=float(np.mean(((mass-np.eye(3)[target])**2).sum(-1))),
                absolute_error=comparison(ids,abs(previous-truth),abs(peak-truth),draws))


def components(root, cases, draws, training, loss):
    """Compare matched suffixes, never conditioning a prediction on future measurements."""
    rows, _ = spin_timing.records(root, cases)
    if not rows:
        return []
    net = spin.load()

    def stack(key):
        return np.stack([r[key] for r in rows])

    s = spin.signals(spin.base(net['prior']), *(stack(k) for k in spin_fit.INPUTS))
    o = spin.observe(*(stack(k) for k in spin.PAST), stack('props'))
    z = spin.predict(net,s,o)
    actual = stack('actual')[:,:,0,3:]
    y = spin_fit.distance(z['quaternion'],actual)
    variants,blind = alternatives(net,s,o,z)
    results = []
    for k in range(4):
        take = stack('h') > k
        if not take.any():
            results.append(dict(windows=0))
            continue
        ids = stack('index')[take]
        truth = [r['windows'][k] for r in rows if r['h']>k]
        error, p = y[take,k], z['prob'][take,k]
        np.testing.assert_allclose(error,[r['rotation_after_deg'] for r in truth],atol=1.e-5,rtol=0.)
        np.testing.assert_allclose(p,[r['tail_prob'] for r in truth],atol=1.e-6,rtol=0.)
        report = signed(z['angular_mass'][take,k],z['angular_peak'][take,k],stack('profile')[take,k],
                        z['parent']['angular'][take,k,4,0,2],ids,draws)
        out = dict(windows=len(ids),momentum=report)
        for label, view in variants.items():
            alt = spin_fit.distance(view[take,k],actual[take,k])
            out[label] = dict(angle_deg=comparison(ids,alt,error,draws))
        q = blind[take,k]
        event = error > spin.TAIL
        out['no_new_vision'].update(log_loss=comparison(ids,loss(q,event),loss(p,event),draws),
                                    prob_changed=int((abs(p-q)>1.e-6).sum()))
        results.append(out)
    return results


def review(p,obs,layout,goal,cache,past):
    """Replay both estimators on the exact same feasible actions."""
    pool = p['horizon']['finalists']
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    subset = [pool[i] for i in ids]
    xy = [f['commands'][0][:2] for f in subset]
    gaps = planner.sweep.assess(xy,cache['response128'],obs,layout)
    now, earlier = [], []

    def predict(net,state,commands,guides,*args):
        batch = state,[a[:1] for a in commands],[g[:1] for g in guides],*args
        spin.forecast(net,*batch,history=past,details=earlier,nospin=True)
        return spin.forecast(net,*batch,history=past,details=now)
    planner.lateral.rotation(cache,subset,obs,goal,p['estimated_friction'],p['estimated_mass'],
                             past[-1][3],layout,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,d,old,g in zip(ids,now,earlier,gaps,strict=True):
        recorded = p['descent128']['rows'][i]
        for k,v in d.items():
            np.testing.assert_allclose(recorded[k],v,rtol=0.,atol=1.e-6)
        rows[i] = planner.price(g,old,'full')
    return rows


def choice(plan, previous):
    """Substitute V131 probabilities on this approach only. Preserve all other fees."""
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
        for k in ('gap_mm', 'tilt', 'tilt_prob', 'mass', 'turns_deg'):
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
    return dict(proposed=current, proposed_v131=old, issued=selected,
                changed_contact=changed, available=len(valid), checked=sum(bool(r) for r in rows),
                flagged_v131=flagged(previous), flagged_v135=flagged(rows))


def ranking(root, cases):
    """Examine V135 sensitivity on the recorded V136 physically verified pool."""
    cache = incident.weights()
    cache['spin'] = spin.load()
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
            previous = review(p, data['observed'][j], layouts[split], data['goal'], cache, past)
            records.append(dict(split=split, case=case, push=j+1, **choice(p, previous)))
    issued = [r for r in records if r['issued'] is not None]
    return dict(searches=len(records), checked=sum(r['checked'] for r in records),
                multiple=sum(r['available'] > 1 for r in records),
                changed_proposal=sum(r['proposed'] != r['proposed_v131'] for r in records),
                changed_contact=sum(r['changed_contact'] for r in records),
                issued=len(issued), warnings_v131=sum(r['flagged_v131'] for r in issued),
                warnings_v135=sum(r['flagged_v135'] for r in issued),
                new_warnings=sum(r['flagged_v135'] and not r['flagged_v131'] for r in issued),
                cleared_warnings=sum(r['flagged_v131'] and not r['flagged_v135'] for r in issued),
                records=records)
