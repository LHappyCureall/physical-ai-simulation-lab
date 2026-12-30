"""Audit V142 reversals, robust RGB-D filtering and queue sensitivity."""
import numpy as np

from anchor_lab.spin_timing import comparison
from descent_lab import incident, spin_timing, planner
from pose_lab.audit import read
from rescue_lab.planner import risk as cautious
from unified_lab.arm_score import _scan
from vector_lab.spin_audit import refresh
from . import spin, spin_fit


def refresh_reference(cases,draws):
    """Score V139 from each of the same measured starting frames."""
    rows = []
    for case in cases:
        windows = [dict(push=w['push'],steps=[dict(rotation_after_deg=s['rotation_reference_deg'])
                                              for s in w['steps']]) for w in case['windows']]
        rows.append(dict(case,windows=windows))
    return refresh(rows,draws)


def jumps(current,reference):
    """A new start can improve some endpoints and introduce a severe miss on another."""
    if not current['layouts'] and not reference['layouts']:
        return []
    a,b = current['rows'],reference['rows']
    if [(q['split'],q['case']) for q in a] != [(q['split'],q['case']) for q in b]:
        raise ValueError('RGB-D refresh controls need identical layouts')
    out = []
    for i in range(3):
        row = dict(start_push=3+i)
        for name,records in [('v139',b),('v142',a)]:
            before,after = np.array([r['forecasts_deg'][i:i+2] for r in records]).T
            inc = after-before
            j = int(inc.argmax())
            row[name] = dict(improved=int((inc<0.).sum()),worse=int((inc>0.).sum()),
                             introduced=int(((before<=spin.TAIL)&(after>spin.TAIL)).sum()),
                             resolved=int(((before>spin.TAIL)&(after<=spin.TAIL)).sum()),
                             largest_change=dict(split=records[j]['split'],case=records[j]['case'],
                                                 increase_deg=float(inc[j])))
        out.append(row)
    return out


def alternatives(net,s,o,z):
    def variant(model=net,**kw):
        return spin.predict(model,s,o,parent=z['parent'],**kw)
    gains = net['gain'].copy()
    gains[:,5] = 0.
    return dict(no_drag=variant(dict(net,gain=gains)),
                no_new_vision=variant(dict(net,eye=np.zeros_like(net['eye']))),
                no_high=variant(no_high=True),no_reverse=variant(no_reverse=True),
                no_switch=variant(no_flip=True))


def event_score(target,prob,constant,idx,draws,loss,previous=None):
    """Every baseline has the same measured binary labels."""
    if target.dtype!=bool:
        raise ValueError('Expected binary labels')
    for p in [prob]+([] if previous is None else [previous]):
        if p.shape!=target.shape or not np.isfinite(p).all() or (p<0.).any() or (p>1.).any():
            raise ValueError('Invalid event probabilities')
    def score(p):
        return dict(expected=float(p.sum()),
                    brier=comparison(idx,(p-target)**2,(prob-target)**2,draws),
                    log_loss=comparison(idx,loss(p,target),loss(prob,target),draws))
    result = dict(observed=int(target.sum()),expected=float(prob.sum()),
                  constant=score(np.full_like(prob,constant)))
    if previous is not None:
        result['v139'] = score(previous)
    return result


def components(root, cases, draws, baseline, loss):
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
    variants = alternatives(net,s,o,z)
    labels = spin.reversed_spin(stack('profile'))
    prior = z['parent']
    switching = spin.between(stack('profile'))
    recoil = spin.recoil(stack('profile'),s['inertia'])
    regimes = np.array([c['split']=='high' for c in cases])
    earlier = spin_fit.distance(prior['quaternion'],actual)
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
        actual_rev = labels[take,k]
        high = regimes[ids]
        old = prior['reverse_prob'][take,k]
        observed = event_score(actual_rev,z['reverse_prob'][take,k],baseline[k]['reversal_rate'],
                               ids,draws,loss,old)
        reference = earlier[take,k]
        np.testing.assert_allclose(reference,[r['rotation_reference_deg'] for r in truth],atol=1.e-5,rtol=0.)
        def subset(other,mask):
            return comparison(ids[mask],other[mask],error[mask],draws)
        def binary(name,target,rate):
            return event_score(target,z[name][take,k],baseline[k][rate],ids,draws,loss)
        v = recoil[take,k]
        out = dict(windows=len(ids),reversal=observed,
                   high=binary('high_prob',high,'regime_rate'),
                   high_deg=subset(reference,high),other_deg=subset(reference,~high),
                   switch=binary('switch_prob',switching[take,k],'switch_rate') if k else None,
                   on_switch=subset(reference,switching[take,k]) if k else None,
                   on_reversal=subset(reference,actual_rev),no_reversal=subset(reference,~actual_rev),
                   high_reversals=int(actual_rev[high].sum()),
                   high_reversals_expected=float(z['reverse_prob'][take,k][high].sum()),
                   high_extreme=int((error[high]>spin.TAIL).sum()),
                   high_expected=float(p[high].sum()),
                   recoil_mae_deg=comparison(ids,abs(v),abs(z['recoil_deg'][take,k]-v),draws))
        event = error>spin.TAIL
        for label,view in variants.items():
            alt = spin_fit.distance(view['quaternion'][take,k],actual[take,k])
            q = view['prob'][take,k]
            out[label] = dict(angle_deg=comparison(ids,alt,error,draws),
                              on_reversal=subset(alt,actual_rev),high=subset(alt,high),
                              log_loss=comparison(ids,loss(q,event),loss(p,event),draws),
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
    now, earlier, changes = [], [], []

    def predict(net,state,commands,guides,*args):
        batch = state,[a[:1] for a in commands],[g[:1] for g in guides],*args
        old = spin.forecast(net,*batch,history=past,details=earlier,nospin=True)
        new = spin.forecast(net,*batch,history=past,details=now)
        for a,b in zip(old,new,strict=True):
            changes.append(float(abs(np.degrees(spin.wrap(b[1][0]-a[1][0])))))
        return new
    planner.lateral.rotation(cache,subset,obs,goal,p['estimated_friction'],p['estimated_mass'],
                             past[-1][3],layout,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,d,old,g,angle in zip(ids,now,earlier,gaps,changes,strict=True):
        recorded = p['descent128']['rows'][i]
        for k,v in d.items():
            np.testing.assert_allclose(recorded[k],v,rtol=0.,atol=1.e-6)
        rows[i] = dict(planner.price(g,old,'full'),change_deg=angle)
    return rows


def choice(plan, previous):
    """Substitute V139 probabilities on this approach only. Preserve all other fees."""
    d = plan['descent128']
    pool = plan['horizon']['finalists']
    rows = d['rows']
    valid = []
    for i, (a, b) in enumerate(zip(rows, previous, strict=True)):
        if (a is None) != (b is None):
            raise ValueError('Changed feasibility')
        if not a:
            continue
        if a['blocked'] != (b['blocked'] or a.get('risk_block', False)):
            raise ValueError('Changed hard safety decision')
        for k in ('gap_mm', 'tilt', 'tilt_prob', 'mass', 'turns_deg', 'angular_mass', 'angular_peak', 'angular_yaw_deg'):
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
    deltas = [q.get('change_deg',0.) for q in previous if q]
    chosen_angle = None if selected is None else previous[selected].get('change_deg',0.)
    return dict(proposed=current, proposed_v139=old, issued=selected, issued_angle_deg=chosen_angle,
                changed_yaw=sum(d>1.e-6 for d in deltas),
                changed_price=sum(abs(rows[i]['angular_m']-previous[i]['angular_m'])>1.e-12
                                  for i,a in enumerate(rows) if a),
                changed_contact=changed, available=len(valid), checked=sum(bool(r) for r in rows),
                flagged_v139=flagged(previous), flagged_v142=flagged(rows))


def ranking(root, cases):
    """Examine V142 sensitivity on the recorded V144 physically verified pool."""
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
                changed_yaw=sum(r['changed_yaw'] for r in records),
                changed_price=sum(r['changed_price'] for r in records),
                issued_yaw_updates=sum(r['issued_angle_deg']>1.e-6 for r in issued),
                issued_yaw_mean_deg=float(np.mean([r['issued_angle_deg'] for r in issued])) if issued else None,
                changed_proposal=sum(r['proposed'] != r['proposed_v139'] for r in records),
                changed_contact=sum(r['changed_contact'] for r in records),
                issued=len(issued), warnings_v139=sum(r['flagged_v139'] for r in issued),
                warnings_v142=sum(r['flagged_v142'] for r in issued),
                new_warnings=sum(r['flagged_v142'] and not r['flagged_v139'] for r in issued),
                cleared_warnings=sum(r['flagged_v139'] and not r['flagged_v142'] for r in issued),
                records=records)
