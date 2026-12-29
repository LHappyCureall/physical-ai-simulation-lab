"""V140. Trace physical drift, forecast accuracy and decisions over fixed candidate sets."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import contact,contact_data,contact_fit,contact_model,contact_risk,robot,safe

SEED = 140138
REPLICATES = 4000
TERMS = ('risk','rl','both')


def select(rows,term=None):
    """Remove one or both charges on the logged menu before the first approach."""
    if term not in (None,*TERMS):
        raise ValueError('Unknown pricing term')
    take_risk = term in ('risk','both')
    take_rl = term in ('rl','both')
    def score(i):
        r = rows[i]
        return r['total_m']-(r['risk_m'] if take_risk else 0.)-(r['rl_m'] if take_rl else 0.)
    valid = [i for i,r in enumerate(rows) if r and not (r['sweep_block'] or r['tip_block']
             or (r['risk_block'] and not take_risk))]
    return min(valid,key=score,default=None)


def identity(pool,i):
    return None if i is None else (pool[i]['body'],tuple(pool[i]['commands'][0]))


def sensitivity(rows,pool,proposed,selected):
    if len(rows)!=len(pool) or select(rows)!=proposed:
        raise ValueError('Recorded proposal differs from minimum-cost admissible queue')
    effects = {}
    for term in TERMS:
        alt = select(rows,term)
        action = identity(pool,proposed)
        other = identity(pool,alt)
        changed = action!=other
        delta = None
        if proposed is not None and alt is not None:
            xy = np.subtract(action[1][:4],other[1][:4]).reshape(2,2)
            delta = float(1000.*contact_model.norm(xy).max())
        effects[term] = dict(alternative=alt,queue=alt!=proposed,contact=changed,
                             issued=changed and selected is not None and identity(pool,selected)==action,
                             delta_mm=delta)
    return effects


def compare_prediction(expected,observed):
    if set(expected)!=set(observed):
        raise ValueError('Wrong prediction schema')
    for k,v in expected.items():
        if not np.allclose(v,observed[k],atol=1.e-7,rtol=1.e-8):
            raise ValueError('Forecast replay mismatch '+k)


def decision(z,log,k,net,critic):
    p = log['plans'][k]
    h,d = p['horizon'],p['descent128']
    pool,rows = h['finalists'],d['rows']
    proposed,selected = d['proposed'],d['selected']
    effects = sensitivity(rows,pool,proposed,selected)
    feasible = [i for i,c in enumerate(pool) if c['feasible']]
    if [i for i,r in enumerate(rows) if r is not None]!=feasible:
        raise ValueError('Forecast missing from a feasible option')
    history = contact_data.history(z,k)
    for i,step in enumerate(history):
        measured = log['hand_impulse_Ns'][i]
        if not np.isclose(measured,step[-1],atol=1.e-7,rtol=1.e-5):
            raise ValueError('Changed previous measured impulse')
        history[i] = (*step[:3],measured)
    args = (z['observed'][k],z['observed'][0],z['goal'],5-k,p['estimated_friction'],
            p['estimated_mass'],history,[pool[i] for i in feasible])
    predictions = contact.predict(net,*args)
    returns = safe.predict(critic,*args)
    for i,expected,q in zip(feasible,predictions,returns,strict=True):
        r = rows[i]
        compare_prediction(expected,r['phase'])
        compare_prediction(q,r['rl'])
        charge = min(.020,.018*expected['breach']+.0005*max(0.,expected['peak_mm']-15.))
        veto = expected['breach']>=.70
        if (not np.isclose(charge,r['risk_m'],atol=1.e-10,rtol=0.) or
                not np.isclose(safe.charge(q),r['rl_m'],atol=1.e-10,rtol=0.) or
                veto!=r['risk_block'] or r['blocked']!=(veto or r['sweep_block'] or r['tip_block'])):
            raise ValueError('Changed contact fees or blocked status')
    result = dict(push=k+1,candidates=len(feasible),vetoes=sum(rows[i]['risk_block'] for i in feasible),
                  proposed=proposed,selected=selected,effects=effects,execution=None)
    if selected is None:
        if k<len(z['actions']) or p['commands']:
            raise ValueError('Physical stroke without selection')
        return result
    if (selected not in feasible or rows[selected]['blocked'] or
            not np.array_equal(z['actions'][k],pool[selected]['commands'][0])):
        raise ValueError('Wrong issued first action')
    pred = rows[selected]['phase']
    displacement,peaks,event = contact_data.targets(z,k,z['state'][0,:,:2].astype(float))
    absolute = displacement+1000.*z['state'][z['ticks'][k],:,:2].astype(float)
    _,base = contact_model.features(*args)
    guide = base[feasible.index(selected)].copy()
    guide[:30] += np.tile(1000.*z['observed'][k,:,:2].ravel(),5)
    result['execution'] = dict(prediction=pred,guide=guide.tolist(),xy_mm=absolute.tolist(),
        drift_mm=peaks.tolist(),peak_mm=float(peaks.max()),event=event)
    return result


def trial(z,log,net,critic):
    decisions = [decision(z,log,k,net,critic) for k,p in enumerate(log['plans']) if 'descent128' in p]
    if [r['push'] for r in decisions if r['execution']]!=list(range(2,len(z['actions'])+1)):
        raise ValueError('Incomplete physical stroke attribution')
    xy = z['state'][:,:,:2].astype(float)
    peak = float(1000.*contact_model.norm(xy[:,1:]-xy[0,1:]).max())
    miss = float(1000.*np.linalg.norm(xy[-1,0]-z['goal']))
    return dict(split=log['split'],case=log['case'],reviews=decisions,
                success=miss<=10. and peak<=20.,miss_mm=miss,peak_mm=peak)


def arrays(items):
    y = np.array([np.r_[np.ravel(e['xy_mm']),e['drift_mm']] for e in items])
    p = np.array([np.r_[np.ravel(q['xy_mm']),[q[k+'_mm'] for k in contact_data.STAGES]]
                  for e in items for q in (e['prediction'],)])
    guide = np.array([e['guide'] for e in items])
    label = y[:,30:].max(1)>20.
    raw = np.array([e['prediction']['breach_raw'] for e in items])
    probability = np.array([e['prediction']['breach'] for e in items])
    return y,p,guide,label,raw,probability


def summarize(trials,base_rate):
    reviews = [d for t in trials for d in t['reviews']]
    items = [r['execution'] for r in reviews if r['execution']]
    out = dict(layouts=len(trials),reviews=len(reviews),issued=len(items),
        candidates=sum(d['candidates'] for d in reviews),vetoes=sum(d['vetoes'] for d in reviews))
    effects = {}
    for key in TERMS:
        entries = [d['effects'][key] for d in reviews]
        counts = {k:sum(int(e[k]) for e in entries) for k in ('queue','contact','issued')}
        effects[key] = dict(**counts,over_mm=sum((e['delta_mm'] or 0.)>1. for e in entries))
    out['sensitivity'] = effects
    if not items:
        return out
    y,p,guide,label,raw,prob = arrays(items)
    out.update(contact=contact_fit.scores(y,p),guide=contact_fit.scores(y,guide),
        raw=contact_risk.metrics(raw,label),calibrated=contact_risk.metrics(prob,label),
        constant=contact_risk.metrics(np.full(len(label),base_rate),label),
        crossings=dict(Counter(e['event'] for e in items if e['event'])),
        expected=float(prob.sum()),breaches=int(label.sum()))
    return out


def intervals(trials,base_rate):
    """Paired differences on the same strokes. Resample whole layouts within family."""
    rng = np.random.default_rng(SEED)
    rows = []
    for family in robot.FAMILIES:
        batch = []
        for t in trials:
            if t['split']!=family:
                continue
            items = [r['execution'] for r in t['reviews'] if r['execution']]
            if not items:
                batch.append([0.,0.,0.,0.])
                continue
            y,p,g,b,raw,cal = arrays(items)
            err = lambda a: abs(a[:,30:].max(1)-y[:,30:].max(1))
            brier = lambda q: np.square(q-b)
            batch.append([len(b),sum(err(p)-err(g)),sum(brier(cal)-brier(raw)),
                          sum(brier(cal)-brier(base_rate))])
        if not batch:
            raise ValueError('Missing family in uncertainty analysis')
        i = rng.integers(len(batch),size=(REPLICATES,len(batch)))
        rows.append(np.asarray(batch)[i].sum(1))
    total = sum(rows)
    if np.any(total[:,0]<=0.):
        raise ValueError('Empty stroke bootstrap')
    ci = np.quantile(total[:,1:]/total[:,:1],[.025,.975],axis=0).T.tolist()
    return dict(seed=SEED,samples=REPLICATES,peak_minus_guide_mm=ci[0],
                brier_minus_raw=ci[1],brier_minus_constant=ci[2])


def audit(root=robot.ROOT,publish=False):
    dest = root/'effects.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    files = {}
    def track(path):
        files[path.relative_to(root).as_posix()] = digest(path)
        return path
    base = read(track(root/'risk/fit.json'))['scores']['calibration']['calibrated']
    rate = base['events']/base['n']
    net,critic = contact.load(),safe.load()
    assets = {key+'_sha256':digest(file) for key,file in
        [('contact',contact.MODEL),('risk',contact.RISK),('safe',safe.MODEL)]}
    trials = []
    modes,spec,_ = robot.protocol('paired')
    for family in robot.FAMILIES:
        folder = root/'paired'/family
        manifest = read(track(folder/'manifest.json'))
        seed,count = spec[family][:2]
        roster = [f'{m}-{i:03d}' for i in range(count) for m in modes]
        expected = dict(split=family,block='paired',seed=seed,recordings=roster,
                        modes=list(modes),hz=240,shared_probe=True,**assets)
        if (any(manifest[k]!=v for k,v in expected.items()) or (folder/'failed.txt').exists()
                or track(folder/'complete.txt').read_text().strip()!='OK'):
            raise ValueError('Unexpected paired roster')
        for i in range(count):
            z,log = contact_data.read_trace(folder/f'full-{i:03d}',track)
            if (log['split'],log['mode'],log['case'],log['shared_probe'])!=(family,'full',i,True):
                raise ValueError('Unexpected paired continuation')
            trials.append(trial(z,log,net,critic))
    cohorts = {s:summarize([t for t in trials if t['split']==s],rate) for s in robot.FAMILIES}
    result = dict(assets=assets,inputs=files,trials=trials,summary=summarize(trials,rate),
                  cohorts=cohorts,ci95=intervals(trials,rate))
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V140 phase and fee audit')
    print({k:v for k,v in result['summary'].items() if k not in
           ('raw','calibrated','constant','guide','contact')},result['ci95'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path,nargs='?',default=robot.ROOT)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
