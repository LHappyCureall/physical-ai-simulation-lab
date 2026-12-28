"""Match V106 predictions to measured target-neighbor impacts and spin integrals."""
import numpy as np

from bound_lab.windows import labels as impulses
from pose_lab.audit import read
from stage_lab import windows as base
from . import robot,spin,spin_fit,spin_windows


def measured(stem):
    """The motion clock starts at the first commanded forward tick."""
    timing = spin_windows.phases(stem)
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        ticks,contact,phase = z['ticks'],z['contact'],z['phase']
        speed = np.linalg.norm(z['state'][:,0,10:13].astype(float),axis=-1)
    rows = []
    for i,(a,b) in enumerate(zip(ticks[:-1],ticks[1:],strict=True)):
        start = np.flatnonzero(phase[a:b]==2)[0]
        active = np.flatnonzero((contact[a:b,0,1:]>1.e-7).any(-1))
        first = last = None
        if len(active):
            first = float((active[0]-start)/.24)
            last = float((active[-1]-start)/.24)
            np.testing.assert_allclose(first,timing[i,1]*timing[i,2]*1000.,rtol=0.,atol=1.e-9)
        complete = bool(int(speed[a:b].argmax())+24<b-a)
        rows.append(dict(onset_measured_ms=first,last_measured_ms=last,complete=complete,
                         start_tick=int(a+start),duration_ms=float(timing[i,2]*1000.),
                         hit_ticks=len(active),bins=timing[i,3:]))
    return rows


def records(root,cases):
    cache = base.planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,events,layouts = [],[],{}
    try:
        for i,c in enumerate(cases):
            s = c['split']
            folder = root/'paired'/s
            if s not in layouts:
                manifest = read(folder/'manifest.json')
                layouts[s] = base._scan(folder/'scan.npz',manifest['scan_sha256'])[2]
            stem = folder/f"full-{c['case']:03d}"
            timeline,transfer = measured(stem)[1:],impulses(stem)
            if len(timeline)!=len(c['windows']) or len(transfer)!=len(timeline)+1:
                raise ValueError('Missing post-probe forecast')
            events.append(timeline)
            for sample,win in zip(base.examples(stem,layouts[s],cache),c['windows'],strict=True):
                k,n = win['push']-1,sample['h']
                if n!=len(win['steps']) or k+n!=len(transfer):
                    raise ValueError('Mismatched impulse labels')
                pos = k+np.minimum(np.arange(4),n-1)
                rows.append(dict(**sample,index=i,windows=win['steps'],inc=transfer[pos]))
    finally:
        cache['engine'].close()
    return rows,events


def ablate(net,s,z):
    """Re-evaluate only the angular head on identical inputs."""
    def corrected(signals,r):
        terms = spin.alternatives(s,signals,r)
        return np.clip((terms*net['gain']).sum(-1),-.32,.32)
    def recompute(key):
        modified = dict(net)
        modified[key] = np.zeros_like(modified[key])
        return spin.predict(modified,s,training=True)['shift']
    # u=1 gives trust 0.625 and retention 0.65. Hold those constants for every
    # command while preserving the per-step increment estimated by the model.
    inc = z['history']-z['keep']*spin.lag(z['history'])
    uniform = inc.copy()
    for k in range(1,uniform.shape[1]):
        uniform[:,k] += .65*uniform[:,k-1]
    fixed = dict(z,history=uniform,trust=np.full_like(inc,.625))
    local = dict(z,history=inc)
    terms = z['terms']*net['gain']
    return dict(v102=np.zeros_like(inc),v106=z['shift'],constant_onset=recompute('clock'),
                no_transfer=recompute('transfer'),no_memory=corrected(z,local),
                fixed_uncertainty=corrected(z,fixed),
                no_area_term=np.clip(terms[...,:3].sum(-1),-.32,.32))


def predict(rows,net,events):
    def stack(key):
        return np.stack([r[key] for r in rows])
    inputs = [stack(k) for k in spin_fit.INPUTS]
    s = spin.signals(net['prior'],*inputs)
    z = spin.predict(net,s)
    truth = stack('actual')[:,:,0,3:]
    errors = {k:spin_fit.errors(s['nominal'],truth,y) for k,y in ablate(net,s,z).items()}
    defect = abs(z['inc'][...,0]+z['inc'][...,1]-z['inc'][...,2])
    # The transfer head updates the balanced V98 profile inside V102. Also
    # compare against the V102 mixture itself, including both sign branches.
    parent = net['prior']
    old = spin.prior.predict(parent,spin.prior.signals(parent['prior'],*inputs))
    before = (old['weights'][...,None,None]*old['inc']).sum(-3)
    measured_inc = stack('inc')
    def squared(estimate):
        return (((estimate-measured_inc)*1000.)**2).mean(-2)
    old_mse = squared(before)
    new_mse = squared(z['inc'])
    base_mse = squared(s['phase'][...,1:].reshape(z['inc'].shape)*.001)
    results = []
    for i,r in enumerate(rows):
        push = len(events[r['index']])-len(r['windows'])+2
        for k,step in enumerate(r['windows']):
            obs = events[r['index']][push+k-2]
            tests = {tag:float(y[i,k]) for tag,y in errors.items()}
            np.testing.assert_allclose([tests['v102'],tests['v106'],z['radius'][i,k],z['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],step['tail_prob']],
                atol=1.e-5,rtol=0.)
            ms = obs['duration_ms']
            prediction = dict(index=r['index'],horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,hit_prob=float(z['hit'][i,k]),
                early_prob=float(z['early'][i,k]),onset_pred_ms=float(z['onset'][i,k]*ms),
                geometry_ms=float(s['geometry'][i,k]*ms),trust=float(z['trust'][i,k]),
                keep=float(z['keep'][i,k]),correction_deg=float(np.degrees(z['shift'][i,k])),
                prior_deg=tests['v102'],error_deg=tests['v106'],radius_deg=float(z['radius'][i,k]),
                tail_prob=float(z['prob'][i,k]),alternatives=tests,
                closure_si=float(defect[i,k].max()),base_mse=base_mse[i,k].tolist(),
                prior_mse=old_mse[i,k].tolist(),new_mse=new_mse[i,k].tolist(),
                phase_deg=np.degrees(z['bins'][i,k]).tolist(),
                phase_measured_deg=np.degrees(obs['bins']/s['inertia'][i,0]).tolist())
            prediction.update({key:v for key,v in obs.items() if key!='bins'})
            results.append(prediction)
    return results


def comparison(ids,left,right,draws,root=False):
    """A window-weighted point estimate with whole-layout paired resampling."""
    if not len(ids):
        return None
    n = draws.shape[1]
    counts = np.bincount(ids,minlength=n)[draws].sum(1)
    ok = counts>0
    convert = np.sqrt if root else np.asarray
    def averages(x):
        totals = np.bincount(ids,weights=x,minlength=n)[draws].sum(1)
        return convert(totals[ok]/counts[ok])
    ci = np.percentile(averages(left)-averages(right),[2.5,97.5])
    return dict(first=float(convert(np.mean(left))),second=float(convert(np.mean(right))),
                gain_ci95=ci.tolist())


def summary(rows,draws):
    if not rows:
        return dict(windows=0)
    def f(k):
        return np.array([q[k] for q in rows],dtype=float)
    ids = f('index').astype(int)
    def diff(a,b,root=False):
        return comparison(ids,a,b,draws,root)
    actual = f('onset_measured_ms')
    hit = np.isfinite(actual)
    early = hit & (actual<=0.)
    later = hit & ~early
    def timing(key):
        return comparison(ids[later],abs(f(key)[later]-actual[later]),
                          abs(f('onset_pred_ms')[later]-actual[later]),draws)
    baseline = .65*f('duration_ms')
    fixed = comparison(ids[later],abs(baseline[later]-actual[later]),
                       abs(f('onset_pred_ms')[later]-actual[later]),draws)
    scores = {k:diff(np.array([r['alternatives'][k] for r in rows]),f('error_deg'))
              for k in rows[0]['alternatives'] if k!='v106'}
    quantities = ('target','rest','external')
    complete = f('complete')>0.
    def profile(x,y):
        return comparison(ids[complete],x[complete],y[complete],draws,True)
    transfer = {k:profile(f('prior_mse')[:,j],f('new_mse')[:,j]) for j,k in enumerate(quantities)}
    base = profile(f('base_mse').mean(1),f('new_mse').mean(1))
    delta = f('phase_deg')-f('phase_measured_deg')
    return dict(windows=len(rows),layouts=len(set(ids)),hits=int(hit.sum()),early=int(early.sum()),
        new=int(later.sum()),expected_hits=float(f('hit_prob').sum()),
        brier=float(np.mean((hit-f('hit_prob'))**2)),
        early_brier=float(np.mean((early[hit]-f('early_prob')[hit])**2)) if hit.any() else None,
        onset_ms=timing('geometry_ms'),constant_ms=fixed,mean_trust=float(f('trust').mean()),
        mean_abs_delta_deg=float(abs(f('correction_deg')).mean()),closure_si=float(f('closure_si').max()),
        profiles=int(complete.sum()),angular_transfer=transfer,v98_impulse=base,alternatives=scores,
        phase_rmse_deg=np.sqrt((delta**2).mean(0)).tolist())


def audit(root,cases,draws):
    source,truth = records(root,cases)
    net = spin.load()
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,truth))
    result = dict(hz=240,phase_edges=spin_windows.PHASES.tolist(),
        rows=[dict(index=i,split=c['split'],case=c['case'],steps=[]) for i,c in enumerate(cases)],
        all=[],repeat=[],four_steps=[])
    for k in range(1,5):
        rows = [r for r in data if r['horizon']==k]
        result['all'].append(summary(rows,draws))
        result['repeat'].append(summary([r for r in rows if r['repeated']],draws))
        if k==1:
            for r in rows:
                group = result['rows'][r['index']]['steps']
                if r['push']!=len(group)+2:
                    raise ValueError('Missing an issued command')
                group.append(r)
        if k==4:
            result['four_steps'] = rows
    return result
