"""V111. Independent reconstruction of the completed and next-stroke angular momenta."""
import numpy as np

from anchor_lab import spin_timing as clock
from vector_lab.spin import MIN_SPIN
from . import spin,spin_fit,spin_windows


def profile_masks(stem):
    """Check both ends of the 200 ms profile against the measured stroke clock."""
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        ticks,speed = z['ticks'],np.linalg.norm(z['state'][:,0,10:13].astype(float),axis=1)
    for a,b in zip(ticks[:-1],ticks[1:],strict=True):
        sample = a+np.argmax(speed[a:b])+spin_windows.OFFSETS
        yield (a<=sample)&(sample<b)


def records(root,cases):
    rows,events = clock.records(root,cases)
    cache = {}
    for row in rows:
        i = row['index']
        if i not in cache:
            case = cases[i]
            stem = root/'paired'/case['split']/f"full-{case['case']:03d}"
            cache[i] = spin_windows.trajectory(stem)
            for obs,valid in zip(events[i],list(profile_masks(stem))[1:],strict=True):
                if bool(valid[-1])!=obs['complete'] or not valid[4]:
                    raise ValueError('Inconsistent peak clock')
                obs.update(profile_valid=valid.tolist(),profile_complete=bool(valid.all()))
        labels = spin_windows.aligned(cache[i],row['h'])
        np.testing.assert_array_equal(labels['seen'][-1],row['obs'])
        np.testing.assert_allclose(labels['impulses'][-1],row['props'][2],atol=1.e-9)
        np.testing.assert_allclose(labels['profile'][:,4],row['momentum'][:,2]*1000.,atol=1.e-9)
        row.update(labels)
    return rows,events


def ablate(net,s,o,z):
    """Change one pathway at a time on the same observed states and issued commands."""
    terms = z['terms']*net['gain']
    silent = dict(o,mask=np.zeros_like(o['mask']))
    muted = dict(net,sensor=np.zeros_like(net['sensor']))
    cold = spin.predict(net,s,silent)
    flat = spin.predict(muted,s,o)
    terms_only = lambda count:np.clip(terms[...,:count].sum(-1),-.75,.75)
    return dict(v106=np.zeros_like(z['shift']),v111=z['shift'],no_history=cold['shift'],
                no_sensor=flat['shift'],no_integral=terms_only(2),
                no_carry=np.clip(terms[...,0]+terms[...,2],-.75,.75)),cold,flat


def predict(rows,net,events):
    def stack(k):
        return np.stack([r[k] for r in rows])
    args = [stack(k) for k in spin_fit.INPUTS]
    s = spin.signals(net['prior'],*args)
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    z = spin.predict(net,s,o)
    truth = stack('actual')[:,:,0,3:]
    variants,cold,flat = ablate(net,s,o,z)
    errors = {k:spin_fit.errors(s['nominal'],truth,shift) for k,shift in variants.items()}
    defect = abs(z['inc'][...,0]+z['inc'][...,1]-z['inc'][...,2])
    measured_inc = stack('inc')
    def squared(estimate):
        return (((estimate-measured_inc)*1000.)**2).mean(-2)
    old_mse = squared(s['reference_inc'])
    new_mse = squared(z['inc'])
    results = []
    for i,r in enumerate(rows):
        j = int(r['completed'])-1
        push = j+2
        if push!=len(events[r['index']])-len(r['windows'])+2:
            raise ValueError('History count differs from recorded stroke')
        for k,step in enumerate(r['windows']):
            obs = events[r['index']][push+k-2]
            tests = {tag:float(y[i,k]) for tag,y in errors.items()}
            np.testing.assert_allclose([tests['v106'],tests['v111'],z['radius'][i,k],z['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],step['tail_prob']],
                atol=1.e-5,rtol=0.)
            duration = obs['duration_ms']
            prediction = dict(index=r['index'],horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,hit_prob=float(s['hit'][i,k]),
                early_prob=float(s['early'][i,k]),onset_pred_ms=float(s['onset'][i,k]*duration),
                geometry_ms=float(s['geometry'][i,k]*duration),correction_deg=float(np.degrees(z['shift'][i,k])),
                prior_deg=tests['v106'],error_deg=tests['v111'],radius_deg=float(z['radius'][i,k]),
                tail_prob=float(z['prob'][i,k]),alternatives=tests,closure_si=float(defect[i,k].max()),
                sensor_peak=float(z['observed'][i,j]),sensor_measured=float(r['previous'][j]),
                preceding_peak=float(z['curve'][i,k-1,4] if k else z['observed'][i,j]),
                preceding_measured=float(r['profile'][k-1,4] if k else r['previous'][j]),
                prior_peak=float(s['reference_peak'][i,k]),peak=float(z['curve'][i,k,4]),
                peak_measured=float(r['profile'][k,4]),profile=z['curve'][i,k].tolist(),
                profile_measured=r['profile'][k].tolist(),peak_no_history=float(cold['curve'][i,k,4]),
                peak_no_sensor=float(flat['curve'][i,k,4]),tail_no_history=float(cold['prob'][i,k]),
                tail_no_sensor=float(flat['prob'][i,k]),prior_mse=old_mse[i,k].tolist(),
                new_mse=new_mse[i,k].tolist(),phase_deg=np.degrees(s['bins'][i,k]).tolist(),
                phase_measured_deg=np.degrees(obs['bins']/s['inertia'][i,0]).tolist())
            prediction.update({key:v for key,v in obs.items() if key!='bins'})
            results.append(prediction)
    return results


def direction(rows):
    """Use the same minimum resolved angular momentum as V102, in mN m s."""
    def col(k):
        return np.array([r[k] for r in rows],dtype=float)
    current,previous = col('peak_measured'),col('preceding_measured')
    use = abs(current)>MIN_SPIN
    prior = abs(previous)>MIN_SPIN
    change = (current*previous<0.)&use&prior
    detected = (col('peak')*col('preceding_peak')<0.)&use&prior
    def correct(k):
        return int(((current*col(k)>0.)&use).sum())
    return dict(threshold=MIN_SPIN,resolved=int(use.sum()),v106=correct('prior_peak'),
                v111=correct('peak'),no_history=correct('peak_no_history'),no_sensor=correct('peak_no_sensor'),
                pairs=int((use&prior).sum()),reversals=int(change.sum()),predicted=int(detected.sum()),
                true_positive=int((change&detected).sum()),missed=int((change&~detected).sum()),
                false_positive=int((detected&~change).sum()),
                sign_right_on_reversal=int(((current*col('peak')>0.)&change).sum()))


def summary(rows,draws):
    if not rows:
        return dict(windows=0)
    def col(k):
        return np.array([r[k] for r in rows],dtype=float)
    ids = col('index').astype(int)
    def diff(a,b,root=False,ok=None):
        if ok is None:
            ok = np.ones(len(ids),bool)
        return clock.comparison(ids[ok],a[ok],b[ok],draws,root)
    measured = col('onset_measured_ms')
    hit = np.isfinite(measured)
    early = hit & (measured<=0.)
    later = hit & ~early
    def timing(base):
        return diff(abs(base-measured),abs(col('onset_pred_ms')-measured),ok=later)
    scores = {k:diff(np.array([r['alternatives'][k] for r in rows]),col('error_deg'))
              for k in rows[0]['alternatives'] if k!='v111'}
    complete = col('complete')>0.
    transfer = {k:diff(col('prior_mse')[:,j],col('new_mse')[:,j],True,complete)
                for j,k in enumerate(('target','rest','external'))}
    def peak(key):
        return diff((col(key)-col('peak_measured'))**2,(col('peak')-col('peak_measured'))**2,True)
    measured_profile = col('profile_measured')
    mse = (col('profile')-measured_profile)**2
    valid = col('profile_valid').astype(bool)
    sensor = diff(col('sensor_measured')**2,(col('sensor_peak')-col('sensor_measured'))**2,True)
    tail = col('error_deg')>spin.TAIL
    def brier(k):
        return diff((col(k)-tail)**2,(col('tail_prob')-tail)**2)
    return dict(windows=len(rows),layouts=len(set(ids)),hits=int(hit.sum()),early=int(early.sum()),
        new=int(later.sum()),expected_hits=float(col('hit_prob').sum()),
        brier=float(np.mean((hit-col('hit_prob'))**2)),
        early_brier=float(np.mean((early[hit]-col('early_prob')[hit])**2)) if hit.any() else None,
        onset_ms=timing(col('geometry_ms')),constant_ms=timing(.65*col('duration_ms')),
        mean_abs_delta_deg=float(abs(col('correction_deg')).mean()),closure_si=float(col('closure_si').max()),
        profiles=int(complete.sum()),angular_transfer=transfer,alternatives=scores,
        peak=peak('prior_peak'),peak_no_history=peak('peak_no_history'),peak_no_sensor=peak('peak_no_sensor'),
        sensor=sensor,tail_no_history=brier('tail_no_history'),tail_no_sensor=brier('tail_no_sensor'),
        direction=direction(rows),profile_counts=valid.sum(0).tolist(),
        complete_profiles=int(valid.all(1).sum()),
        profile=diff((measured_profile**2).mean(1),mse.mean(1),True),
        full_profile=diff((measured_profile**2).mean(1),mse.mean(1),True,valid.all(1)),
        profile_observed_rmse=[float(np.sqrt(mse[m,k].mean())) if m.any() else None
                               for k,m in enumerate(valid.T)],
        profile_rmse=np.sqrt(mse.mean(0)).tolist(),
        phase_rmse_deg=np.sqrt(((col('phase_deg')-col('phase_measured_deg'))**2).mean(0)).tolist())


def audit(root,cases,draws):
    source,truth = records(root,cases)
    net = spin.load()
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,truth))
    result = dict(hz=240,phase_edges=clock.spin_windows.PHASES.tolist(),
        offsets_ms=(spin.CLOCK*1000.).tolist(),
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
