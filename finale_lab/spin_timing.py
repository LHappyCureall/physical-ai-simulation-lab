"""V120. Test three-axis transport forecasts on the very same executed commands."""
import numpy as np

from anchor_lab import spin_timing as clock
from rescue_lab.spin_timing import records as windows
from reserve_lab.spin_timing import classify,mode_scores
from . import spin,spin_fit,spin_windows
from .spin import MIN_SPIN


def records(root,cases):
    rows,events = windows(root,cases)
    for case,timeline in zip(cases,events,strict=True):
        stem = root/'paired'/case['split']/f"full-{case['case']:03d}"
        angular,tilt = spin_windows.profiles(stem)
        for event,a,b in zip(timeline,angular[1:],tilt[1:],strict=True):
            event.update(angular_measured=a.tolist(),tilt_measured=b.tolist())
    for row in rows:
        measured = np.asarray([e['angular_measured'] for e in events[row['index']]])
        h = row['h']
        row['angular'] = measured[len(measured)-h+np.minimum(np.arange(4),h-1)]
        np.testing.assert_allclose(row['angular'][:,4,0,:],row['momentum']*1000.,atol=1.e-8,rtol=0.)
    return rows,events


def ablate(net,direct,s,o,z,measured):
    """Future impulses are substituted only for the explicitly named oracle."""
    a = z['parent']
    sensor = net['prior']['prior']
    silent = dict(o,mask=np.zeros_like(o['mask']))
    muted = dict(net,prior=dict(net['prior'],prior=dict(sensor,sensor=np.zeros_like(sensor['sensor']))))
    cold,flat = spin.predict(net,s,silent),spin.predict(muted,s,o)
    control = spin.predict(direct,s,o,parent=a)
    heading = s['nominal']+a['shift']
    def apply(terms=z['terms'],tilt=z['rotation_xy']):
        return spin.apply_terms(heading,terms,tilt,net['gain'])[0]
    def modify(**kw):
        return apply(*spin.terms(net,s,a,dict(z,**kw)))
    isolated = z['response'].copy()
    isolated[...,1:,:] = 0.
    output = dict(v115=spin.compose(heading,np.zeros_like(z['terms'])),v119=z['quaternion'],
                  direct=control['quaternion'],no_history=cold['quaternion'],no_sensor=flat['quaternion'],
                  no_rest=modify(response=isolated),no_tilt=apply(tilt=np.zeros_like(z['rotation_xy'])),
                  no_integral=apply(z['terms']*np.array([1.,1.,0.])))
    residual = measured.copy()
    residual[...,0,2] -= a['curve']
    output['oracle_angular'] = modify(response=np.arcsinh(residual/spin.UNITS),curve=measured[...,0,2])
    return output,cold,flat,control


def predict(rows,net,direct,events):
    def stack(k):
        return np.stack([r[k] for r in rows])
    args = [stack(k) for k in spin_fit.INPUTS]
    s = spin.signals(net['prior']['prior']['prior'],*args)
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    z = spin.predict(net,s,o)
    truth = stack('actual')[:,:,0,3:]
    measured = stack('profile')[...,4]
    variants,cold,flat,control = ablate(net,direct,s,o,z,stack('angular'))
    errors = {k:spin_fit.distance(q,truth) for k,q in variants.items()}
    inc = z['exchange']
    defect = abs(inc[...,0,:]+inc[...,1,:]-inc[...,2,:])
    parent = z['parent']
    prior_net = net['prior']
    features = spin.prior.features(s,parent['parent'])
    raw = spin.prior.profiles(dict(prior_net,sign_temp=np.ones(4),active_temp=np.ones(4),
                                   active_bias=np.zeros(4)),features)
    measured_inc = stack('inc')
    def squared(estimate):
        return (((estimate-measured_inc)*1000.)**2).mean(-2)
    old_mse = squared(z['parent']['inc'])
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
            np.testing.assert_allclose([tests['v115'],tests['v119'],z['radius'][i,k],z['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],step['tail_prob']],
                atol=1.e-5,rtol=0.)
            duration = obs['duration_ms']
            prediction = dict(index=r['index'],horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,hit_prob=float(s['hit'][i,k]),
                early_prob=float(s['early'][i,k]),onset_pred_ms=float(s['onset'][i,k]*duration),
                geometry_ms=float(s['geometry'][i,k]*duration),correction_deg=float(np.degrees(z['correction'][i,k])),
                prior_deg=tests['v115'],error_deg=tests['v119'],radius_deg=float(z['radius'][i,k]),
                tail_prob=float(z['prob'][i,k]),alternatives=tests,closure_si=float(defect[i,k].max()),
                sensor_peak=float(z['observed'][i,j]),sensor_measured=float(r['previous'][j]),
                preceding_peak=float(z['curve'][i,k-1,4] if k else z['observed'][i,j]),
                preceding_measured=float(r['profile'][k-1,4] if k else r['previous'][j]),
                prior_peak=float(z['parent']['curve'][i,k,4]),peak=float(z['curve'][i,k,4]),
                peak_measured=float(r['profile'][k,4]),profile=z['curve'][i,k].tolist(),
                profile_measured=r['profile'][k].tolist(),peak_no_history=float(cold['curve'][i,k,4]),
                peak_no_sensor=float(flat['curve'][i,k,4]),tail_no_history=float(cold['prob'][i,k]),
                tail_no_sensor=float(flat['prob'][i,k]),prior_mse=old_mse[i,k].tolist(),
                new_mse=new_mse[i,k].tolist(),phase_deg=np.degrees(s['bins'][i,k]).tolist(),
                phase_measured_deg=np.degrees(obs['bins']/s['inertia'][i,0]).tolist())
            prediction.update(angular=z['angular'][i,k].tolist(),tilt=z['tilt'][i,k].tolist(),
                quaternion=z['quaternion'][i,k].tolist(),mode_prob=parent['weights'][i,k].tolist(),
                mode_uncalibrated=raw['weights'][i,k].tolist(),mode_peak=parent['branch'][i,k,:,4].tolist(),
                mode_profile=parent['branch'][i,k].tolist(),predicted_mode=int(parent['weights'][i,k].argmax()),
                measured_mode=int(classify(measured[i,k])),positive=float(parent['positive'][i,k]),
                positive_uncalibrated=float(raw['positive'][i,k]),direct_tail=float(control['prob'][i,k]))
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
    return dict(threshold=MIN_SPIN,resolved=int(use.sum()),v115=correct('prior_peak'),
                v119=correct('peak'),no_history=correct('peak_no_history'),no_sensor=correct('peak_no_sensor'),
                pairs=int((use&prior).sum()),reversals=int(change.sum()),predicted=int(detected.sum()),
                true_positive=int((change&detected).sum()),missed=int((change&~detected).sum()),
                false_positive=int((detected&~change).sum()),
                sign_right_on_reversal=int(((current*col('peak')>0.)&change).sum()))


def transport(rows):
    """Exclude measurements outside the stroke. Keep all three spatial axes."""
    valid = np.asarray([r['profile_valid'] for r in rows],dtype=bool)
    a,b = [np.asarray([r[k] for r in rows]) for k in ('angular','angular_measured')]
    def metric(pred,true):
        def rmse(x):
            return np.sqrt(np.mean(x*x,axis=0)).tolist()
        return dict(samples=len(pred),zero_rmse=rmse(true),rmse=rmse(pred-true))
    # Shape [4,3] for profiles, [3,3] for target, rest, net impulse.
    curves = metric(a[valid],b[valid])
    def differences(x):
        changes = np.diff(x[:,[4,5,6,8]],axis=1)
        return np.stack((changes[:,:,0],changes[:,:,1:].sum(2),changes.sum(2)),axis=-2)
    active = valid[:,[4,5,6]]&valid[:,[5,6,8]]
    change = metric(differences(a)[active],differences(b)[active]) if active.any() else None
    p,q = [np.asarray([r[k] for r in rows]) for k in ('tilt','tilt_measured')]
    tilt = dict(mae_deg=abs(p-q).mean(0).tolist(),zero_mae_deg=q.mean(0).tolist(),
                predicted_over_10=(p>10.).sum(0).tolist(),over_10=(q>10.).sum(0).tolist(),
                maximum_measured_deg=q.max(0).tolist(),maximum_predicted_deg=p.max(0).tolist())
    return dict(curves=curves,increments=change,tilt=tilt)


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
              for k in rows[0]['alternatives'] if k!='v119'}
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
        tail_direct=brier('direct_tail'),
        modes=mode_scores(rows,draws),direction=direction(rows),profile_counts=valid.sum(0).tolist(),
        transport_3d=transport(rows),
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
    direct = spin.load(spin.DIR/'direct.npz')
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,direct,truth))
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
