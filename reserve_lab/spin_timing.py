"""Independent mode diagnostics on the actual command suffixes of V116."""
import numpy as np

from anchor_lab import spin_timing as clock
from rescue_lab.spin_timing import records
from . import spin,spin_fit
from .spin import MIN_SPIN


def classify(peak):
    return np.where(abs(peak)<=spin.MIN_SPIN,1,np.where(peak>0.,2,0))


def ablate(net,uniform,s,o,z,measured):
    """All conditioning on future measurements happens only in oracle diagnostics."""
    parent = z['parent']
    x = spin.features(s,parent)
    silent = dict(o,mask=np.zeros_like(o['mask']))
    muted = dict(net,prior=dict(net['prior'],sensor=np.zeros_like(net['prior']['sensor'])))
    cold,flat = spin.predict(net,s,silent),spin.predict(muted,s,o)
    plain = spin.predict(uniform,s,o,parent=parent)
    def correction(terms):
        return parent['shift']+np.clip((terms*net['gain']).sum(-1),-.75,.75)
    def mode(weights):
        return correction(spin.candidates(s,x,z,weights)[1])
    def hard(which):
        return mode(np.eye(3)[which])
    equal = np.full_like(z['weights'],1./3.)
    raw = spin.profiles(dict(net,sign_temp=np.ones(4),active_temp=np.ones(4),active_bias=np.zeros(4)),x)
    variants = dict(v111=parent['shift'],v115=z['shift'],no_replay=plain['shift'],
                    no_history=cold['shift'],no_sensor=flat['shift'],
                    no_integral=correction(z['terms']*np.array([1.,1.,0.])),
                    hard_gate=hard(z['weights'].argmax(-1)),equal_gate=mode(equal),
                    uncalibrated_gate=mode(raw['weights']),oracle_mode=hard(classify(measured)))
    # Change the last mode only. Earlier commands retain their calibrated mixture.
    changes = []
    for m in range(3):
        future = spin.candidates(s,x,z,np.broadcast_to(np.eye(3)[m],equal.shape))[1]
        changes.append(correction(future+spin.lag((z['terms']-future)*np.array([0.,1.,1.]))))
    return variants,cold,flat,changes,raw,plain


def predict(rows,net,uniform,events):
    def stack(k):
        return np.stack([r[k] for r in rows])
    args = [stack(k) for k in spin_fit.INPUTS]
    s = spin.signals(net['prior']['prior'],*args)
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    z = spin.predict(net,s,o)
    truth = stack('actual')[:,:,0,3:]
    measured = stack('profile')[...,4]
    variants,cold,flat,changes,raw,plain = ablate(net,uniform,s,o,z,measured)
    modes = np.stack([spin_fit.errors(s['nominal'],truth,a) for a in changes],-1)
    errors = {k:spin_fit.errors(s['nominal'],truth,shift) for k,shift in variants.items()}
    errors['oracle_best_last'] = modes.min(-1)
    defect = abs(z['inc'][...,0]+z['inc'][...,1]-z['inc'][...,2])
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
            np.testing.assert_allclose([tests['v111'],tests['v115'],z['radius'][i,k],z['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],step['tail_prob']],
                atol=1.e-5,rtol=0.)
            duration = obs['duration_ms']
            prediction = dict(index=r['index'],horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,hit_prob=float(s['hit'][i,k]),
                early_prob=float(s['early'][i,k]),onset_pred_ms=float(s['onset'][i,k]*duration),
                geometry_ms=float(s['geometry'][i,k]*duration),correction_deg=float(np.degrees(z['correction'][i,k])),
                prior_deg=tests['v111'],error_deg=tests['v115'],radius_deg=float(z['radius'][i,k]),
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
            prediction.update(mode_prob=z['weights'][i,k].tolist(),mode_uncalibrated=raw['weights'][i,k].tolist(),
                mode_peak=z['branch'][i,k,:,4].tolist(),mode_profile=z['branch'][i,k].tolist(),
                mode_error_deg=modes[i,k].tolist(),predicted_mode=int(z['weights'][i,k].argmax()),
                measured_mode=int(classify(measured[i,k])),positive=float(z['positive'][i,k]),
                positive_uncalibrated=float(raw['positive'][i,k]),no_replay_tail=float(plain['prob'][i,k]))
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
    return dict(threshold=MIN_SPIN,resolved=int(use.sum()),v111=correct('prior_peak'),
                v115=correct('peak'),no_history=correct('peak_no_history'),no_sensor=correct('peak_no_sensor'),
                pairs=int((use&prior).sum()),reversals=int(change.sum()),predicted=int(detected.sum()),
                true_positive=int((change&detected).sum()),missed=int((change&~detected).sum()),
                false_positive=int((detected&~change).sum()),
                sign_right_on_reversal=int(((current*col('peak')>0.)&change).sum()))


def mode_scores(rows,draws):
    """Report multiclass Brier scores and a conditional positive-sign reliability table."""
    def col(k):
        return np.asarray([r[k] for r in rows])
    truth = col('measured_mode')
    active = truth!=1
    p,q = col('mode_prob'),col('mode_uncalibrated')
    if np.any(p<0.) or np.any(p>1.):
        raise ValueError('Invalid mode probabilities')
    np.testing.assert_allclose(p.sum(1),1.,rtol=0.,atol=1.e-12)
    one = np.eye(3)[truth]
    counts = np.zeros((3,3),dtype=int)
    np.add.at(counts,(truth,col('predicted_mode')),1)
    def compare(a,b,mask):
        return clock.comparison(col('index')[mask],a[mask],b[mask],draws,False)
    sign = truth==2
    pos = col('positive')
    bins = np.minimum((pos*5).astype(int),4)
    table = []
    for j in range(5):
        use = active&(bins==j)
        table.append(dict(low=j/5.,high=(j+1)/5.,windows=int(use.sum()),
                          observed=int(sign[use].sum()),expected=float(pos[use].sum())))
    return dict(confusion=counts.tolist(),correct=int(np.trace(counts)),
                brier=compare(((q-one)**2).sum(-1),((p-one)**2).sum(-1),slice(None)),
                positive_brier=compare((col('positive_uncalibrated')-sign)**2,(pos-sign)**2,active),
                sign_bins=table,expected=p.sum(0).tolist(),measured=one.sum(0).astype(int).tolist())


def replay_effect(rows,draws):
    """Describe test errors by V111's measured residual, with a separately fitted control."""
    y = np.array([[r['alternatives'][k] for k in ('v111','no_replay','v115')] for r in rows])
    ids = np.array([r['index'] for r in rows])
    groups = np.searchsorted([spin.TAIL,2.*spin.TAIL],y[:,0],side='left')
    results = []
    for j in range(3):
        use = groups==j
        baseline,uniform,weighted = y[use].T
        results.append(dict(windows=int(use.sum()),layouts=len(set(ids[use])),
            parent_deg=float(baseline.mean()) if len(baseline) else None,
            comparison=clock.comparison(ids[use],uniform,weighted,draws),
            uniform_tail=int((uniform>spin.TAIL).sum()),replayed_tail=int((weighted>spin.TAIL).sum())))
    return results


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
              for k in rows[0]['alternatives'] if k!='v115'}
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
        tail_no_replay=brier('no_replay_tail'),
        modes=mode_scores(rows,draws),direction=direction(rows),profile_counts=valid.sum(0).tolist(),
        replay_by_parent_error=replay_effect(rows,draws),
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
    uniform = spin.load(spin.DIR/'uniform.npz')
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,uniform,truth))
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
