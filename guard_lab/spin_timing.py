"""Reconstruct V124 contact sequences and compare the V123 specialists at fixed commands."""
import numpy as np

from anchor_lab.spin_timing import comparison
from finale_lab.spin_timing import direction,records,transport
from reserve_lab.spin_timing import classify

from . import spin,spin_fit


def ablate(net,uniform,s,o):
    """Keep the forecast inputs fixed. None of the runs has access to future measurements."""
    z = spin.predict(net,s,o)
    parent = z['parent']
    def run(model,features=s):
        return spin.predict(model,features,o,parent=parent)
    flat = run(dict(net,memory=np.zeros_like(net['memory'])))
    gain = net['gain'].copy()
    gain[:,1] = 0.
    ordinary = run(dict(net,gain=gain))
    control = run(uniform)
    neutral = dict(s,strike=np.broadcast_to(net['mean'][:7],s['strike'].shape))
    geometry = run(net,neutral)
    return dict(v119=parent,v123=z,no_replay_head=ordinary,uniform=control,
                no_memory=flat,no_sweep=geometry)


def predict(rows,net,uniform,events):
    def stack(key):
        return np.stack([r[key] for r in rows])
    args = [stack(key) for key in spin_fit.INPUTS]
    s = spin.signals(net['prior']['prior']['prior']['prior'],*args)
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    models = ablate(net,uniform,s,o)
    z,p = models['v123'],models['v119']
    modes = p['parent']
    prior = net['prior']
    sensor = prior['prior']['prior']
    cold = spin.prior.predict(prior,s,dict(o,mask=np.zeros_like(o['mask'])))
    silent = dict(sensor,sensor=np.zeros_like(sensor['sensor']))
    muted = spin.prior.predict(dict(prior,prior=dict(prior['prior'],prior=silent)),s,o)
    errors = {k:spin_fit.distance(v['quaternion'],stack('actual')[:,:,0,3:])
              for k,v in models.items()}
    inc = p['exchange']
    defect = abs(inc[...,0,:]+inc[...,1,:]-inc[...,2,:])
    result = []
    for i,row in enumerate(rows):
        j = int(row['completed'])-1
        push = j+2
        if push!=len(events[row['index']])-len(row['windows'])+2:
            raise ValueError('Missing history')
        for k,step in enumerate(row['windows']):
            measured = events[row['index']][push+k-2]
            variants = {key:float(v[i,k]) for key,v in errors.items()}
            np.testing.assert_allclose(
                [variants['v119'],variants['v123'],z['radius'][i,k],z['prob'][i,k],
                 p['radius'][i,k],p['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],
                 step['tail_prob'],step['radius_reference_deg'],step['tail_reference_prob']],
                atol=1.e-5,rtol=0.)
            sample = dict(index=row['index'],horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,alternatives=variants,prior_deg=variants['v119'],
                error_deg=variants['v123'],correction_deg=float(np.degrees(z['correction'][i,k])),
                gate=float(z['gate'][i,k]),radius_deg=float(z['radius'][i,k]),
                tail_prob=float(z['prob'][i,k]),prior_tilt=p['tilt'][i,k].tolist(),
                tilt=z['tilt'][i,k].tolist(),tilt_prob=z['tilt_prob'][i,k].tolist(),
                angular=z['angular'][i,k].tolist(),quaternion=z['quaternion'][i,k].tolist(),
                closure_si=float(defect[i,k].max()),profile=p['curve'][i,k].tolist(),
                profile_measured=row['profile'][k].tolist(),peak=float(p['curve'][i,k,4]),
                peak_no_history=float(cold['curve'][i,k,4]),peak_no_sensor=float(muted['curve'][i,k,4]),
                peak_measured=float(row['profile'][k,4]),prior_peak=float(modes['curve'][i,k,4]),
                sensor_measured=float(row['previous'][j]),sensor_peak=float(p['observed'][i,j]),
                preceding_peak=float(p['curve'][i,k-1,4] if k else p['observed'][i,j]),
                preceding_measured=float(row['profile'][k-1,4] if k else row['previous'][j]),
                mode_prob=modes['weights'][i,k].tolist(),mode_peak=modes['branch'][i,k,:,4].tolist(),
                mode_profile=modes['branch'][i,k].tolist(),predicted_mode=int(modes['weights'][i,k].argmax()),
                measured_mode=int(classify(row['profile'][k,4])))
            sample.update({key:v for key,v in measured.items() if key!='bins'})
            result.append(sample)
    return result


def reliability(rows):
    """One body on a single real stroke counts once within a horizon."""
    measured,prior,predicted = [np.asarray([r[k] for r in rows]) for k in
                                ('tilt_measured','prior_tilt','tilt')]
    probs = np.asarray([r['tilt_prob'] for r in rows])
    if (probs.shape!=(*measured.shape,3) or not np.isfinite(probs).all() or
        (np.diff(probs,axis=-1)>0.).any() or (probs<0.).any() or (probs>1.).any()):
        raise ValueError('Invalid ordinal tilt forecast')
    high = measured>=spin.LEVELS[0]
    def error(y,mask):
        return float(abs(y-measured)[mask].mean()) if mask.any() else None
    metrics = []
    for i,threshold in enumerate(spin.LEVELS):
        y = measured>=threshold
        p = probs[...,i]
        bands = []
        for lower,upper in zip((0.,.001,.01,.10),(.001,.01,.1,np.inf),strict=True):
            keep = (p>=lower)&(p<upper)
            if keep.any():
                bands.append(dict(lower=float(lower),bodies=int(keep.sum()),
                                  observed=int(y[keep].sum()),expected=float(p[keep].sum())))
        metrics.append(dict(threshold_deg=float(threshold),observed=int(y.sum()),
                            expected=float(p.sum()),brier=float(np.mean((p-y)**2)),bins=bands))
    return dict(exposures=int(measured.size),high=int(high.sum()),events=metrics,
                v119_high_mae=error(prior,high),v123_high_mae=error(predicted,high),
                v119_flat_mae=error(prior,~high),v123_flat_mae=error(predicted,~high))


def summary(rows,draws):
    if not rows:
        return dict(windows=0)
    ids = np.array([r['index'] for r in rows])
    def col(k):
        return np.array([r[k] for r in rows])
    def score(k):
        return np.array([r['alternatives'][k] for r in rows])
    alternatives = {k:comparison(ids,score(k),col('error_deg'),draws)
                    for k in rows[0]['alternatives'] if k!='v123'}
    tail = score('v119')>spin.TAIL
    return dict(windows=len(rows),layouts=len(set(ids)),alternatives=alternatives,
                tail_count=int(tail.sum()),tail_comparison=comparison(
                    ids[tail],col('prior_deg')[tail],col('error_deg')[tail],draws),
                tail_added=int((~tail&(col('error_deg')>spin.TAIL)).sum()),
                tail_removed=int((tail&(col('error_deg')<=spin.TAIL)).sum()),
                direction=direction(rows),transport_3d=transport(rows),
                closure_si=float(col('closure_si').max()),tilt=reliability(rows))


def audit(root,cases,draws):
    source,truth = records(root,cases)
    net = spin.load()
    uniform = spin.load(spin.DIR/'uniform.npz')
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,uniform,truth))
    result = dict(hz=240,offsets_ms=(spin.CLOCK*1000.).tolist(),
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
