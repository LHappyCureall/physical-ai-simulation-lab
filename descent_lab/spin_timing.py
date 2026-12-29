"""V127. Compare the three yaw hypotheses against measured post-probe poses."""
import numpy as np
from scipy.spatial.transform import Rotation

from anchor_lab.spin_timing import comparison
from guard_lab.release import tilt
from pose_lab.audit import read
from rescue_lab.spin_windows import OFFSETS,aligned
from stage_lab import windows as base

from . import spin,spin_fit


def measured(frames,t,phase,props):
    """Measure intervals for executed actions only, including retreats within them."""
    if (t[0]!=0 or t[-1]>len(phase) or len(phase)+1!=len(frames) or np.any(np.diff(t)<=0)
            or not np.isin(phase[t[-1]:],(0,1)).all()):
        raise ValueError('Invalid clock or pushed after final command')
    inertia = np.asarray(props['inertias_kg_m2']).reshape(3,3,3)
    masses = np.asarray(props['masses_kg'])
    angles = tilt(frames[...,3:7])
    events = []
    for a,b in zip(t[:-1],t[1:],strict=True):
        if not np.any(phase[a:b]==2):
            raise ValueError('Empty push phase')
        peak = a+np.linalg.norm(frames[a:b,0,10:13],axis=-1).argmax()
        sample = frames[np.clip(peak+OFFSETS,a,b-1)]
        R = Rotation.from_quat(sample[...,3:7].reshape(-1,4)).as_matrix().reshape(*sample.shape[:2],3,3)
        angular = (R@inertia@R.swapaxes(-1,-2)@sample[...,10:13,None])[...,0]
        arm = sample[...,:3]-sample[4:5,0:1,:3]
        orbital = np.cross(arm,sample[...,7:10]*masses[:,None]).sum(-2)
        all_terms = np.concatenate((angular,orbital[:,None,:]),axis=-2)*1000.
        valid = (a<=peak+OFFSETS)&(peak+OFFSETS<b)
        events.append(dict(angular_measured=all_terms.tolist(),profile_valid=valid.tolist(),
                           peak_tick=int(peak),tilt_measured=angles[a:b+1].max(0).tolist()))
    return events


def extract(stem):
    props = read(stem.with_suffix('.json'))['properties']
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        t,u,obs,hand = (z[k] for k in ('ticks','actions','observed','paddle'))
        if int(z['hz'])!=240 or len(t)!=len(u)+1 or len(obs)!=len(t):
            raise ValueError('Inconsistent camera clock')
        events = measured(z['state'].astype(float),t,z['phase'],props)
    impulse = np.asarray([hand[a:b].sum(dtype=float) for a,b in zip(t,t[1:])])
    profiles = np.asarray([e['angular_measured'] for e in events])[:,:,0,2]
    return events[1:],(profiles,u,obs,impulse)


def records(root,cases):
    cache = base.planner.load_models(base.robot.TERMINAL)[2]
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
            timeline,stream = extract(stem)
            if len(timeline)!=len(c['windows']):
                raise ValueError('Missing post-probe forecast')
            events.append(timeline)
            for sample,win in zip(base.examples(stem,layouts[s],cache),c['windows'],strict=True):
                h = sample['h']
                if h!=len(win['steps']) or h+win['push']-2!=len(timeline):
                    raise ValueError('Mismatched forecast length')
                labels = aligned(stream,h)
                np.testing.assert_array_equal(labels['seen'][-1],sample['obs'])
                np.testing.assert_allclose(labels['impulses'][-1],sample['props'][2],atol=1.e-9)
                np.testing.assert_allclose(labels['profile'][:,4],sample['momentum'][:,2]*1000.,atol=1.e-9)
                rows.append(dict(**sample,**labels,index=i,windows=win['steps']))
    finally:
        cache['engine'].close()
    return rows,events


def variants(net,s,o):
    z = spin.predict(net,s,o)
    p = z['parent']
    q = p['quaternion']
    def estimate(**changes):
        return spin.predict(dict(net,**changes),s,o,parent=p)['quaternion']
    gains = net['gain'].copy()
    gains[:,1] = 0.
    central = estimate(gain=gains.copy())
    gains[:,0] = 0.
    base = estimate(gain=gains)
    best = np.take_along_axis(z['turns_deg'],z['mass'].argmax(-1,keepdims=True),-1)[...,0]
    return z,dict(v123=q,v127=z['quaternion'],no_mixture=central,
                  no_experts=base,mode_only=spin.rotate(q,np.radians(best)),
                  no_memory=estimate(memory=np.zeros_like(net['memory'])),
                  no_temperature=estimate(temperature=np.ones(4)))


def predict(rows,net,events):
    def stack(key):
        return np.stack([r[key] for r in rows])
    priors = net['prior']['prior']['prior']['prior']['prior']
    s = spin.signals(priors,*(stack(key) for key in spin_fit.INPUTS))
    o = spin.observe(*(stack(k) for k in spin.PAST),stack('props'))
    z,models = variants(net,s,o)
    p = z['parent']
    actual = stack('actual')[:,:,0,3:]
    diff = np.degrees(spin.wrap(spin.yaw(actual)-spin.yaw(p['quaternion'])))
    labels = spin_fit.classify(diff)
    components = spin.rotate(p['quaternion'][:,:,None,:],np.radians(z['turns_deg']))
    err = spin_fit.distance(components,actual[:,:,None,:])
    errors = {k:spin_fit.distance(q,actual) for k,q in models.items()}
    result = []
    for i,row in enumerate(rows):
        index = row['index']
        push = int(row['completed'])+1
        for k,step in enumerate(row['windows']):
            measured_event = events[index][push+k-2]
            modes = {key:float(v[i,k]) for key,v in errors.items()}
            np.testing.assert_allclose(
                [modes['v123'],modes['v127'],z['radius'][i,k],z['prob'][i,k],
                 p['radius'][i,k],p['prob'][i,k]],
                [step['rotation_reference_deg'],step['rotation_after_deg'],step['radius_deg'],
                 step['tail_prob'],step['radius_reference_deg'],step['tail_reference_prob']],
                atol=1.e-5,rtol=0.)
            result.append(dict(index=index,horizon=k+1,push=push+k,from_push=push,
                repeated=step['contact_strokes']>=2,alternatives=modes,prior_deg=modes['v123'],
                error_deg=modes['v127'],correction_deg=float(np.degrees(z['correction'][i,k])),
                radius_deg=float(z['radius'][i,k]),tail_prob=float(z['prob'][i,k]),
                measured_residual_deg=float(diff[i,k]),label=int(labels[i,k]),
                best_hindsight_deg=float(err[i,k].min()),component_errors_deg=err[i,k].tolist(),
                uncalibrated_prob=float(spin.sigmoid(z['tail_logit'][i,k])),
                prior_tilt=p['tilt'][i,k].tolist(),prior_tilt_prob=p['tilt_prob'][i,k].tolist(),
                angular=z['angular'][i,k].tolist(),quaternion=z['quaternion'][i,k].tolist(),
                **spin.detail(z,i,k),**measured_event))
    return result


def reliability(rows):
    target = np.array([r['tilt_measured'] for r in rows])
    probabilities = np.array([r['tilt_prob'] for r in rows])
    old = np.array([r['prior_tilt_prob'] for r in rows])
    if (probabilities.shape!=(*target.shape,3) or not np.isfinite(probabilities).all() or
            (np.diff(probabilities,axis=-1)>0.).any() or (probabilities<0.).any() or (probabilities>1.).any()):
        raise ValueError('Invalid ordinal tilt forecast')
    result = []
    for j,threshold in enumerate(spin.LEVELS):
        hit = target>=threshold
        p = probabilities[...,j]
        bins = []
        for lower,upper in zip((0.,.001,.01,.10),(.001,.01,.1,np.inf),strict=True):
            keep = (p>=lower)&(p<upper)
            if keep.any():
                bins.append(dict(lower=float(lower),bodies=int(keep.sum()),observed=int(hit[keep].sum()),
                                 expected=float(p[keep].sum())))
        result.append(dict(threshold_deg=float(threshold),observed=int(hit.sum()),
                           expected=float(p.sum()),brier=float(np.mean((p-hit)**2)),
                           prior_brier=float(np.mean((old[...,j]-hit)**2)),bins=bins))
    return dict(exposures=int(target.size),events=result)


def summary(rows,draws):
    if not rows:
        return dict(windows=0)
    def col(k):
        return np.array([r[k] for r in rows])
    def score(k):
        return np.array([r['alternatives'][k] for r in rows])
    ids = col('index')
    alternatives = {k:comparison(ids,score(k),col('error_deg'),draws)
                    for k in rows[0]['alternatives'] if k!='v127'}
    prior = score('v123')>spin.TAIL
    extreme = col('error_deg')>spin.TAIL
    pred = col('mass')
    if not np.isfinite(pred).all() or pred.min()<0 or not np.allclose(pred.sum(-1),1.):
        raise ValueError('Invalid mixture')
    brier = ((pred-np.eye(3)[col('label')])**2).sum(-1)
    return dict(windows=len(rows),layouts=len(set(ids)),alternatives=alternatives,
        tail_count=int(prior.sum()),tail_comparison=comparison(
            ids[prior],col('prior_deg')[prior],col('error_deg')[prior],draws),
        tail_added=int((~prior&extreme).sum()),tail_removed=int((prior&~extreme).sum()),
        calibrated_brier=comparison(ids,(col('uncalibrated_prob')-extreme)**2,
                                    (col('prob')-extreme)**2,draws),
        mass_brier=float(brier.mean()),mass_expected=pred.sum(0).tolist(),
        mass_observed=np.bincount(col('label'),minlength=3).tolist(),
        mode_correct=int((pred.argmax(-1)==col('label')).sum()),
        oracle_deg=float(col('best_hindsight_deg').mean()),
        tilt=reliability(rows))


def audit(root,cases,draws):
    source,truth = records(root,cases)
    net = spin.load()
    data = []
    for j in range(0,len(source),256):
        data.extend(predict(source[j:j+256],net,truth))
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
