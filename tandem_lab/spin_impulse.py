"""Validate continuous target spin against 240 Hz states on previously unseen layouts."""
import numpy as np
from scipy.spatial.transform import Rotation

from bound_lab.windows import balance
from pose_lab.audit import read
from stage_lab import windows as base
from . import robot,spin,spin_fit


TICKS = np.arange(25)
KNOTS = np.array([0,6,12,24])


def traces(stem):
    """Use measured peak time only to align labels. Never pass this time to the model."""
    props = read(stem.with_suffix('.json'))['properties']
    inertia = np.asarray(props['inertias_kg_m2']).reshape(3,3,3)
    mass = np.asarray(props['masses_kg'])
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        frames = z['state'].astype(float)
        t = z['ticks']
        change = balance(frames,inertia,mass,t,int(z['hz']))
    curves = []
    for k,(a,b) in enumerate(zip(t[:-1],t[1:],strict=True)):
        body = frames[a:b,0]
        peak = np.linalg.norm(body[:,10:13],axis=1).argmax()
        if peak+24>=len(body):
            raise ValueError('A stroke ended before the 100 ms reference interval')
        selected = body[peak+TICKS]
        R = Rotation.from_quat(selected[:,3:7]).as_matrix()
        spin_z = (R@inertia[0]@R.swapaxes(-1,-2)@selected[:,10:13,None])[:,2,0]
        np.testing.assert_allclose(np.diff(spin_z[KNOTS]),change[k,:,0],atol=1.e-12,rtol=0.)
        curves.append(spin_z)
    return np.asarray(curves),change


def records(root,cases):
    cache = base.planner.load_models(robot.TERMINAL)[2]
    cache.update(rotation=base.rotation.load(),engine=base.Verifier(base.V33_WEIGHTS,workers=1))
    rows,layouts = [],{}
    try:
        for i,c in enumerate(cases):
            s = c['split']
            folder = root/'paired'/s
            if s not in layouts:
                manifest = read(folder/'manifest.json')
                layouts[s] = base._scan(folder/'scan.npz',manifest['scan_sha256'])[2]
            if not c['windows']:
                continue
            stem = folder/f"full-{c['case']:03d}"
            curve,change = traces(stem)
            stream = base.examples(stem,layouts[s],cache)
            for sample,window in zip(stream,c['windows'],strict=True):
                k,n = window['push']-1,sample['h']
                pos = k+np.minimum(np.arange(4),n-1)
                if n!=len(window['steps']) or k+n!=len(curve):
                    raise ValueError('Mismatched momentum and pose horizons')
                np.testing.assert_allclose(curve[pos,0],sample['momentum'][:,2],atol=1.e-12)
                rows.append(dict(**sample,index=i,windows=window['steps'],curve=curve[pos],inc=change[pos]))
    finally:
        cache['engine'].close()
    return rows


def interpolate(peak,inc):
    """Linear interpolation between the peak and the 25, 50 and 100 ms knots."""
    values = np.concatenate((peak[...,None],peak[...,None]+np.cumsum(inc[...,0],axis=-1)),axis=-1)
    weights = np.stack([np.interp(TICKS,KNOTS,v) for v in np.eye(4)])
    return values@weights


def predict(rows,net):
    def stack(k):
        return np.stack([r[k] for r in rows])
    s = spin.signals(net['prior'],*(stack(k) for k in spin_fit.INPUTS))
    z = spin.transfer(net,s)
    old = s['phase']*.001
    nominal = old[...,1:].reshape(z['inc'].shape)
    target = stack('actual')[:,:,0,3:]
    previous = spin_fit.errors(s['nominal'],target)
    current = spin_fit.errors(s['nominal'],target,spin.correction(net,z))
    def mse(peak,inc):
        profile = interpolate(peak,inc)
        # 1e3 converts kg m²/s to mN m s. Keep squared errors until aggregation.
        spin_mse = np.mean(((profile-stack('curve'))*1000.)**2,axis=-1)
        loss = ((inc-stack('inc'))*1000.)**2
        impulse_mse = np.mean(loss,axis=-2)
        return np.concatenate((spin_mse[...,None],impulse_mse),axis=-1),profile
    before,v95 = mse(old[...,0],nominal)
    after,v98 = mse(z['peak'],z['inc'])
    defect = np.max(abs(z['inc'][...,0]+z['inc'][...,1]-z['inc'][...,2]),axis=-1)
    records = []
    for j,row in enumerate(rows):
        for k,r in enumerate(row['windows']):
            np.testing.assert_allclose([current[j,k],previous[j,k]],
                                       [r['rotation_after_deg'],r['rotation_reference_deg']],rtol=0.,atol=1.e-5)
            records.append(dict(index=row['index'],horizon=k+1,repeated=r['contact_strokes']>=2,
                                before=before[j,k],after=after[j,k],defect=defect[j,k]))
            if k==3:
                records[-1]['trace'] = dict(index=row['index'],error_deg=float(current[j,k]),
                    measured=(row['curve'][k]*1000.).tolist(),v95=(v95[j,k]*1000.).tolist(),
                    v98=(v98[j,k]*1000.).tolist())
    return records


def metrics(rows,draws):
    if not rows:
        return dict(windows=0)
    idx = np.array([r['index'] for r in rows])
    n = draws.shape[1]
    counts = np.bincount(idx,minlength=n)[draws].sum(1)
    use = counts>0
    def sample(err):
        value = np.bincount(idx,weights=err,minlength=n)[draws].sum(1)
        return np.sqrt(value[use]/counts[use])
    prior,current = (np.stack([r[k] for r in rows]) for k in ('before','after'))
    stats = dict(windows=len(rows),layouts=len(set(idx.tolist())),
                 max_closure_defect_si=float(max(r['defect'] for r in rows)))
    for j,name in enumerate(('spin_profile','target','rest','external')):
        a,b = prior[:,j],current[:,j]
        stats[name] = dict(v95=float(np.sqrt(a.mean())),v98=float(np.sqrt(b.mean())),
                           gain_ci95=np.percentile(sample(a)-sample(b),[2.5,97.5]).tolist())
    return stats


def audit(root,cases,draws):
    rows = records(root,cases)
    net = spin.load()
    windows = []
    for j in range(0,len(rows),256):
        windows.extend(predict(rows[j:j+256],net))
    result = dict(unit='mN m s',phase_ticks=KNOTS.tolist(),hz=240,all=[],repeat=[])
    for k in range(1,5):
        selected = [r for r in windows if r['horizon']==k]
        result['all'].append(metrics(selected,draws))
        result['repeat'].append(metrics([r for r in selected if r['repeated']],draws))
    result['four_steps'] = [r['trace'] for r in windows if r['horizon']==4]
    return result
