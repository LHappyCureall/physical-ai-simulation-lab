"""Test predicted peak sign and the two angular profiles against recorded states."""
import numpy as np

from tandem_lab.spin_impulse import records,interpolate,KNOTS
from . import spin,spin_fit


def predict(rows,net):
    def stack(k):
        return np.stack([r[k] for r in rows])
    s = spin.signals(net['prior'],*(stack(k) for k in spin_fit.INPUTS))
    z = spin.predict(net,s)
    target = stack('actual')[:,:,0,3:]
    old = s['phase']*.001
    baseline = interpolate(old[...,0],old[...,1:].reshape(*old.shape[:2],3,3))
    profiles = interpolate(z['peak'],z['inc'])
    blended = (profiles*z['weights'][...,None]).sum(-2)
    gain = net['gain']
    plus,minus = np.moveaxis(z['offsets'],-1,0)
    p = z['weights'][...,0]
    observed = stack('curve')
    # All estimates in the following comparison use the same tuned gain/clipping.
    # The label-assisted result is explicitly a retrospective diagnostic.
    def distance(delta):
        return spin_fit.errors(s['nominal'],target,np.clip(delta,-.32,.32))
    tests = dict(v98=distance(0.),v102=distance(z['shift']),equal=distance(gain*(plus+minus)/2.),
                 hard=distance(gain*np.where(p>=.5,plus,minus)),
                 label_assisted=distance(gain*np.where(observed[...,0]>0.,plus,minus)))
    # The most favorable discrete branch in hindsight is not necessarily the
    # one with the correct peak sign. A convex mixture can beat either branch.
    tests.update(positive=distance(gain*plus),negative=distance(gain*minus))
    tests['best_discrete'] = np.minimum(tests['positive'],tests['negative'])
    def rmse2(y):
        return np.mean(((y-observed)*1000.)**2,axis=-1)
    old_mse,new_mse = rmse2(baseline),rmse2(blended)
    defect = abs(z['inc'][...,0]+z['inc'][...,1]-z['inc'][...,2])
    out = []
    for i,row in enumerate(rows):
        for k,r in enumerate(row['windows']):
            errors = {tag:float(d[i,k]) for tag,d in tests.items()}
            np.testing.assert_allclose([errors['v102'],errors['v98']],
                                       [r['rotation_after_deg'],r['rotation_reference_deg']],rtol=0.,atol=1.e-5)
            x = dict(index=row['index'],horizon=k+1,repeated=r['contact_strokes']>=2,
                     positive_prob=float(p[i,k]),measured=float(observed[i,k,0]*1000.),
                     v98_peak=float(s['phase'][i,k,0]),positive=float(z['peak'][i,k,0]*1000.),
                     negative=float(z['peak'][i,k,1]*1000.),errors=errors,
                     closure_si=float(defect[i,k].max()),v98_mse=float(old_mse[i,k]),
                     v102_mse=float(new_mse[i,k]))
            if k==3:
                x['trace'] = dict(measured=(observed[i,k]*1000.).tolist(),
                                  positive=(profiles[i,k,0]*1000.).tolist(),
                                  negative=(profiles[i,k,1]*1000.).tolist(),
                                  mixture=(blended[i,k]*1000.).tolist())
            out.append(x)
    return out


def stats(rows,draws):
    if not rows:
        return dict(windows=0)
    def field(k):
        return np.array([r[k] for r in rows])
    index = field('index')
    n = draws.shape[1]
    def average(x):
        sums = np.bincount(index,weights=x,minlength=n)[draws].sum(1)
        counts = np.bincount(index,minlength=n)[draws].sum(1)
        return sums[counts>0]/counts[counts>0]
    def contrast(a,b,root=False):
        convert = np.sqrt if root else np.asarray
        paired = convert(average(a))-convert(average(b))
        return dict(first=float(convert(a.mean())),second=float(convert(b.mean())),
                    gain_ci95=np.percentile(paired,[2.5,97.5]).tolist())
    errors = {tag:np.array([r['errors'][tag] for r in rows]) for tag in rows[0]['errors']}
    report = dict(windows=len(rows),layouts=len(set(index.tolist())),
                  closure_si=float(field('closure_si').max()),
                  profile_rmse=contrast(field('v98_mse'),field('v102_mse'),root=True),
                  alternatives={k:contrast(v,errors['v102']) for k,v in errors.items() if k!='v102'})
    active = abs(field('measured'))>=spin.MIN_SPIN
    p = field('positive_prob')
    y = field('measured')>0.
    wrong = (p>=.5)!=y
    previous = (field('v98_peak')>0.)!=y
    tail = errors['v102']>spin.TAIL
    if not (np.all((p>=0.)&(p<=1.)) and np.all(field('positive')>0.) and np.all(field('negative')<0.)):
        raise ValueError('Invalid branch sign or weight')
    report.update(resolved=int(active.sum()),positive=int(y[active].sum()),
                  wrong_v98=int(previous[active].sum()),wrong_v102=int(wrong[active].sum()),
                  extreme=int(tail[active].sum()),extreme_wrong=int((tail&wrong&active).sum()),
                  improved=int((previous&~wrong&active).sum()),regressed=int((~previous&wrong&active).sum()))
    if 'best_discrete' in errors:
        choice = errors['best_discrete']
        report['oracle'] = dict(extreme=int((choice>spin.TAIL).sum()),
                                below_ten=int((choice<10.).sum()),
                                still_extreme=int((tail&(choice>spin.TAIL)).sum()),
                                mixture_better=int((errors['v102']<choice-1.e-8).sum()))
    if active.any():
        index = index[active]
        report.update(misclassification=contrast(previous[active],wrong[active]),
                      brier=contrast(np.full(int(active.sum()),.25),(p[active]-y[active])**2))
        confidence = np.maximum(p,1.-p)
        bins = ((.5,.6),(.6,.75),(.75,.9),(.9,1.))
        counts = []
        for lo,hi in bins:
            use = (confidence>=lo)&(confidence<hi if hi<1. else confidence<=hi)&active
            counts.append(dict(lo=lo,hi=hi,windows=int(use.sum()),wrong=int(wrong[use].sum()),
                               expected_wrong=float((1.-confidence[use]).sum())))
        report['confidence'] = counts
    return report


def audit(root,cases,draws):
    rows = records(root,cases)
    net = spin.load()
    windows = []
    for j in range(0,len(rows),256):
        windows.extend(predict(rows[j:j+256],net))
    result = dict(unit='mN m s',minimum=spin.MIN_SPIN,phase_ticks=KNOTS.tolist(),hz=240,
                  all=[],repeat=[],four_steps=[])
    for k in range(1,5):
        selected = [q for q in windows if q['horizon']==k]
        result['all'].append(stats(selected,draws))
        result['repeat'].append(stats([q for q in selected if q['repeated']],draws))
    result['four_steps'] = selected
    return result
