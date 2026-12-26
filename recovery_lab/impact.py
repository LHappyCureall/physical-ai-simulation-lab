"""V85 offline diagnostic. Predict contact on the second stroke from pre-dispatch features."""
from argparse import ArgumentParser
from hashlib import sha256

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import _evidence
from pose_lab.audit import compare,read
from . import robot,safety


ROOT = robot.SAFETY.parent
WEIGHTS = ROOT/'impact.npz'
REPORT = ROOT/'impact.json'
TEST = ROOT/'impact_test.json'
TRAIN = (robot.v60, robot.v64, robot.v68, robot.v72, robot.v76, robot.v80)
ARMS = ('v46','full')
PULSE = 1.e-7
THRESHOLD = .5
FIELDS = safety.FIELDS


def labels(contact,state,ticks):
    """Contact impulses use half-open tick intervals. Drift uses both endpoint states."""
    if (len(ticks)<3 or ticks[0]!=0 or ticks[-1]!=len(contact) or np.any(np.diff(ticks)<=0)
            or contact.shape!=(len(contact),3,3) or state.shape!=(len(contact)+1,3,13)
            or not np.isfinite(state).all() or not np.isfinite(contact).all()
            or np.any(contact<0.) or np.any(contact.diagonal(axis1=1,axis2=2))
            or not np.array_equal(contact,contact.swapaxes(1,2))):
        raise ValueError('Invalid contact or physics history')
    lo,hi = ticks[1:3]
    pair = contact[:,[0,0,1],[1,2,2]]
    active = pair>PULSE
    interval = active[lo:hi]
    onset = interval & ~active[lo-1:hi-1]
    xy = state[:,1:,:2].astype(float)
    drift = 1000.*np.linalg.norm(xy-xy[0],axis=2)
    peak = float(drift[lo:hi+1].max())
    prior = bool(drift[:lo+1].max()>20.)
    return dict(contact=bool(interval.any()),target_contact=bool(interval[:,:2].any()),
                onset=bool(onset.any()),active_ticks=int(interval.any(axis=1).sum()),
                peak_impulse_Ns=float(pair[lo:hi].max()),
                impulse_Ns=float(pair[lo:hi].sum(dtype=float)),
                breach=peak>20.,peak_mm=peak,prior_breach=prior,first_breach=peak>20. and not prior)


def trial(stem,split,i,arm,layout):
    """Only the selected queue, estimates and RGB-D observations at ticks 0 and 1 enter x."""
    rec = read(stem.with_suffix('.json'))
    if (rec['split'],rec['case'],rec['mode'])!=(split,i,arm):
        raise ValueError('Wrong trial identity')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('q','tcp','state','contact','paddle','phase','command_id',
                                 'ticks','hz','actions','observed','initial','goal')}
    _evidence(z,rec)
    np.testing.assert_allclose(z['initial'],layout[0],atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(z['goal'],layout[1],atol=1.e-7,rtol=0.)
    if len(z['actions'])<2:
        return None
    plan = rec['plans'][1]
    h = plan['horizon']
    if h['selected'] is None:
        raise ValueError('Second command has no selected trajectory')
    chosen = h['finalists'][h['selected']]
    np.testing.assert_allclose(z['actions'][1],chosen['commands'][0],rtol=0.,atol=1.e-9)
    x = safety.features([chosen],z['observed'][1],z['observed'][0],z['goal'],
                        plan['estimated_friction'],plan['estimated_mass'])[0]
    return dict(split=split,case=i,arm=arm,x=x,**labels(z['contact'],z['state'],z['ticks']))


def collect(cohort):
    """Reject incomplete cohorts. Both controllers of a layout stay in the same partition."""
    modes,splits,generate = cohort.protocol('paired')
    if tuple(modes)!=ARMS or tuple(splits)!=robot.FAMILIES:
        raise ValueError('Unexpected paired roster')
    archive = read(cohort.ROOT/'scores/sources.json') if cohort is not robot else None
    source = sha256()
    rows = []
    for split in robot.FAMILIES:
        folder = cohort.ROOT/'paired'/split
        meta = read(folder/'manifest.json')
        layouts = generate(split)
        names = [f'{arm}-{i:03d}' for i in range(len(layouts)) for arm in ARMS]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or meta['recordings']!=names or len(layouts)!=27 or meta['hz']!=240
                or (meta['split'],meta['seed'],meta['block'])!=(split,splits[split][0],'paired')):
            raise ValueError('Incomplete paired cohort')
        for i,layout in enumerate(layouts):
            for arm in ARMS:
                stem = folder/f'{arm}-{i:03d}'
                for ext in ('.json','.npz'):
                    path = stem.with_suffix(ext)
                    actual = digest(path)
                    if archive is not None and archive[path.relative_to(cohort.ROOT).as_posix()]!=actual:
                        raise ValueError('Changed historical record')
                    source.update(bytes.fromhex(actual))
                row = trial(stem,split,i,arm,layout)
                if row is not None:
                    rows.append(row)
    return rows,source.hexdigest()


def probability(x,w):
    return 1./(1.+np.exp(-(x@w).clip(-32.,32.)))


def fit(rows):
    """Fit a regularized logistic model using historical rows alone."""
    x = np.stack([r['x'] for r in rows])
    y = np.array([r['contact'] for r in rows],float)
    if x.shape!=(len(rows),len(FIELDS)) or not np.isfinite(x).all() or len(np.unique(y))!=2:
        raise ValueError('Invalid binary training data')
    w = np.zeros(len(FIELDS))
    ridge = .6*np.eye(len(w))
    ridge[0,0] = .001
    for _ in range(12):
        p = probability(x,w)
        gradient = x.T@(p-y)+ridge@w
        hessian = (x.T*(p*(1.-p)))@x+ridge
        w -= np.linalg.solve(hessian,gradient)
    if not np.isfinite(w).all():
        raise ValueError('Unusable coefficients')
    return w,float(y.mean())


def summarize(rows,w,constant):
    y = np.asarray([r['contact'] for r in rows],bool)
    p = probability(np.stack([r['x'] for r in rows]),w)
    flag = p>=THRESHOLD
    over = np.asarray([r['breach'] for r in rows],bool)
    n = lambda mask:int(np.count_nonzero(mask))
    return dict(count=len(rows),contacts=n(y),target_contacts=sum(r['target_contact'] for r in rows),
                new_onsets=sum(r['onset'] for r in rows),breaches=n(over),
                first_breaches=sum(r['first_breach'] for r in rows),both=n(y & over),
                contact_only=n(y & ~over),breach_only=n(~y & over),neither=n(~y & ~over),
                mean_probability=float(p.mean()),brier=float(np.mean((p-y)**2)),
                constant_brier=float(np.mean((constant-y)**2)),
                true_positive=n(flag & y),false_positive=n(flag & ~y),
                false_negative=n(~flag & y),true_negative=n(~flag & ~y))


def panels(rows,w,constant):
    return dict(pooled=summarize(rows,w,constant),
                **{m:summarize([r for r in rows if r['arm']==m],w,constant) for m in ARMS})


def run(publish=False):
    if publish and (WEIGHTS.exists() or REPORT.exists()):
        raise FileExistsError(REPORT)
    train,sources = [],{}
    for cohort in TRAIN:
        data,sources[cohort.ROOT.name] = collect(cohort)
        train.extend(data)
    w,constant = fit(train)
    held,sources[robot.v84.ROOT.name] = collect(robot.v84)
    if publish:
        ROOT.mkdir(exist_ok=True,parents=True)
        np.savez(WEIGHTS,fields=FIELDS,weights=w)
    np.testing.assert_allclose(w,safety.load(WEIGHTS),atol=1.e-9,rtol=0.)
    result = dict(training=[r.ROOT.name for r in TRAIN],holdout='V84',sources=sources,
                  fields=list(FIELDS),threshold=THRESHOLD,impulse_threshold_Ns=PULSE,
                  training_frequency=constant,checkpoint=digest(WEIGHTS),
                  train=panels(train,w,constant),hold=panels(held,w,constant))
    if publish:
        save(REPORT,result)
    else:
        compare(result,read(REPORT),'Offline contact classifier')
    print(result['train']['pooled'],result['hold']['pooled'])
    return result


def evaluate(publish=False):
    if publish and TEST.exists():
        raise FileExistsError(TEST)
    report = read(REPORT)
    if (report['checkpoint']!=digest(WEIGHTS) or report['threshold']!=THRESHOLD
            or report['impulse_threshold_Ns']!=PULSE or report['fields']!=list(FIELDS)):
        raise ValueError('Changed model or event definition')
    w = safety.load(WEIGHTS)
    rows,fingerprint = collect(robot)
    result = dict(model=digest(WEIGHTS),fit=digest(REPORT),source=fingerprint,
                  threshold=THRESHOLD,impulse_threshold_Ns=PULSE,
                  metrics=panels(rows,w,report['training_frequency']),
                  cases=[dict(**{k:v for k,v in r.items() if k!='x'},
                              probability=float(probability(r['x'],w))) for r in rows])
    if publish:
        save(TEST,result)
    else:
        compare(result,read(TEST),'Independent V88 contact prediction')
    print(result['metrics'])
    return result


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--test',action='store_true')
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    (evaluate if args.test else run)(args.publish)
