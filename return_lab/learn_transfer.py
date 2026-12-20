"""V47 generalization on a fixed set of V46 decisions in the independent V48 runs."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.special import expit

from horizon_lab.score_metrics import measurements
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import policy as v45
from pose_lab.arm_score import HZ
from pose_lab.audit import compare, read
from sequence_lab.score import _check_log
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import learn, learn_fit as fit, robot
from .score import independence


def observed(src, case, split, scan, reset, goal, *, mode='v46'):
    """Recompute RGB-D starts. Take features only from the selected first command."""
    stem = src/f'{mode}-{case:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'],log['case'],log['split']) != (mode,case,split):
        raise ValueError('Incorrect control episode identity')
    K,T,shape = scan
    rows,ignored = [],0
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        _check_log(z,log,robot.BUDGET)
        np.testing.assert_allclose(z['initial'],reset,rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(z['goal'],goal,rtol=0.,atol=1.e-7)
        np.testing.assert_array_equal(z['K'],K)
        np.testing.assert_array_equal(z['T'],T)
        rgb,depth,obs = z['rgb'],z['depth'],z['observed']
        outcome,strokes = measurements(z)
        y = np.array([outcome['success'],outcome['longitudinal_mm'] < -10.],float)
        for k,cmd in enumerate(z['actions']):
            p = estimate(rgb[k],depth[k],K,T,shape,tabletop=True)
            np.testing.assert_allclose(p,obs[k],rtol=0.,atol=1.e-6)
            if k == 0:
                origin = p
                continue
            if strokes[k-1]['cumulative_peak_mm'] > 20.:
                ignored += 1
                continue
            plan = log['plans'][k]
            trace = plan['horizon']
            winner = trace['finalists'][trace['selected']]
            if (not winner['feasible'] or winner['commands'] != plan['commands']
                    or winner['path'] != plan['predicted']):
                raise ValueError('Mismatched forecast and winner')
            x = v45.features(p,origin,goal,cmd[None],np.array(plan['predicted'][:1]),
                             shape,robot.BUDGET-k)
            rows.append((k,x[0],learn.progress(p,origin,goal),y))
    return rows,ignored


def collect(root, hashes):
    modes,splits,schedule = robot.protocol('paired')
    cases,rows = [],[]
    for split in ('low','high'):
        src = root/'paired'/split
        meta = read(src/'manifest.json')
        layouts = schedule(split)
        names = [f'{m}-{i:03d}' for i in range(len(layouts)) for m in modes]
        wanted = dict(split=split,block='paired',modes=list(modes),seed=splits[split][0],
                      recordings=names,hz=HZ,stroke_budget=robot.BUDGET,
                      executed_sha256=hashes['learning/executed.npz'],
                      model_sha256=hashes['learning/weights.npz'],policy_sha256=digest(robot.POLICY))
        if any(meta.get(k) != v for k,v in wanted.items()):
            raise ValueError('Incomplete transfer cohort or mismatched weights')
        scan = _scan(src/'scan.npz',meta['scan_sha256'])
        for file in (src/'manifest.json',src/'scan.npz',*sorted(src.glob('v46-*.*'))):
            hashes[file.relative_to(root).as_posix()] = digest(file)
        for i,(reset,goal,_) in enumerate(layouts):
            eligible,ignored = observed(src,i,split,scan,reset,goal)
            rows.extend((len(cases),*r) for r in eligible)
            cases.append(dict(case=i,split=split,eligible=len(eligible),after_breach=ignored))
    return tuple(np.stack(items) for items in zip(*rows)),cases


def summarize(data,models):
    groups,k,raw,progress,y = data
    x = learn.embed(models['branches'],raw,progress)
    p = {key:learn.probabilities(model,x) for key,model in models.items()}
    p['v45'] = v45.probabilities(v45.load(robot.POLICY),raw)
    np.testing.assert_allclose(p['v45'],expit(x[:,v45.WIDTH:v45.WIDTH+2]),atol=1.e-8)
    def report(mask):
        return {name:{head:fit.metrics(y[mask,h],scores[mask,h]) for h,head in enumerate(fit.HEADS)}
                for name,scores in p.items()}
    return dict(eligible_layouts=len(np.unique(groups)),actions=len(groups),bootstrap=5000,seed=fit.SEED,
                scores=report(k >= 1),by_push={str(i+1):report(k == i) for i in np.unique(k)},
                branch_brier_reduction=fit.differences(y,p,groups))


def audit(root,publish=False):
    dst = root/'learning/transfer.json'
    if publish and dst.exists():
        raise FileExistsError(dst)
    independence()
    names = {'branches':'learning/weights.npz','executed':'learning/executed.npz'}
    hashes = {file:digest(root/file) for file in names.values()}
    models = {key:learn.load(root/file) for key,file in names.items()}
    data,cases = collect(root,hashes)
    report = dict(cases=cases,summary=summarize(data,models),sources=hashes)
    if publish:
        save(dst,report)
    else:
        compare(report,read(dst),'V47 fixed action transfer')
    return report['summary']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(audit(args.root,args.publish))
