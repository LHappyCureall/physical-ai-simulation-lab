"""Audit V105 feasibility on V108 post-probe observations, including withheld strokes."""
from argparse import ArgumentParser

import numpy as np

from horizon_lab.replay import check
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import learn_support, robot

ROOT = robot.ROOT


def response(actual, open_pool, evidence):
    """A generated queue can survive review and still lose to an ordinary stroke."""
    def choice(plan):
        return plan['commands'][0] if plan['commands'] else None
    h = open_pool['horizon']
    v = h['vector']
    origin = actual['horizon']['vector']
    restore = origin['fallback']
    if v['fallback'] or restore!=evidence['fallback']:
        raise ValueError('Admission mismatch')
    for key in ('support','cutoff','generated','scores_mm','device'):
        check(v[key],origin[key],key)
    check([r['command'] for r in v['proposals']],[r['command'] for r in origin['proposals']],'Proposals')
    supported = any(f['generated'] and f['feasible'] for f in h['finalists'])
    if evidence['feasible']!=(None if restore else supported):
        raise ValueError('Censored or inconsistent label')
    if v['selected'] and not supported:
        raise ValueError('Invalid learned choice')
    left,right = choice(actual),choice(open_pool)
    changed = (left is None)!=(right is None) or (left is not None and right is not None
              and not np.allclose(left,right,atol=1.e-7,rtol=0.))
    return dict(split=evidence['split'],case=evidence['case'],fallback=restore,
                probability=v['support'],supported=supported,selected=v['selected'],
                issued=left is not None,open_command=right,changed=changed)


def reopen(stem,scan,models,plans):
    from . import fork,planner
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        views = [estimate(z['rgb'][k],z['depth'][k],*scan,tabletop=True) for k in (0,1)]
        np.testing.assert_allclose(views,z['observed'][:2],atol=1.e-6,rtol=0.)
        lo,hi = z['ticks'][:2]
        history = [(views[0],np.array(plans[0]['commands'][0]),views[1],
                    float(z['paddle'][lo:hi].sum(dtype=np.float64)))]
        goal = z['goal']
    def decide(mode):
        fork.advance(models[2],plans[0],0)
        return planner.plan(views[1],goal,4,models,scan[2],mode,history)
    expected = dict(plans[1])
    expected.pop('planning_ms')
    check(decide('full'),expected,'Before reopening')
    return decide('nofallback')


def summary(rows,cut,prior):
    y = np.array([r['supported'] for r in rows],dtype=float)
    p = np.array([r['probability'] for r in rows])
    flagged = [r for r in rows if r['fallback']]
    counts = dict(restored=len(flagged),feasible_skipped=sum(r['supported'] for r in flagged),
                  learned_would_win=sum(r['selected'] for r in flagged),
                  different=sum(r['changed'] for r in flagged),
                  stop_instead=sum(r['issued'] and r['open_command'] is None for r in flagged),
                  issue_instead=sum(not r['issued'] and r['open_command'] is not None for r in flagged))
    return {**learn_support.stats(y,p,cut,prior),**counts}


def audit(publish=False):
    from . import planner
    target = ROOT/'shadow.json'
    if publish and target.exists():
        raise FileExistsError(target)
    policy = read(ROOT/'policy.json')
    support = read(ROOT/'learning/training.json')['support']
    controls = support['cutoff'],support['base_rate']
    if digest(robot.MODEL)!=policy['models']['weights'] or policy['summary']['support']['threshold']!=controls[0]:
        raise ValueError('Wrong model')
    cases = {(v['split'],v['case']):v for v in policy['cases']}
    rows = []
    models = planner.load_models()
    try:
        planner.warmup(models,None,gpu=False)
        for split in robot.FAMILIES:
            folder = ROOT/'paired'/split
            for path in (folder/'scan.npz',folder/'manifest.json'):
                if digest(path)!=policy['inputs'][path.relative_to(ROOT.parent).as_posix()]:
                    raise ValueError('Changed geometry')
            scan = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])
            for i in range(robot.BLOCKS['paired'][1]):
                stem = folder/f'full-{i:03d}'
                hashes = [digest(stem.with_suffix(ext)) for ext in ('.npz','.json')]
                if hashes!=policy['inputs'][stem.relative_to(ROOT.parent).as_posix()]:
                    raise ValueError('Changed trial')
                plans = read(stem.with_suffix('.json'))['plans']
                if len(plans)<2 or 'vector' not in plans[1].get('horizon',{}):
                    continue
                actual = plans[1]
                other = reopen(stem,scan,models,plans) if actual['horizon']['vector']['fallback'] else actual
                rows.append(response(actual,other,cases[split,i]))
    finally:
        models[2]['engine'].close()
    if len(rows)!=len(policy['cases']):
        raise ValueError('Incomplete shadow sample')
    out = dict(summary=summary(rows,*controls),cases=rows,cutoff=controls[0],base_rate=controls[1],
               families={s:summary([r for r in rows if r['split']==s],*controls) for s in robot.FAMILIES},
               inputs={p:digest(ROOT/p) for p in ('policy.json','learning/training.json')})
    if publish:
        save(target,out)
    else:
        check(out,read(target),'Shadow admission')
    print(out['summary'])


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
