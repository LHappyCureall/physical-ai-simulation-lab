"""Replay the V50 sensors and search, then score exploration and V46 validation."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from discovery_lab import model,score as old
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import planner as baseline,servo
from pose_lab.audit import compare,read
from refine_lab.replay import episode
from unified_lab.arm_score import _scan
from . import explore


HISTORICAL = explore.MODEL.parents[2]/'discovery'


def counterfactual():
    """Apply V50 to recorded V49 candidate sets, keeping all old future actions fixed."""
    hashes = read(HISTORICAL/'scores.json')['sources']
    records = []
    for split in explore.SPLIT:
        learner = explore.Robust()
        for case in range(8):
            stem = HISTORICAL/split/f'explore-{case:03d}'
            for suffix in ('.json','.npz'):
                path = stem.with_suffix(suffix)
                if hashes[path.relative_to(HISTORICAL).as_posix()] != digest(path):
                    raise ValueError('Changed V49 archive')
            plans = read(stem.with_suffix('.json'))['plans']
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                obs,goal = z['observed'],z['goal']
            for k,plan in enumerate(plans):
                if not k or not plan['commands'] or plan['horizon']['body']:
                    continue
                previous = plan['exploration']
                best = previous['baseline']
                h = dict(plan['horizon'],selected=best)
                winner,options = explore.choose(h,obs[k],goal,learner)
                records.append(dict(split=split,case=case,stroke=k,baseline=best,
                                    v49=previous['selected'],v50=winner,
                                    options49=len(previous['candidates']),options50=len(options)))
                # Even when the new rule would choose another action, learn only from
                # the actual V49 action and its observed endpoint.
                u = np.asarray(plan['commands'][0])
                p = np.asarray(plan['predicted'][0])
                if np.isfinite(obs[k+1,0]).all():
                    learner.update(model.features(obs[k],u,p),model.label(u,p,obs[k+1]))
    return dict(actions=len(records),opportunities49=sum(r['options49'] > 1 for r in records),
                opportunities50=sum(r['options50'] > 1 for r in records),
                changes49=sum(r['v49'] != r['baseline'] for r in records),
                changes50=sum(r['v50'] != r['baseline'] for r in records),records=records)


def check_freeze(src,agent,meta):
    old.verify_freeze(src,agent,meta)
    saved = read(src/'labels.json')
    real = [r['weight'] for r in agent.feedback]
    np.testing.assert_allclose([r['weight'] for r in saved],real,atol=1.e-8,rtol=1.e-5)
    return dict(updates=agent.model.count,downweighted=sum(0.<x<1. for x in real),
                weight_sum=float(sum(real)),missing=sum(x == 0. for x in real))


def cohort(root,split,models):
    src = root/split
    expected = explore.schedule(split)
    meta = read(src/'manifest.json')
    if (not meta.get('isaac') or expected != read(src/'schedule.json')
            or any(meta.get(k) != v for k,v in expected.items())):
        raise ValueError('Unexpected protocol, incomplete session or mismatched V46 checkpoint')
    scan = _scan(src/'scan.npz',meta['scan_sha256'])
    agent = explore.Agent()
    rows = []
    for phase in explore.PHASES:
        if phase == 'test':
            agent.model.freeze()
            check_freeze(src,agent,meta)
        for i,layout in enumerate(explore.layouts(phase,split)):
            stem = f'{phase}-{i:03d}'
            agent.begin(phase,i)
            n,updates = episode(src,stem,models,scan,controller=agent,select_servo=servo.select)
            with np.load(src/(stem+'.npz'),allow_pickle=False) as z:
                agent.finish(z['observed'][-1])
            row = old.measure(src,stem,meta,phase,split,i,layout,scan)
            rows.append(dict(**row,decisions=n,servo_frames=updates))
    return rows,check_freeze(src,agent,meta)


def audit(root,publish=False):
    dest = root/'scores.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = old.sources(root)
    if not publish:
        compare(hashes,read(dest)['sources'],'recordings')
    unique = explore.independence()
    models = baseline.load_models()
    baseline.warmup(models,None,gpu=False)
    rows,learning = [],{}
    try:
        for split in explore.SPLIT:
            trials,learning[split] = cohort(root,split,models)
            rows.extend(trials)
            print(f"Checked {split} with {len(trials)} records and {learning[split]['updates']} updates",
                  flush=True)
    finally:
        models[2]['engine'].close()
    if hashes != old.sources(root):
        raise RuntimeError('Recordings changed during audit')
    summary,cohorts = {},{}
    for phase,label in (('explore','explore'),('test','validation')):
        data = [r for r in rows if r['phase'] == phase]
        summary[label] = old.summarize(data)
        cohorts[label] = {s:old.summarize([r for r in data if r['split'] == s]) for s in explore.SPLIT}
    for s in explore.SPLIT:
        if cohorts['explore'][s]['camera_estimates'] != learning[s]['updates']:
            raise ValueError('Not every eligible camera label was used')
    offline = counterfactual()
    result = dict(summary=summary,learning=learning,cohorts=cohorts,cases=rows,
                  replay_on_v49=offline,unique_layouts=unique,
                  bootstrap=old.DRAWS,seed=old.SEED,sources=hashes)
    if publish:
        save(dest,result)
    else:
        compare(result,read(dest),'V50 report')
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    print(json.dumps(audit(args.root,args.publish),indent=2,allow_nan=False))
