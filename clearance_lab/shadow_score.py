"""Verify the post-hoc V63 rollback diagnostic against the V64 ablation arm."""
from argparse import ArgumentParser
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from continual_lab.score_replay import _recordings
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import score as common, servo
from pose_lab.audit import compare, read
from reach_lab.robot import V33_WEIGHTS
from refine_lab.score_metrics import paired, timing
from unified_lab.arm_score import _scan
from . import learn, planner, robot, score, shadow
from .score_protocol import FAMILIES, roster, verify_schedule

ARMS = ('retained','rejected','repeat')


def sources(root):
    return {p.relative_to(root).as_posix():digest(p)
            for block in ('ablate','shadow') for split in FAMILIES
            for p in sorted((root/block/split).iterdir())
            if p.suffix in ('.npz','.json') or p.name=='complete.txt'}


def family(src, split, *, rejected):
    if (src/'complete.txt').read_text(encoding='utf8').strip()!='OK' or (src/'failed.txt').exists():
        raise ValueError('Incomplete diagnostic recording')
    meta = read(src/'manifest.json')
    if meta['studio_fps'] is not None or (meta.get('diagnostic') != (shadow.ROLE if rejected else None)):
        raise ValueError('Unexpected diagnostic role or camera')
    extra = shadow.checkpoints()
    if rejected:
        bench = SimpleNamespace(protocol=shadow.protocol,MODEL=shadow.MODEL,
            **{k:getattr(robot,k) for k in ('BUDGET','PRIOR','EVENT','HARD','UNIFORM','VIABILITY')})
    else:
        bench = robot
        del extra['retained'],extra['training']
    inferred = _scan(src/'scan.npz',meta['scan_sha256'])[2]
    score.scene(inferred,'ablate',split)
    cases,modes,seed = common.collect(src,'ablate',split,partial=False,bench=bench,
        select=servo.select,extra=extra,annotate=partial(score.annotate,inferred=inferred))
    if len(cases)!=3 or seed!=robot.protocol('ablate')[1][split][0]:
        raise ValueError('Incomplete ablation family or unexpected seed')
    if tuple(modes)!=(shadow.MODES if rejected else robot.protocol('ablate')[0]):
        raise ValueError('Wrong controller roster')
    return cases


def rerank(pool, net, state, initial, goal, left):
    # Recover the two V56 adjustments before V64 scales them. All forecasts,
    # feasibility masks and sensor inputs stay fixed for this comparison.
    pool = deepcopy(pool)
    for p in pool:
        p['onset_cost_m'] /= .45
        p['cost_m'] = p['base_cost_m']+p['onset_cost_m']+p['pose_cost_m']/.70
    scores = learn.infer(net,state,initial,goal,left,pool)
    planner.adjust(pool,scores,state,goal,left,'full')
    valid = [j for j,p in enumerate(pool) if p['feasible']]
    return min(valid,key=lambda j:pool[j]['cost_m']),[p['cost_m'] for p in pool]


def local_changes(stem, current, other):
    plans = read(stem.with_suffix('.json'))['plans']
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        obs,goal,n = z['observed'],z['goal'],len(z['actions'])
    changes = []
    for k in range(1,n):
        h = plans[k]['horizon']
        pool = h['finalists']
        args = obs[k],obs[0],goal,5-k
        pick,costs = rerank(pool,current,*args)
        np.testing.assert_allclose(costs,[p['cost_m'] for p in pool],atol=1.e-8,rtol=0.)
        if pick!=h['selected']:
            raise ValueError('Recorded winner disagrees with fixed-pool recomputation')
        alternative,_ = rerank(pool,other,*args)
        if pool[pick]['commands'][0]!=pool[alternative]['commands'][0]:
            changes.append(k+1)
    return dict(post_probe=max(0,n-1),changed_pushes=changes)


def summarize(cases):
    if [(c['split'],c['case']) for c in cases]!=roster('ablate'):
        raise ValueError('Require exactly the twelve V64 ablation resets in protocol order')
    totals = {}
    for arm in ARMS:
        rows = [c[arm] for c in cases]
        times = [s['planning_ms'] for r in rows for s in r['searches']]
        totals[arm] = dict(trials=len(rows),successes=sum(r['success'] for r in rows),
            breaches=sum(r['peak_mm']>20. for r in rows),short=sum(r['shortfall_mm']>10. for r in rows),
            mean_final_mm=float(np.mean([r['final_mm'] for r in rows])),
            search_calls=len(times),search_p95_ms=timing(times)['p95_ms'],
            at_least_100_ms=sum(t>=100. for t in times))
        if arm!='repeat':
            totals[arm].update(post_probe=sum(r['swap']['post_probe'] for r in rows),
                changed_commands=sum(len(r['swap']['changed_pushes']) for r in rows))
    return dict(totals=totals,rejected_vs_retained=paired(cases,'retained','rejected'),
                repeat_vs_retained=paired(cases,'retained','repeat'))


def replay(root, cases, arm, workers):
    block,weights = ('shadow',shadow.MODEL) if arm=='rejected' else ('ablate',robot.MODEL)
    controller = planner.load_models(weights)
    controller[2]['engine'] = Verifier(V33_WEIGHTS,workers=workers)
    groups = {}
    try:
        for split in FAMILIES:
            layouts = shadow.protocol('ablate')[2](split)
            job = root/block/split,'ablate',split,shadow.MODES,enumerate(layouts)
            groups[split] = _recordings(job,planner,controller,inspect=False)
    finally:
        controller[2]['engine'].close()
    rows = [c[arm] for c in cases]
    totals = dict(trials=len(rows),decisions=sum(len(r['planning_ms']) for r in rows),
        physics_ticks=sum(r['physics_ticks'] for r in rows),
        strokes=sum(len(r['strokes']) for r in rows),servo_updates=sum(len(r['servo']) for r in rows))
    if any(sum(g[k] for g in groups.values())!=v for k,v in totals.items()):
        raise ValueError('Sensor replay did not cover all executions')
    return dict(total=totals,groups=groups)


def audit(root, publish=False, workers=3):
    target = root/'shadow/results.json'
    if publish and target.exists():
        raise FileExistsError(target)
    shadow.validate(shadow.MODEL)
    verify_schedule(robot,'ablate')
    before = sources(root)
    retained,rejected = learn.load(robot.MODEL),learn.load(shadow.MODEL)
    cases = []
    for split in FAMILIES:
        original,extra = root/'ablate'/split,root/'shadow'/split
        reference = family(original,split,rejected=False)
        additional = family(extra,split,rejected=True)
        for a,b in zip(reference,additional,strict=True):
            i = a['case']
            if i!=b['case'] or a['split']!=b['split']:
                raise ValueError('Different scheduled layouts')
            a['full']['swap'] = local_changes(original/f'full-{i:03d}',retained,rejected)
            b['full']['swap'] = local_changes(extra/f'full-{i:03d}',rejected,retained)
            cases.append(dict(split=split,case=i,retained=a['full'],rejected=b['full'],repeat=a['noadapt']))
    summary = summarize(cases)
    replayed = {k:replay(root,cases,k,workers) for k in ('retained','rejected')}
    if sources(root)!=before:
        raise ValueError('Source captures changed during verification')
    record = dict(diagnostic=shadow.ROLE,sources=before,retained_sha256=digest(robot.MODEL),
                  rejected_sha256=digest(shadow.MODEL),replay=replayed,cases=cases,**summary)
    if publish:
        save(target,record)
    else:
        compare(record,read(target),'V64 rollback diagnostic')
    print(summary['totals'])
    return record


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    audit(**vars(cli.parse_args()))
