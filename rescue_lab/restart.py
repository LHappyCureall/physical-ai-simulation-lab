"""V109 intervention on every previous empty verified search. No free arm strokes."""
from argparse import ArgumentParser
from copy import deepcopy
import sys

import numpy as np

from anchor_lab import robot,planner
from anchor_lab.fork import source,advance,history
from anchor_lab.promotion import assets
from budget_lab.branch_score import run_one
from horizon_lab.replay import check
from horizon_lab.score_metrics import measurements
from object_lab.observations import digest
from object_lab.score import save
from passage_lab import servo
from pose_lab.audit import read
from tandem_lab import planner as tandem
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate

from . import planner as new

ROOT = new.robot.ROOT/'restarts'
FILE = ROOT/'design.json'
DESIGN = tuple(robot.FAMILIES)
MODES = ('retry',)
STOP = 'no verified trajectory within drift limit'


def intervene(plan,mode,spec,start,goal):
    if mode!='retry' or plan.get('reason')!=STOP or plan['commands']:
        raise ValueError('Expected a V108 safety stop')
    p = deepcopy(spec['intervention'])
    h = p['horizon']
    if not h['rescue']['success'] or h['body']!=0 or h['peak_mm']>20. or len(p['commands'])!=1:
        raise ValueError('Invalid short contact')
    return p


def prepare_one(s,i,scan,models,archive):
    path = source(s,i)
    plans = read(path.with_suffix('.json'))['plans']
    if plans[-1].get('reason')!=STOP:
        return None
    hashes = {e:digest(path.with_suffix('.'+e)) for e in ('json','npz')}
    for e,sha in hashes.items():
        if archive[path.with_suffix('.'+e).relative_to(robot.ROOT).as_posix()]!=sha:
            raise ValueError('Changed stop source')
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as data:
        z = dict(data)
    k = len(z['actions'])
    if k!=len(plans)-1 or not 1<=k<5:
        raise ValueError('Invalid stop depth')
    for j in range(k+1):
        actual = estimate(z['rgb'][j],z['depth'][j],*scan,tabletop=True)
        np.testing.assert_allclose(actual,z['observed'][j],atol=1.e-6,rtol=0.)
    events = history(models[2],z,plans,k)
    models[2]['cautious'] = planner.risk(plans[k-1])
    pose,goal,remaining = z['observed'][k],z['goal'],5-k
    original = planner.plan(pose,goal,remaining,models,scan[2],'full',events)
    expected = dict(plans[-1])
    expected.pop('planning_ms')
    check(original,expected,'Reproduced safety stop')
    candidate = new.retry(original,pose,goal,remaining,models,scan[2],'full',events)
    ok = bool(candidate['commands'])
    if ok:
        tandem.revise(candidate,pose,events[0][0],goal,remaining,'full',models[2],events[-1][3],
                      scan[2],forecast=planner.spin.forecast)
        candidate['requested_hz'] = 15. if servo.select('full',k,candidate) else 0.
    physical = measurements(z)[0]
    return dict(case=i,fork_index=k,selected=None,hashes=hashes,order=['retry'] if ok else [],
                archived_mm=physical['final_mm'],archived_peak_mm=physical['peak_mm'],
                archived_pass=physical['success'],intervention=candidate)


def design():
    archives = read(robot.ROOT/'scores/sources.json')
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    parts = {}
    try:
        for s in DESIGN:
            folder = robot.ROOT/'paired'/s
            scan = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])
            cases = [item for i in range(robot.BLOCKS['paired'][1])
                     if (item:=prepare_one(s,i,scan,models,archives)) is not None]
            parts[s] = dict(split=s,models=assets(),cases=cases)
    finally:
        models[2]['engine'].close()
    if sum(len(d['cases']) for d in parts.values())!=8:
        raise ValueError('Incomplete V108 safety-stop roster')
    return parts


def schedule(split):
    spec = read(FILE)[split]
    if spec['models']!=assets() or spec['split']!=split:
        raise ValueError('Stale intervention')
    return spec


def run(args):
    from budget_lab import branch_arm
    branch_arm.run(args,branch=sys.modules[__name__],robot=robot,planner=planner,
                   label='V109 short retry',origin='V108')


def evaluate(publish=False):
    from . import restart
    target = ROOT/'results.json'
    if publish and target.exists():
        raise FileExistsError(target)
    check(design(),read(FILE),'Retry design')
    models = planner.load_models()
    planner.warmup(models,None,gpu=False)
    cases,inputs = [],{'design.json':digest(FILE)}
    try:
        for s in DESIGN:
            folder = ROOT/s
            panel = schedule(s)
            meta = read(folder/'manifest.json')
            names = [f"retry-{r['case']:03d}" for r in panel['cases'] if r['order']]
            if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                    or read(folder/'schedule.json')!=panel or meta['recordings']!=names
                    or any(meta[k]!=v for k,v in panel.items())):
                raise ValueError('Incomplete restart evidence')
            scan = _scan(folder/'scan.npz',meta['scan_sha256'])
            for spec in panel['cases']:
                i = spec['case']
                src = source(s,i)
                row = dict(split=s,case=i,push=spec['fork_index']+1,prior_mm=spec['archived_mm'],
                           prior_peak_mm=spec['archived_peak_mm'],executed=bool(spec['order']))
                if spec['order']:
                    with np.load(src.with_suffix('.npz'),allow_pickle=False) as data:
                        z = dict(data)
                    verify,_ = run_one(folder,spec,'retry',z,read(src.with_suffix('.json')),meta,
                                     scan,models,branch=restart,robot=robot,planner=planner)
                    row.update(verify)
                else:
                    row.update(final_mm=row['prior_mm'],peak_mm=row['prior_peak_mm'],joint=spec['archived_pass'])
                cases.append(row)
            inputs.update({p.relative_to(ROOT).as_posix():digest(p) for p in folder.iterdir() if p.is_file()})
    finally:
        models[2]['engine'].close()
    summary = dict(stops=len(cases),executed=sum(r['executed'] for r in cases),
                   passes=sum(r['joint'] for r in cases),breaches=sum(r['peak_mm']>20. for r in cases),
                   improved=sum(r['final_mm']<r['prior_mm'] for r in cases),
                   prior_mm=float(np.mean([r['prior_mm'] for r in cases])),
                   final_mm=float(np.mean([r['final_mm'] for r in cases])))
    result = dict(cases=cases,summary=summary,inputs=inputs)
    if publish:
        save(target,result)
    else:
        check(result,read(target),'V109 restarts')
    print(summary)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    phase = cli.add_mutually_exclusive_group()
    phase.add_argument('--prepare',action='store_true')
    phase.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    if args.prepare:
        if FILE.exists():
            raise FileExistsError(FILE)
        ROOT.mkdir(parents=True,exist_ok=True)
        panels = design()
        save(FILE,panels)
        for split,part in panels.items():
            print(split,[(x['case'],x['fork_index']+1,bool(x['order'])) for x in part['cases']])
    else:
        evaluate(args.publish)
