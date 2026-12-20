"""Replan late V64 observations without additional proposals or review slots."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch import history
from fidelity_lab.native import Verifier
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from reach_lab.robot import V33_WEIGHTS
from refine_lab.replay import check
from unified_lab.arm_score import _scan
from . import planner,robot


def available(plan,goal):
    h = plan['horizon']
    feasible = [r for r in h['finalists'] if r['feasible']]
    def error(row):
        return float(1000*np.linalg.norm(goal-np.asarray(row['path'][-1][0][:2])))
    best = min((error(r) for r in feasible),default=None)
    choice = h['selected']
    if ((choice is None) != (best is None)
            or choice is not None and not h['finalists'][choice]['feasible']):
        raise ValueError('Expected a feasible choice iff a feasible candidate exists')
    return dict(feasible=len(feasible),best_mm=best,hit=best is not None and best<=10.,
                selected_mm=error(h['finalists'][choice]) if choice is not None else None,
                proposed=sum(v['proposed'] for v in h['levels']),extra=h.get('extra_rays',0))


def audit_case(folder,i,models,geometry):
    stem = folder/f'full-{i:03d}'
    record = read(stem.with_suffix('.json'))
    if (record['split'],record['mode'],record['case'])!=(folder.name,'full',i):
        raise ValueError('Incorrect source for late search')
    plans = record['plans']
    if len(plans)<4:
        return []
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as data:
        z = {k:data[k] for k in ('observed','actions','ticks','paddle','goal','state')}
    goal = z['goal']
    miss = float(1000*np.linalg.norm(z['state'][-1,0,:2].astype(float)-goal))
    xy = z['state'][:,1:,:2].astype(float)
    peak = float(1000*np.linalg.norm(xy-xy[0],axis=-1).max())
    rows = []
    for k in range(3,len(plans)):
        if 'horizon' not in plans[k]:
            continue
        def replan(mode):
            events = history(models[2],z,plans,k)
            return planner.plan(z['observed'][k],goal,5-k,models,geometry,mode,events)
        full = replan('full')
        logged = dict(plans[k])
        logged.pop('planning_ms')
        check(full,logged,'saved search')
        control = replan('noexpand')
        def command(p):
            return p['commands'][:1]
        rows.append(dict(split=folder.name,case=i,push=k+1,full=available(full,goal),
                         noexpand=available(control,goal),changed=command(full)!=command(control),
                         pass_joint=bool(miss<=10 and peak<=20),error_mm=miss,peak_mm=peak))
    return rows


def summarize(rows):
    out = {}
    for push in (4,5):
        group = [r for r in rows if r['push']==push]
        gain = [r for r in group if r['full']['hit'] and not r['noexpand']['hit']]
        lose = [r for r in group if not r['full']['hit'] and r['noexpand']['hit']]
        out[str(push)] = dict(searches=len(group),changed=sum(r['changed'] for r in group),
                              full_empty=sum(r['full']['feasible']==0 for r in group),
                              noexpand_empty=sum(r['noexpand']['feasible']==0 for r in group),
                              full_hit=sum(r['full']['hit'] for r in group),
                              noexpand_hit=sum(r['noexpand']['hit'] for r in group),
                              gained=len(gain),lost=len(lose),
                              actual_pass_if_gained=sum(r['pass_joint'] for r in gain),
                              actual_pass_if_lost=sum(r['pass_joint'] for r in lose))
    return out


def audit(root,publish=False,split=None):
    dst = root/'opportunity.json'
    if publish and (split or dst.exists()):
        raise ValueError('Only a new, complete study can be published')
    models = planner.load_models()
    models[2]['engine'] = Verifier(V33_WEIGHTS,workers=3)
    rows,hashes = [],{}
    try:
        for s in ((split,) if split else robot.FAMILIES):
            folder = root/'paired'/s
            if not (folder/'complete.txt').is_file():
                raise ValueError(f'Incomplete split {s}')
            meta = read(folder/'manifest.json')
            geometry = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
            if meta['model_sha256']!=digest(robot.MODEL):
                raise ValueError('Wrong model')
            for i in range(robot.BLOCKS['paired'][1]):
                for ext in ('npz','json'):
                    src = folder/f'full-{i:03d}.{ext}'
                    hashes[src.relative_to(root).as_posix()] = digest(src)
                rows.extend(audit_case(folder,i,models,geometry))
    finally:
        models[2]['engine'].close()
    report = dict(summary=summarize(rows),rows=rows,sources=hashes)
    if publish:
        save(dst,report)
    elif not split:
        compare(report,read(dst),'late opportunities')
    print(report['summary'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    cli.add_argument('--split',choices=robot.FAMILIES)
    audit(**vars(cli.parse_args()))
