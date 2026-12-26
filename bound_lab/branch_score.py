"""V83. Verify V80 development-only forks and recompute fourth-push delayed rewards."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch_score import audit as verify_physical
from budget_lab.train import GAMMA,returns
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from drive_lab import robot,planner
from . import branch


def eligible():
    """Identify every safe miss with a distinct fourth stroke in V80's fitting population."""
    groups = {}
    for s in robot.FAMILIES:
        cases = []
        for i in range(22):
            stem = branch.source(s,i)
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                if len(z['actions'])<4:
                    continue
                _,ok,breach = returns(z['state'],z['ticks'],z['goal'])
                if ok or breach:
                    continue
                plan = read(stem.with_suffix('.json'))['plans'][3]
                np.testing.assert_array_equal(z['actions'][3],plan['commands'][0])
                if branch.choose(plan) is not None:
                    cases.append((i,4))
        groups[s] = tuple(cases)
    return groups


def finish(stem):
    """Separate no fifth stroke from execution without any predicted hit."""
    log = read(stem.with_suffix('.json'))
    last = log['plans'][4].get('horizon',{}) if len(log['plans'])>=5 else {}
    valid = [f for f in last.get('finalists',[]) if f['feasible']]
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        state,ticks,goal = z['state'],z['ticks'],z['goal']
        outcome,ok,breach = returns(state,ticks,goal)
        xy = state[:,0,:2].astype(float)
        axis = goal-xy[0]
        axis /= np.linalg.norm(axis)
        short = float(1000*(goal-xy[-1])@axis)
        h = log['plans'][3]['horizon']
        action = h['finalists'][h['selected']]
        np.testing.assert_array_equal(z['actions'][3],action['commands'][0])
        if len(outcome) not in (4,5) or bool(valid)!=(len(outcome)==5):
            raise ValueError('Unexpected final decision')
        return dict(fifth_executed=len(outcome)==5,feasible=len(valid),
                    predicted_hit=any(f['predicted_hit_mass']>0. for f in valid),
                    forward_short_mm=short,fourth_index=h['selected'],body=action['body'],
                    predicted=float(action['value']),realized=float(outcome[3]),success=ok,breach=breach)


def measure(root):
    records = []
    for item in read(root/'scores.json')['cases']:
        s,i = item['split'],item['case']
        row = dict(split=s,case=i,archived=finish(branch.source(s,i)))
        for mode in branch.MODES:
            arm = finish(root/s/f'{mode}-{i:03d}')
            if arm['success']!=item[mode]['joint'] or arm['breach']!=(item[mode]['peak_mm']>20.):
                raise ValueError('Branch labels disagree')
            row[mode] = arm
        row['return_gain'] = row['alternative']['realized']-row['factual']['realized']
        records.append(row)
    gains = [r['return_gain'] for r in records]
    totals = {}
    for mode in ('archived',*branch.MODES):
        rows = [r[mode] for r in records]
        totals[mode] = dict(success=sum(r['success'] for r in rows),breach=sum(r['breach'] for r in rows),
                            fifth=sum(r['fifth_executed'] for r in rows),
                            predicted_hit=sum(r['predicted_hit'] for r in rows),
                            under_10mm=sum(r['forward_short_mm']>10. for r in rows))
    return dict(scores_sha256=digest(root/'scores.json'),discount=GAMMA,cases=records,
                improved=sum(g>0. for g in gains),median_gain=float(np.median(gains)),
                mean_gain=float(np.mean(gains)),totals=totals)


def audit(root,publish=False):
    path = root/'returns.json'
    if publish and path.exists():
        raise FileExistsError(path)
    if eligible()!=branch.DESIGN:
        raise ValueError('Incomplete failure selection')
    for split in branch.DESIGN:
        folder = root/split
        schedule = branch.schedule(split)
        names = [f"{m}-{r['case']:03d}" for r in schedule['cases'] for m in r['order']]
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or read(folder/'manifest.json')['recordings']!=names):
            raise ValueError('Incomplete branch archive')
        for ext,extra in [('npz',['scan']),('json',['schedule','manifest'])]:
            if {p.stem for p in folder.glob('*.'+ext)}!=set(names+extra):
                raise ValueError('Unscheduled branch recording')
    summary = verify_physical(root,publish,branch=branch,robot=robot,planner=planner)
    report = measure(root)
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'V83 branch returns')
    print(summary,report['totals'],report['improved'],report['mean_gain'],report['median_gain'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
