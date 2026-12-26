"""Verify V87 sensor-controlled forks and measure returns from the last pre-stop action."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from bound_lab import robot,planner
from budget_lab.branch_score import audit as verify_physical
from budget_lab.train import GAMMA,returns
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import branch


def finish(stem,k):
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        target,ok,breach = returns(z['state'],z['ticks'],z['goal'])
        h = log['plans'][k]['horizon']
        action = h['finalists'][h['selected']]
        np.testing.assert_array_equal(z['actions'][k],action['commands'][0])
        return dict(index=h['selected'],body=action['body'],later_pushes=len(target)-k-1,
                    predicted=float(action['value']),realized=float(target[k]),
                    success=ok,breach=breach,stop=log['status']=='planner stop')


def measure(root):
    records = []
    for item in read(root/'scores.json')['cases']:
        s,i,k = item['split'],item['case'],item['push']-1
        row = dict(split=s,case=i,push=k+1,archived=finish(branch.source(s,i),k))
        if not row['archived']['stop'] or row['archived']['later_pushes']:
            raise ValueError('The archived action did not immediately precede a stop')
        for mode in branch.MODES:
            arm = finish(root/s/f'{mode}-{i:03d}',k)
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
                            continued=sum(r['later_pushes']>0 for r in rows),
                            mean_return=float(np.mean([r['realized'] for r in rows])))
    return dict(scores_sha256=digest(root/'scores.json'),discount=GAMMA,cases=records,
                improved=sum(g>0. for g in gains),median_gain=float(np.median(gains)),
                mean_gain=float(np.mean(gains)),totals=totals)


def audit(root,publish=False):
    path = root/'returns.json'
    if publish and path.exists():
        raise FileExistsError(path)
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
        compare(report,read(path),'V87 branch returns')
    print(summary,report['totals'],report['improved'],report['mean_gain'],report['median_gain'])
    return report


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
