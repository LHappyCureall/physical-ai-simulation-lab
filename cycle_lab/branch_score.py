"""Re-derive the V71 failure roster and verify its two RGB-D continuations."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from budget_lab.branch_score import audit as check_replay
from budget_lab.train import GAMMA,returns
from fork_lab import planner,robot
from fork_lab.branch import choose as reach_choice
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare,read
from . import branch


def eligible():
    """Inspect each V68 development rollout once. Keep holdouts outside this selection."""
    result = {}
    for s in robot.FAMILIES:
        selected = []
        for i in range(22):
            stem = branch.source(s,i)
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                if len(z['actions'])<4:
                    continue
                xy = z['state'][:,:,:2].astype(float)
                miss = np.linalg.norm(xy[-1,0]-z['goal'])
                peak = np.linalg.norm(xy[:,1:]-xy[:1,1:],axis=2).max()
                if peak>.020 or miss<=.010:
                    continue
                plan = read(stem.with_suffix('.json'))['plans'][3]
                np.testing.assert_array_equal(plan['commands'][0],z['actions'][3])
                if branch.choose(plan) is not None:
                    selected.append((i,4))
        result[s] = tuple(selected)
    return result


def outcomes(root):
    """Compare realized fourth-push returns under the same reward as V71."""
    cases = []
    source = root/'scores.json'
    for row in read(source)['cases']:
        s,i = row['split'],row['case']
        decision = read(branch.source(s,i).with_suffix('.json'))['plans'][3]['horizon']
        prior = reach_choice(dict(horizon=decision,commands=decision['finalists'][decision['selected']]['commands']))
        pair = dict(split=s,case=i,reach_only=prior)
        for mode in branch.MODES:
            stem = root/s/f'{mode}-{i:03d}'
            data = read(stem.with_suffix('.json'))
            h = data['plans'][3]['horizon']
            j = h['selected']
            if h['finalists']!=decision['finalists']:
                raise ValueError('Changed candidate pool')
            action = h['finalists'][j]
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                reward,passed,breached = returns(z['state'],z['ticks'],z['goal'])
                if passed!=row[mode]['joint'] or breached!=(row[mode]['peak_mm']>20.):
                    raise ValueError('Return and trajectory labels differ')
                np.testing.assert_array_equal(z['actions'][3],action['commands'][0])
                count = len(z['actions'])
                target = np.asarray(action['path'][0][0][:2])
                xy = z['state'][z['ticks'][4],0,:2].astype(float)
                forecast_error = float(1000*np.linalg.norm(target-xy))
            pair[mode] = dict(index=j,body=action['body'],reach=action['reach'],
                              predicted=action['value'],realized=float(reward[3]),
                              forecast_error_mm=forecast_error,final_push=count==5,success=passed,breach=breached)
        pair['changed_from_reach'] = pair['alternative']['index']!=prior
        initial,choice = [decision['finalists'][pair[m]['index']] for m in branch.MODES]
        pair['variation'] = branch.variation(initial,choice)
        pair['return_gain'] = pair['alternative']['realized']-pair['factual']['realized']
        cases.append(pair)
    gains = [r['return_gain'] for r in cases]
    return dict(scores_sha256=digest(source),discount=GAMMA,improved=sum(g>0 for g in gains),
                changed_from_reach=sum(r['changed_from_reach'] for r in cases),
                mean_gain=float(np.mean(gains)),median_gain=float(np.median(gains)),cases=cases)


def audit(root,publish=False):
    path = root/'returns.json'
    if publish and path.exists():
        raise FileExistsError(path)
    if eligible()!=branch.DESIGN:
        raise ValueError('Expected every eligible V68 development failure')
    for s in branch.DESIGN:
        folder = root/s
        schedule = branch.schedule(s)
        names = [f"{m}-{row['case']:03d}" for row in schedule['cases'] for m in row['order']]
        manifest = read(folder/'manifest.json')
        if ((folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists()
                or manifest['recordings']!=names or manifest['model']!=digest(robot.MODEL)):
            raise ValueError('Incomplete branch capture')
        for ext,required in [('npz',['scan']),('json',['manifest','schedule'])]:
            if {f.stem for f in folder.glob('*.'+ext)}!=set(names+required):
                raise ValueError('Unexpected or missing intervention records')
    summary = check_replay(root,publish,planner=planner,robot=robot,branch=branch)
    report = outcomes(root)
    if publish:
        save(path,report)
    else:
        compare(report,read(path),'V71 returns')
    return summary


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    print(audit(**vars(cli.parse_args())))
