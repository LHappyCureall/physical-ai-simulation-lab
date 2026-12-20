"""Count first commands changed by each V60 score term on a fixed feasible pool."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read, compare
from . import robot, learn
from .score_protocol import roster


def alternatives(h, push, goal, scores, seed):
    pool = h['finalists']
    feasible = np.flatnonzero([p['feasible'] for p in pool])
    if not len(feasible) or h['selected'] not in feasible:
        raise ValueError('No feasible winner for this push')

    def heads(raw):
        v,a = (raw-raw[feasible].mean(axis=0)).T
        return (-(.014 if push>=4 else .006)*np.clip(v,-.7,.7),
                -(.00115 if push>=4 else .00065)*np.clip(a,-3.,3.))

    value,actor = heads(scores)
    v0,a0 = heads(seed)
    move = np.zeros(len(pool))
    for i,p in enumerate(pool):
        if push==4 and p['body']:
            distance = np.linalg.norm(goal-np.asarray(p['path'][-1][0][:2]))
            plausible = len(p['commands'])==2 and distance<=.010 and p['predicted_hit_mass']>=.50
            move[i] = .003 if plausible else .015
    def column(key):
        return np.array([p[key] for p in pool])
    np.testing.assert_allclose(value+move,column('budget_cost_m'),atol=1e-10,rtol=0.)
    np.testing.assert_allclose(actor,column('policy_cost_delta_m'),atol=1e-10,rtol=0.)
    total = column('cost_m')

    def pick(cost):
        return int(feasible[np.argmin(cost[feasible])])
    if pick(total)!=h['selected']:
        raise ValueError('Inconsistent greedy winner')
    return dict(no_value=pick(total-value),no_actor=pick(total-actor),
                no_network=pick(total-value-actor),no_surcharge=pick(total-move),
                no_budget=pick(total-value-move),no_shortfall=pick(total-column('underpush_cost_m')),
                seed=pick(total-value-actor+v0+a0))


def trial(root, split, i, nets):
    folder = root/'paired'/split
    name = f'full-{i:03d}'
    log = read(folder/(name+'.json'))
    with np.load(folder/(name+'.npz'),allow_pickle=False) as z:
        obs,goal,actions = z['observed'],z['goal'],z['actions']
        poses = z['state'][:,:,:2].astype(float)
    peak = 1000*np.linalg.norm(poses[:,1:]-poses[0,1:],axis=2).max()
    error = 1000*np.linalg.norm(poses[-1,0]-goal)
    if (log['split'],log['case'],log['mode'])!=(split,i,'full') or len(actions)!=len(log['actions']):
        raise ValueError('Wrong execution log')
    rows = []
    for k in range(1,len(actions)):
        h = log['plans'][k]['horizon']
        pool,j = h['finalists'],h['selected']
        scores,seed = [learn.infer(net,obs[k],obs[0],goal,5-k,pool) for net in nets]
        np.testing.assert_allclose(scores,[[p['value'],p['logit']] for p in pool],rtol=0.,atol=1e-8)
        picks = alternatives(h,k+1,goal,scores,seed)
        command = pool[j]['commands'][0]
        np.testing.assert_allclose(actions[k],command,rtol=0.,atol=1e-7)
        changed = [key for key,idx in picks.items() if pool[idx]['commands'][0]!=command]
        feasible = [p for p in pool if p['feasible']]
        rows.append(dict(push=k+1,selected=j,other_indices=picks,changed=changed,
                         neighbor=bool(pool[j]['body']),
                         can_move_neighbor=any(p['body'] for p in feasible),
                         can_push_target=any(not p['body'] for p in feasible),
                         only_one_command=len({tuple(p['commands'][0]) for p in feasible})==1))
    return dict(split=split,case=i,pass_joint=bool(peak<=20 and error<=10),decisions=rows,
                json=digest(folder/(name+'.json')),archive=digest(folder/(name+'.npz')))


def summarize(cases):
    rows = [r for c in cases for r in c['decisions']]
    def count(data):
        keys = rows[0]['other_indices']
        return dict(executed=len(data),one_choice=sum(d['only_one_command'] for d in data),
                    both_bodies=sum(d['can_move_neighbor'] and d['can_push_target'] for d in data),
                    neighbor=sum(d['neighbor'] for d in data),
                    changed={k:sum(k in d['changed'] for d in data) for k in keys})
    return dict(total=count(rows),by_push={str(i):count([r for r in rows if r['push']==i])
                                           for i in range(2,6)})


def audit(root,publish=False):
    nets = [learn.load(model) for model in (robot.MODEL,robot.SEED)]
    cases = [trial(root,s,i,nets) for s,i in roster('paired')]
    result = dict(**summarize(cases),cases=cases)
    path = root/'influence.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,result)
    else:
        compare(result,read(path),'V60 fixed candidates')
    print(summarize(cases))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
