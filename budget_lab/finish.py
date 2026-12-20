"""Separate missing, unselected and missed final-push opportunities in paired logs."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.score import save
from pose_lab.audit import read, compare
from .score_protocol import roster, BASELINE


def classify(h, goal, outcome, breach):
    """Opportunity is defined only within the retained, physically checked set."""
    pool = h['finalists']
    j = h['selected']
    def predicted(r):
        return float(1000*np.linalg.norm(goal-np.asarray(r['path'][-1][0][:2])))
    feasible = [r for r in pool if r['feasible']]
    if j is None or not pool[j]['feasible'] or any(len(p['commands'])!=1 for p in feasible):
        raise ValueError('Expected a verified one-push winner')
    picked = predicted(pool[j])
    best = min(map(predicted,feasible))
    if outcome:
        label = 'pass'
    elif breach:
        label = 'breach'
    elif best>10.:
        label = 'no_predicted_hit'
    elif picked>10.:
        label = 'hit_not_selected'
    else:
        label = 'forecast_miss'
    return dict(result=label,best_mm=best,selected_mm=picked,
                verified=len(pool),feasible=len(feasible))


def trial(folder, stem):
    log = read(folder/(stem+'.json'))
    with np.load(folder/(stem+'.npz'),allow_pickle=False) as z:
        xy,ticks,goal = z['state'][:,:,:2].astype(float),z['ticks'],z['goal']
    n = len(ticks)-1
    if n!=len(log['actions']) or not 1<=n<=5 or ticks[-1]!=len(xy)-1:
        raise ValueError('Unexpected stroke boundaries')
    axis = goal-xy[0,0]
    short = float(1000*(goal-xy[-1,0])@axis/np.linalg.norm(axis))
    miss = 1000*np.linalg.norm(xy[ticks,0]-goal,axis=-1)
    peak = float(1000*np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max())
    ok = bool(miss[-1]<=10 and peak<=20)
    record = dict(n=n,short_mm=short,peak_mm=peak,success=ok,
                  error_mm=miss.tolist(),neighbor4=False,fifth=None)
    if n>=4:
        record['neighbor4'] = bool(log['plans'][3]['horizon']['body'])
    if n==5:
        record['fifth'] = classify(log['plans'][4]['horizon'],goal,ok,peak>20)
    return record


def summary(rows):
    moves = [r for r in rows if r['neighbor4']]
    last = [r for r in rows if r['fifth']]
    short = [r for r in last if r['short_mm']>10]
    def outcomes(group):
        return dict(Counter(r['fifth']['result'] for r in group))
    return dict(passes=sum(r['success'] for r in rows),fourth=sum(r['n']>=4 for r in rows),
                neighbor4=len(moves),neighbor4_pass=sum(r['success'] for r in moves),
                short=sum(r['short_mm']>10 for r in rows),fifth=len(last),results=outcomes(last),
                fifth_short=outcomes(short),predicted=sum(r['fifth']['selected_mm']<=10 for r in last),
                predicted_pass=sum(r['success'] and r['fifth']['selected_mm']<=10 for r in last))


def audit(root,publish=False):
    rows = [dict(split=s,case=i,**{m:trial(root/'paired'/s,f'{m}-{i:03d}') for m in BASELINE})
            for s,i in roster('paired')]
    totals = {m:summary([r[m] for r in rows]) for m in BASELINE}
    record = dict(totals=totals,cases=rows)
    path = root/'finish.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path,record)
    else:
        compare(record,read(path),'V60 last push')
    print(totals)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--publish',action='store_true')
    audit(**vars(cli.parse_args()))
