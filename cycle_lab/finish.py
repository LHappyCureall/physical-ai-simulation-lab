"""Distinguish an unreachable endpoint from optimistic final predictions."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import read,compare
from . import robot
from .score_protocol import roster


def assess(folder,case,mode):
    stem = folder/f'{mode}-{case:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['mode'],log['case'],log['split'])!=(mode,case,folder.name):
        raise ValueError('Unmatched recording')
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
        ticks = z['ticks']
        goal = z['goal']
        xy = z['state'][:,:,:2].astype(float)
        actions = z['actions']
        if len(ticks)!=len(actions)+1:
            raise ValueError('Missing stroke boundary')
    miss = np.linalg.norm(xy[ticks,0]-goal,axis=1)*1000
    neighbor = np.linalg.norm(xy[:,1:]-xy[0,1:],axis=-1).max(1)*1000
    def passed(k):
        return bool(miss[k]<=10. and neighbor[:ticks[k]+1].max()<=20.)
    prev = min(4,len(actions))
    row = dict(pass_four=passed(prev),success=passed(-1),before_mm=float(miss[prev]),
               final_mm=float(miss[-1]),issued=len(actions)==5,
               planning=len(log['plans'])==5,breach=bool(neighbor.max()>20.))
    if not row['issued']:
        return row
    plan = log['plans'][4]
    h = plan['horizon']
    f = h['finalists'][h['selected']]
    np.testing.assert_array_equal(f['commands'][0],actions[4])
    def gap(item):
        return float(1000*np.linalg.norm(np.asarray(item['path'][-1][0][:2])-goal))
    best = min(gap(item) for item in h['finalists'] if item['feasible'])
    along = goal-xy[ticks[4],0]
    along /= max(1.e-9,np.linalg.norm(along))
    err = 1000*(np.asarray(f['path'][-1][0][:2])-xy[ticks[5],0])
    row.update(predicted_mm=gap(f),best_predicted_mm=best,body=f['body'],
               forward_optimism_mm=float(err@along),cross_track_mm=float(abs(err@[-along[1],along[0]])))
    return row


def totals(rows):
    fifth = [r for r in rows if r['issued']]
    near = [r for r in fifth if r['predicted_mm']<=10.]
    def median(key):
        return float(np.median([r[key] for r in fifth])) if fifth else None
    return dict(layouts=len(rows),four=sum(r['pass_four'] for r in rows),five=sum(r['success'] for r in rows),
                rescued=sum(not r['pass_four'] and r['success'] for r in rows),
                lost=sum(r['pass_four'] and not r['success'] for r in rows),
                called=sum(r['planning'] for r in rows),issued=len(fifth),
                predicted_in_goal=len(near),measured_in_goal=sum(r['final_mm']<=10. for r in near),
                predicted_miss_but_passed=sum(r['predicted_mm']>10. and r['success'] for r in fifth),
                missed_available_prediction=sum(r['predicted_mm']>10.>=r['best_predicted_mm'] for r in fifth),
                no_predicted_hit=sum(r['best_predicted_mm']>10. for r in fifth),
                median_before_mm=median('before_mm'),median_predicted_mm=median('predicted_mm'),
                median_final_mm=median('final_mm'),median_forward_optimism_mm=median('forward_optimism_mm'),
                median_cross_track_mm=median('cross_track_mm'))


def audit(root,publish):
    out = root/'finish.json'
    if publish and out.exists():
        raise FileExistsError(out)
    arms = ('v46','full')
    records = []
    for split,i in roster('paired'):
        folder = root/'paired'/split
        records.append(dict(split=split,case=i,**{m:assess(folder,i,m) for m in arms}))
    both = [r for r in records if all(r[m]['issued'] for m in arms)]
    result = dict(manifests={s:digest(root/'paired'/s/'manifest.json') for s in robot.FAMILIES},cases=records)
    for field,rows in [('all',records),('both',both)]:
        result[field] = {m:totals([r[m] for r in rows]) for m in arms}
        print(field,result[field])
    if (root/'scores/paired.json').exists():
        study = read(root/'scores/paired.json')
        for c,d in zip(records,study['cases'],strict=True):
            if (c['split'],c['case'])!=(d['split'],d['case']) or any(
                    c[m]['success']!=d[m]['success'] for m in arms):
                raise ValueError('Final status differs from the physical audit')
    if publish:
        save(out,result)
    else:
        compare(result,read(out),'final pushes')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=robot.ROOT)
    parser.add_argument('--publish',action='store_true')
    audit(**vars(parser.parse_args()))
