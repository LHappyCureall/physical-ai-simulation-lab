"""Export measured V68 checkpoints, fourth-push alternatives and terminal forecasts."""
from argparse import ArgumentParser
import json
import shutil

import numpy as np

from fork_lab import robot,score_report
from fork_lab.rotation import yaw
from clearance_lab import robot as previous
from fork_lab.score_protocol import finish,roster,verify_cases
from tools.budget_site import archive,observed,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V68 paired Franka review

Run `python v68-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes and recorded planner times. The branch, rollout and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/FORK_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def positions(split,case,arm,result,root=ROOT,*,push=4):
    """Read real ticks since the common restart. Keep exact boundary samples."""
    with np.load(root/f'branches/{split}/{arm}-{case:03d}.npz',allow_pickle=False) as z:
        states,ticks,goal = z['state'].astype(float),z['ticks'][push-1:],z['goal']
        if float(z['hz'].item())!=240. or not 2<=len(ticks)<=7-push:
            raise ValueError('Unrecognized branch timing')
    ids = np.unique(np.r_[np.arange(ticks[0],ticks[-1],16),ticks])
    xy = (states[ids,:,:2]-goal)*1000.
    expected = [result['immediate_mm'],result['final_mm']]
    np.testing.assert_allclose(np.linalg.norm(xy[np.searchsorted(ids,ticks[[1,-1]]),0],axis=1),
                               expected,rtol=0.,atol=.001)
    angle = np.rad2deg(yaw(states[ids]))
    frames = np.column_stack((ids-ticks[0],np.dstack((xy,angle)).reshape(len(ids),-1)))
    return dict(frames=frames.round(3).tolist(),boundary=int(ticks[1]-ticks[0]),
                **(dict(push=push,bounds=(ticks[1:]-ticks[0]).tolist()) if push!=4 else {}))


def branches(root=ROOT,source=previous,count=13,*,fifth_key='final_push'):
    scores = read(root/'branches/scores.json')
    returns = read(root/'branches/returns.json')
    out = []
    for c,d in zip(scores['cases'],returns['cases'],strict=True):
        if (c['split'],c['case'])!=(d['split'],d['case']):
            raise ValueError('Restored returns out of order')
        trials = []
        for arm in ('factual','alternative'):
            result,experience = c[arm],d[arm]
            if result['joint']!=experience['success']:
                raise ValueError('Inconsistent branch outcome')
            trials.append(dict(**positions(c['split'],c['case'],arm,result,root,
                                           push=c['push'] if fifth_key is None else 4),
                               after=result['immediate_mm'],final=result['final_mm'],
                               drift=result['peak_mm'],reward=experience['realized'],
                               fifth=(c['push']+experience['later_pushes']==5 if fifth_key is None
                                      else experience[fifth_key])))
        shapes = [(a*1000).round(4).tolist() for a in source.arm_layout(c['split'])]
        out.append(dict(split=c['split'],index=c['case'],trials=trials,shapes=shapes,
                        **({'push':c['push']} if fifth_key is None else {})))
    if len(out)!=count:
        raise ValueError('Missing physical branches')
    return out


def layout(split,i,case,root=ROOT):
    folder = root/'paired'/split
    if (case['split'],case['case'])!=(split,i):
        raise ValueError('Wrong case index')
    arms = []
    for m in ('v46','full'):
        arm = observed(folder,f'{m}-{i:03d}')
        r = case[m]
        np.testing.assert_allclose(arm['mm'][-1],[r['final_mm'],r['peak_mm']],atol=.001,rtol=0.)
        if arm['ok']!=r['success'] or len(arm['actions'])!=len(r['strokes'])+1:
            raise ValueError('Mismatched outcome')
        arms.append(arm)
    record = case['full']
    plans = read(folder/f'full-{i:03d}.json')['plans']
    with np.load(folder/f'full-{i:03d}.npz',allow_pickle=False) as z:
        goal = z['goal']
    forecasts = {}
    for push,plan in enumerate(plans,start=1):
        if 'horizon' not in plan:
            continue
        h = plan['horizon']
        selected = h['selected']
        rows = []
        for j,r in enumerate(h['finalists']):
            if not r['feasible']:
                continue
            xy = 1000*(np.asarray(r['path'])[:,0,:2]-goal)
            rows.append(dict(chosen=j==selected,body=r['body'],path=xy.round(3).tolist(),
                             yaw=round(float(np.rad2deg(r['yaw_delta'][-1])),3),
                             reach=round(r['reach'],5),rays=r.get('future_rays'),
                             best=round(float(np.linalg.norm(xy[-1])),4)))
        if sum(r['chosen'] for r in rows)!=int(bool(rows)):
            raise ValueError('Feasible plan missing')
        entry = dict(ms=round(plan['planning_ms'],3),branches=h['expanded_parents']
                     if h['fork'] else 0,options=rows)
        if 'screened' in h:
            entry.update({k:h[k] for k in ('generated','screened','kept')})
            entry['branches'] = h.get('expanded_parents',0)
            for view,f in zip(rows,(r for r in h['finalists'] if r['feasible']),strict=True):
                view['world'] = round(1000*f['world_cost_m'],3)
                view['guide'] = (1000*(np.asarray(f['unrotated'])[:,0,:2]-goal)).round(3).tolist()
        forecasts[str(push)] = entry
    return dict(split=split,index=i,arms=arms,finish=finish(record),forecasts=forecasts)


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [layout(s,i,case) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
    shapes = {s:[(a*1000).round(4).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    movies = {s:next(j for j,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for film in ('action','regression'):
        pick = read(ROOT/(film+'-pair.json'))['selection']
        i = next(j for j,r in enumerate(layouts) if (r['split'],r['index'])==(pick['split'],pick['case']))
        if [a['ok'] for a in layouts[i]['arms']] != [film=='regression',film=='action']:
            raise ValueError('Invalid outcome')
        movies[film] = i
    stats = [dict(passed=study[m]['successes'],breaches=study[m]['breaches'],
                  p95=study[m]['work']['by_push']['5']['search']['p95_ms']) for m in ('v46','full')]
    payload = dict(branches=branches(),shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const fork68 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,68)
    else:
        archive(root=ROOT,version=68,checker=score_report,info=GUIDE,package='fork_lab')
        (WEB/'fork-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v68-'+name))
