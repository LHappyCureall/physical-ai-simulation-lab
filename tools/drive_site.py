"""Export measured V80 choices, contact limits and four-step forecasts."""
from argparse import ArgumentParser
import json
import shutil

import numpy as np

from drive_lab import robot,score_report
from tools.fork_site import layout,branches
from drive_lab.score_protocol import roster,verify_cases,winners,changes
from tools.budget_site import archive,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V80 paired Franka review

Run `python v80-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes, timing and four-step means. The branch and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/DRIVE_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def annotated(split,index,case,*,root=ROOT,winner=winners,compare=changes):
    trial = layout(split,index,case,root)
    folder = root/'paired'/split
    with np.load(folder/f'full-{index:03d}.npz',allow_pickle=False) as z:
        goal = z['goal']
    plans = read(folder/f'full-{index:03d}.json')['plans']
    for search in case['full']['searches']:
        push = search['stroke']+1
        h = plans[push-1]['horizon']
        view = trial['forecasts'][str(push)]
        review = search['review']
        eligible = [j for j,f in enumerate(review) if f['feasible']]
        if not eligible:
            if view['options']:
                raise ValueError('Inconsistent contact veto')
            continue
        selected = winner(review)
        different = compare(search)
        view.update(removed=h['unsafe_removed'],inverted=h['drive_rays'],
                    observed=search.get('observed_residual_mm'),
                    choices={k:eligible.index(j) for k,j in selected.items()},
                    changes=[k for k,r in different.items() if r['command']])
        for j,option in zip(eligible,view['options'],strict=True):
            f = h['finalists'][j]
            if option['chosen']!=(j==selected['full']):
                raise ValueError('Choice mismatch')
            command = np.asarray(review[j]['first'][:4]).reshape(2,2)
            option.update(capacity=round(f['capacity_mm'],3),residual=round(f['residual_mm'],3),
                          gap=round(f['clearance_mm'],3),guard=round(f['guard_cost_m']*1000,3),
                          stroke=((command-goal)*1000).round(3).tolist(),
                          costs={k:round(cost*1000,4) for k,cost in review[j]['costs'].items()})
    return trial


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [annotated(s,i,case) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
    approach = read(ROOT/'travel_eval.json')
    for row,case in zip(layouts,approach['cases'],strict=True):
        if (row['split'],row['index'])!=(case['split'],case['case']):
            raise ValueError('Wrong approach index')
        row['approach'] = case['full']
    shapes = {s:[(a*1000).round(4).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    movies = {s:next(j for j,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for film in ('action','regression'):
        pick = read(ROOT/(film+'-pair.json'))['selection']
        i = next(j for j,r in enumerate(layouts) if (r['split'],r['index'])==(pick['split'],pick['case']))
        if [a['ok'] for a in layouts[i]['arms']] != [film=='regression',film=='action']:
            raise ValueError('Invalid outcome')
        movies[film] = i
    stats = [dict(passed=study[m]['successes'],breaches=study[m]['breaches'],
                  p95=study[m]['all_calls']['p95_ms']) for m in ('v46','full')]
    results = read(ROOT/'rollout.json')['paired']['full']
    for row,trial in zip(layouts,results['cases'],strict=True):
        if (row['split'],row['index'])!=(trial['split'],trial['case']):
            raise ValueError('Mismatched rollout')
        row['error'] = [[round(t[k],3) for k in ('rotation_before_deg','rotation_reference_deg','rotation_after_deg','xy_after_mm')]
                        for t in trial['windows'][0]['steps']] if trial['windows'] else []
    sweep = read(ROOT/'sweep/results.json')['cases']
    index = {(row['split'],row['index']):i for i,row in enumerate(layouts)}
    for row in sweep:
        s,i = row['split'],row['case']
        entry = next(x for x in read(ROOT/'sweep'/s/'schedule.json')['rows'] if x['case']==i)
        row.update(layout=index[s,i],drive=entry['drive_mm'],predicted=entry['prediction_mm'],
                   nominal=entry['nominal_pick'],available=entry['available'])
    if len({x['layout'] for x in sweep})!=12 or any(len(x['trials'])!=4 for x in sweep):
        raise ValueError('Missing travel tests')
    payload = dict(sweep=sweep,branches=branches(ROOT,robot.v76,20,fifth_key="fifth_executed"),shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const drive80 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,80)
    else:
        archive(root=ROOT,version=80,checker=score_report,info=GUIDE,package='drive_lab')
        (WEB/'drive-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v80-'+name))
