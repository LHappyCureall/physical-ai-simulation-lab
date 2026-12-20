"""Export measured V64 checkpoints, first-contact clearances and fifth-push availability."""
from argparse import ArgumentParser
import json
import shutil

import numpy as np

from clearance_lab import robot,score_report
from clearance_lab.score_protocol import finish,roster,verify_cases
from tools.budget_site import archive,observed,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V64 paired Franka review

Run `python v64-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes and recorded planner times. The additional rejected
checkpoint diagnostic and fresh RGB-D replay require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/CLEARANCE_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def layout(split,i,case,late):
    folder = ROOT/'paired'/split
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
    guard = record['probe']['clearance']
    plans = read(folder/f'full-{i:03d}.json')['plans']
    forecasts = []
    for push,plan in enumerate(plans[1:len(arms[1]['actions'])-1],start=2):
        h = plan['horizon']
        r = h['finalists'][h['selected']]
        options = sum(f['feasible'] for f in h['finalists'])
        entry = dict(extra=h['extra_rays'],reach=round(r['reach'],5),options=options)
        if push>=4:
            audit = late[split,i,push]
            if (audit['full']['feasible']!=options or audit['pass_joint']!=arms[1]['ok']
                    or audit['full']['extra']!=h['extra_rays']):
                raise ValueError('Replanned search disagrees with the executed decision')
            entry['best'] = [audit[key]['best_mm'] for key in ('noexpand','full')]
        forecasts.append(entry)
    return dict(split=split,index=i,arms=arms,early=[case[m]['probe']['any_early'] for m in ('v46','full')],
                gaps=[round(guard[k],3) for k in ('before_mm','after_mm')],
                modified=guard['modified'],finish=finish(record),forecasts=forecasts)


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    late = {(r['split'],r['case'],r['push']):r for r in read(ROOT/'opportunity.json')['rows']}
    layouts = [layout(s,i,case,late) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
    shapes = {s:[(a*1000).round(4).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    movies = {s:next(j for j,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for film in ('action','regression'):
        pick = read(ROOT/(film+'-pair.json'))['selection']
        i = next(j for j,r in enumerate(layouts) if (r['split'],r['index'])==(pick['split'],pick['case']))
        if [a['ok'] for a in layouts[i]['arms']] != [film=='regression',film=='action']:
            raise ValueError('Invalid outcome')
        movies[film] = i
    stats = [dict(passed=study[m]['successes'],breaches=study[m]['breaches'],
                  p95=study[m]['search']['p95_ms']) for m in ('v46','full')]
    payload = dict(shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const clearance64 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,64)
    else:
        archive(root=ROOT,version=64,checker=score_report,info=GUIDE,package='clearance_lab')
        (WEB/'clearance-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v64-'+name))
