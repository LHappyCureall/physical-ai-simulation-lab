"""Export measured V76 checkpoints, contact masks and four-step forecasts."""
from argparse import ArgumentParser
import json
import shutil

import numpy as np

from stage_lab import robot,score_report
from tools.fork_site import layout
from stage_lab.access import reconstruct
from stage_lab.score_protocol import roster,verify_cases
from tools.budget_site import archive,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V76 paired Franka review

Run `python v76-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes, timing and four-step means. The contact and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/STAGE_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def annotated(split,index,case):
    trial = layout(split,index,case,ROOT)
    rows = reconstruct(ROOT/'paired'/split,index)
    for k,access in rows.items():
        h = trial['forecasts'][k]
        for option,view in zip(h['options'],access.pop('masks'),strict=True):
            if view['chosen']!=option['chosen']:
                raise ValueError('Chosen command mismatch')
            option.update(view)
        h.update(access)
    return trial


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [annotated(s,i,case) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
    approach = read(ROOT/'approach.json')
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
        row['error'] = [[round(t[k],3) for k in ('rotation_before_deg','rotation_after_deg','xy_after_mm')]
                        for t in trial['windows'][0]['steps']] if trial['windows'] else []
    payload = dict(shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const stage76 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,76)
    else:
        archive(root=ROOT,version=76,checker=score_report,info=GUIDE,package='stage_lab')
        (WEB/'stage-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v76-'+name))
