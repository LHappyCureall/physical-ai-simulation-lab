"""Export measured V72 checkpoints, fourth-push alternatives and terminal forecasts."""
from argparse import ArgumentParser
import json
import shutil

import numpy as np

from cycle_lab import robot,score_report
from tools.fork_site import branches,layout
from fork_lab import robot as previous
from cycle_lab.score_protocol import finish,roster,verify_cases
from tools.budget_site import archive,observed,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V72 paired Franka review

Run `python v72-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes, timing and four-step means. The contact and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/CYCLE_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [layout(s,i,case,ROOT) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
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
    payload = dict(branches=branches(ROOT,previous,16),shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const cycle72 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,72)
    else:
        archive(root=ROOT,version=72,checker=score_report,info=GUIDE,package='cycle_lab')
        (WEB/'cycle-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v72-'+name))
