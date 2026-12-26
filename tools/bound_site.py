"""Export measured V84 choices, contact limits and four-step forecasts."""
from argparse import ArgumentParser
import json
import shutil

from stage_lab.approach import diagnose
from tools.drive_site import annotated as assemble

from bound_lab import robot,score_report
from tools.fork_site import branches
from bound_lab.score_protocol import roster,verify_cases,winners,changes
from tools.budget_site import archive,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V84 paired Franka review

Run `python v84-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes, timing and four-step means. The branch and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/BOUND_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def annotated(split,index,case):
    trial = assemble(split,index,case,root=ROOT,winner=winners,compare=changes)
    trial['approach'] = diagnose(ROOT/'paired'/split,index,'full',case['full'])
    return trial


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [annotated(s,i,case) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
    crossings = read(ROOT/'crossing.json')['cases']
    for row,event in zip(layouts,crossings,strict=True):
        if (row['split'],row['index']) != (event['split'],event['case']):
            raise ValueError('Crossing record out of order')
        row['crossing'] = next((r for r in event['full'] if r['crossed']),None)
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
    interventions = read(ROOT/'contrast/results.json')['cases']
    interventions.sort(key=lambda r:r['prior'])
    for row in interventions:
        row['layout'] = index[row['split'],row['case']]
        if row['prior']=='v78' and 'v78' not in layouts[row['layout']]['forecasts'][str(row['push'])]['changes']:
            raise ValueError('Unmatched change of world model')
    for row in sweep:
        s,i = row['split'],row['case']
        row.update(layout=index[s,i], predicted=row.pop('predictions'))
    if len({x['layout'] for x in sweep})!=12 or any(len(x['trials'])!=4 for x in sweep):
        raise ValueError('Missing travel tests')
    payload = dict(sweep=sweep, interventions=interventions,
                   branches=branches(ROOT,robot.v80,16,fifth_key="fifth_executed"),
                   shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const bound84 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,84)
    else:
        archive(root=ROOT,version=84,checker=score_report,info=GUIDE,package='bound_lab')
        (WEB/'bound-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v84-'+name))
