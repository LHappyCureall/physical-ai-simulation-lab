"""Export measured V88 choices, contact limits and four-step forecasts."""
from argparse import ArgumentParser
import json
import shutil

from stage_lab.approach import diagnose
from tools.drive_site import annotated as assemble

from recovery_lab import robot,score_report
from tools.fork_site import branches
from recovery_lab.score_protocol import roster,verify_cases,winners,changes
from tools.budget_site import archive,read,studio,WEB

ROOT = robot.ROOT
GUIDE = """# V88 paired Franka review

Run `python v88-review.zip` using standard Python 3.10 or newer.
Add `--csv results.csv` to write the 108 primary rows to a new file.
Extract the archive and open inspect.html to review individual examples.
The review covers 216 primary and 60 ablation executions. It checks the
reported outcomes, timing and four-step means. The branch and RGB-D
decision audits require a full checkout.
See the [method](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/RECOVERY_RESULTS.md)
and [reuse terms](https://github.com/LHappyCureall/physical-ai-simulation-lab/blob/main/docs/REUSE.md).
"""


def annotated(split,index,case):
    trial = assemble(split,index,case,root=ROOT,winner=winners,compare=changes)
    trial['approach'] = diagnose(ROOT/'paired'/split,index,'full',case['full'])
    row = case['full']
    trial['crossing'] = row['crossing']
    plans = read(ROOT/'paired'/split/f'full-{index:03d}.json')['plans']
    trial['second'] = row['second_probability']
    trial['stop'] = row['status']=='planner stop' and len(row['strokes'])<5 and not row['success'] and row['peak_mm']<=20.
    trial['stopPush'] = len(row['strokes'])+1
    if trial['crossing']:
        push = trial['crossing']['push']
        plan = plans[push-1]
        h = plan.get('horizon')
        forecast = None if not h else max(v[0] for v in h['finalists'][h['selected']]['raw_peaks_mm'])
        trial['crossing'].update(forecast_mm=forecast,
                                 peak_mm=trial['arms'][1]['mm'][push][1])
    for k,plan in enumerate(plans,1):
        h = plan.get('horizon')
        if h is None:
            continue
        view = trial['forecasts'][str(k)]
        view.update(safe=h['safe_rays'],recovery=h['recovery_rays'])
        for option,f in zip(view['options'],[f for f in h['finalists'] if f['feasible']],strict=True):
            option.update(hazard=f['hazard'],riskCharge=f['safety_cost_m']*1000.,
                          recoveryCharge=f['recovery_cost_m']*1000.,
                          reserved=f['commands'][0] in h['safe_proposals']+h['recovery_proposals'])
    return trial


def export():
    study = read(ROOT/'scores/paired.json')
    verify_cases(study,'paired')
    layouts = [annotated(s,i,case) for (s,i),case in zip(roster('paired'),study['cases'],strict=True)]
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
    promotion = read(ROOT/'promotion.json')
    impact = read(ROOT/'risk/impact_test.json')
    predicted = {(r['split'],r['case']):r for r in impact['cases'] if r['arm']=='full'}
    for entry in layouts:
        contact = predicted.pop((entry['split'],entry['index']),None)
        if (entry['second'] is None)!=(contact is None):
            raise ValueError('Impact prediction missing or attached to an unexecuted action')
        entry['impact'] = contact
    if predicted:
        raise ValueError('Unmatched contact prediction')
    retry = read(ROOT/'retry/results.json')
    for r in retry.pop('cases'):
        entry = next(x for x in layouts if (x['split'],x['index'])==(r['split'],r['case']))
        if 'retry' in entry or r['push']!=entry['stopPush']:
            raise ValueError('Retry did not match a recorded stop')
        entry['retry'] = r
    resumed = read(ROOT/'resume/results.json')
    for r in resumed['cases']:
        entry = next(x for x in layouts if (x['split'],x['index'])==(r['split'],r['case']))
        if not entry['retry']['executed'] or entry['retry']['push']!=r['push']:
            raise ValueError('Unexpected continuation')
        entry['resume'] = r
    retry['continued_passes'] = resumed['successes']
    payload = dict(promotion=promotion,retry=retry,impact=impact['metrics']['full'], outcome=study['full']['outcomes'],
                   breaches=study['full']['second_push'],rotation=results['all']['4'],
                   branches=branches(ROOT,robot.v84,13,fifth_key=None),
                   shapes=shapes,layouts=layouts,stats=stats,movies=movies)
    return 'const recovery88 = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+'\n'


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--studio',action='store_true')
    if cli.parse_args().studio:
        studio(ROOT,88)
    else:
        archive(root=ROOT,version=88,checker=score_report,info=GUIDE,package='recovery_lab')
        (WEB/'recovery-data.js').write_text(export(),encoding='utf8',newline='\n')
        for film in (*robot.FAMILIES,'action','regression'):
            for suffix in ('.mp4','.png'):
                name = film+'-pair'+suffix
                shutil.copyfile(ROOT/name,WEB/('v88-'+name))
