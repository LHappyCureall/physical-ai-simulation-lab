"""Publish the V96 explorer using validated per-push evidence and frozen films."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import trace,stats
from lateral_lab import robot
from lateral_lab.score_protocol import changes,verify_cases

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v46','full')


def record(case,windows,block='paired'):
    s,i = case['split'],case['case']
    src = ROOT/block/s
    arms = [trace(src,m,i,case[m]) for m in ARMS]
    row = case['full']
    searches = {}
    for search in row['searches']:
        k = search['stroke']+1
        chosen = search['selected_index']
        if chosen is None:
            continue
        available = []
        for j,f in enumerate(search['review']):
            if not f['feasible']:
                continue
            available.append(dict(id=j,body=f['body'],command=f['first'],side=f['side'],
                                  costs={key:v*1000 for key,v in f['costs'].items()}))
        searches[k] = dict(selected=chosen,prior=search['prior_index'],pool=available,
                           side_count=search['side_proposed'],fees=search['fees'],
                           nominal=search.get('nominal_mm'),
                           changed=[k for k,v in changes(search).items() if v['command']])
    error = [[a['rotation_reference_deg'],a['rotation_after_deg'],a['radius_deg'],a['tail_prob']] for a in
             windows[0]['steps']] if windows else []
    return dict(split=s,case=i,arms=arms,plans=searches,
                errors=error,cross=row['crossing'])


def export():
    study = read(ROOT/'scores/paired.json')
    controls = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(controls,'ablate')
    forecast = read(ROOT/'rollout.json')['paired']['full']
    layouts = []
    for row,q in zip(study['cases'],forecast['cases'],strict=True):
        if (row['split'],row['case'])!=(q['split'],q['case']):
            raise ValueError('Forecast misalignment')
        layouts.append(record(row,q['windows']))
    picks = {s:next(i for i,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for key in ('action','regression'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        picks[key] = next(j for j,r in enumerate(layouts) if
                          (r['split'],r['case'])==(sel['split'],sel['case']))
    shapes = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    restarts = read(ROOT/'forks/results.json')
    updates = read(ROOT/'policy.json')['changes']
    return dict(layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                offset=[study[m]['mean_abs_transverse_mm'] for m in ARMS],
                direction=study['full']['lateral'],
                paired=study['paired']['v46_vs_full']['success'],
                forks=restarts['cases'],swaps=restarts['policy_swaps'],
                by_source=restarts['by_source'],uncertainty=forecast['uncertainty'],
                updates=updates['seed']['commands'],gradients=updates['control']['commands'],
                contrasts=restarts['control_swaps'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const lateral96 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from lateral_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v96-review.zip')
    write(WEB/'lateral-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v96-'+name))


if __name__=='__main__':
    main()
