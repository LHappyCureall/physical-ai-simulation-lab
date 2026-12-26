"""Build the V100 interactive benchmark from audited Franka traces."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import trace,stats
from tandem_lab import robot
from tandem_lab.score_protocol import changes,verify_cases,actual_return

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v46','full')


def record(case,windows,block="paired"):
    split,i = case['split'],case['case']
    src = ROOT/block/split
    arms = [trace(src,m,i,case[m]) for m in ARMS]
    row = case['full']
    plans = read(src/f'full-{i:03d}.json')['plans']
    searches = {}
    for search in row['searches']:
        k = search['stroke']+1
        chosen = search['selected_index']
        if chosen is None:
            continue
        h = plans[k-1]['horizon']
        if chosen!=h['selected']:
            raise ValueError('Wrong decision')
        available = []
        for j,f in enumerate(search['review']):
            if not f['feasible']:
                continue
            r = h['tandem']['rows'][j]
            available.append(dict(id=j,body=f['body'],side=f['side'],forecast=r['forecast'],
                                  costs={key:v*1000 for key,v in f['costs'].items()}))
        searches[k] = dict(selected=chosen,prior=search['prior_index'],pool=available,
                           fees=search['fees'],
                           changed=[name for name,v in changes(search).items() if v['command']])
    error = [[a['rotation_reference_deg'],a['rotation_after_deg'],a['radius_deg'],a['tail_prob']]
             for a in windows[0]['steps']] if windows else []
    outcomes = [int(row['success']),row['abs_longitudinal_mm'],row['abs_transverse_mm'],
                row['peak_mm'],actual_return(row)] if 2 in searches else None
    return dict(split=split,case=i,arms=arms,plans=searches,actual=outcomes,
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
    training = read(ROOT/'explore/results.json')
    policy = read(ROOT/'policy.json')
    return dict(layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                joint={m:study[m]['joint'] for m in ARMS},
                paired=study['paired']['v46_vs_full']['success'],
                forks=restarts['cases'],audit=restarts['summary'],training=training['cases'],
                learning=training['summary'],updates=policy['changes']['seed']['commands'],
                gradients=policy['changes']['control']['commands'],uncertainty=forecast['uncertainty'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const tandem100 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from tandem_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v100-review.zip')
    write(WEB/'tandem-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v100-'+name))


if __name__=='__main__':
    main()
