"""Build the V104 interactive benchmark from audited Franka traces."""
import json
import shutil

import numpy as np

from pose_lab.audit import read
from tools.relay_site import trace,stats
from vector_lab import robot
from vector_lab.score_protocol import changes,verify_cases
from tandem_lab.score_protocol import actual_return

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v46','full')


def record(case,windows,block="paired",*,root=ROOT,fields=()):
    split,i = case['split'],case['case']
    src = root/block/split
    arms = [trace(src,m,i,case[m]) for m in ARMS]
    row = case['full']
    plans = read(src/f'full-{i:03d}.json')['plans']
    with np.load(src/f'full-{i:03d}.npz',allow_pickle=False) as z:
        goal = z['goal']
    def ray(u):
        return (1000.*(np.asarray(u[:4]).reshape(2,2)-goal)).round(2).tolist()
    searches,unissued = {},{}
    for search in row['searches']:
        k = search['stroke']+1
        chosen = search['selected_index']
        h = plans[k-1]['horizon']
        if chosen!=h['selected']:
            raise ValueError('Wrong decision')
        v = h['vector']
        proposals = [dict(ray=ray(a['command']),kept=a['kept'],body=a['body']) for a in v['proposals']]
        batch = {j:v[j] for j in ('candidates','cap','hypotheses','retained','device','uncertain','selected')}
        batch.update({key:v[key] for key in fields})
        batch.update(proposals=proposals,issued=ray(plans[k-1]['commands'][0]) if chosen is not None else [])
        if chosen is None:
            unissued[k] = batch
            continue
        available = []
        for j,f in enumerate(search['review']):
            if not f['feasible']:
                continue
            r = h['tandem']['rows'][j]
            available.append(dict(id=j,body=f['body'],side=f['side'],generated=f['generated'],forecast=r['forecast'],
                                  costs={key:v*1000 for key,v in f['costs'].items()}))
        searches[k] = dict(batch=batch,selected=chosen,prior=search['prior_index'],pool=available,
                           fees=search['fees'],
                           changed=[name for name,v in changes(search).items() if v['command']])
    error = [[a['rotation_reference_deg'],a['rotation_after_deg'],a['radius_deg'],a['tail_prob']]
             for a in windows[0]['steps']] if windows else []
    outcomes = [int(row['success']),row['abs_longitudinal_mm'],row['abs_transverse_mm'],
                row['peak_mm'],actual_return(row)] if 2 in searches else None
    return dict(split=split,case=i,arms=arms,unissued=unissued,plans=searches,actual=outcomes,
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
    for r in restarts['cases']:
        schedule = read(ROOT/'forks'/r['split']/'schedule.json')
        r['contrast'] = next(t['generation_contrast'] for t in schedule['cases'] if t['case']==r['case'])
        r['generated'] = layouts[next(i for i,t in enumerate(layouts) if
            (t['split'],t['case'])==(r['split'],r['case']))]['plans'][2]['batch']['selected']
    training = read(ROOT/'explore/results.json')
    policy = read(ROOT/'policy.json')
    angular = read(ROOT/'uncertainty.json')
    refresh = angular['refresh']
    if refresh['layouts']!=forecast['all']['4']['windows']:
        raise ValueError('Different forecast populations')
    for r in refresh['rows']:
        case = layouts[r['index']]
        if (r['split'],r['case'])!=(case['split'],case['case']):
            raise ValueError('Wrong refresh alignment')
        case['restart'] = r['forecasts_deg']
    best = angular['momentum']['all'][3]['alternatives']['best_discrete']['first']
    contrasts = read(ROOT/'branch_policy.json')['summary']['contrasts']
    return dict(contrasts=contrasts,refresh=refresh['by_start'],oracle=best,layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                joint={m:study[m]['joint'] for m in ARMS},
                paired=study['paired']['v46_vs_full']['success'],
                forks=restarts['cases'],audit=restarts['summary'],training=training['cases'],
                learning=training['summary'],policy=policy['summary'],screen=study['full']['screening']['all'],
                uncertainty=forecast['uncertainty'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const vector104 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from vector_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v104-review.zip')
    write(WEB/'vector-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v104-'+name))


if __name__=='__main__':
    main()
