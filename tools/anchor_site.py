"""Build the V108 interactive benchmark from audited Franka traces."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import stats
from tools.vector_site import record
from anchor_lab import robot
from anchor_lab.score_protocol import verify_cases

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v46','full')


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
        layouts.append(record(row,q['windows'],root=ROOT,fields=('fallback','support','cutoff','cautious')))
    picks = {s:next(i for i,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for key in ('action','regression'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        picks[key] = next(j for j,r in enumerate(layouts) if
                          (r['split'],r['case'])==(sel['split'],sel['case']))
    shapes = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    restarts = read(ROOT/'forks/results.json')
    effects = read(ROOT/'forks/effects.json')
    for case,r in zip(effects['cases'],restarts['cases'],strict=True):
        if (case['split'],case['case'])!=(r['split'],r['case']):
            raise ValueError('Incorrect restart order')
        r['active'] = case['active']
    training = read(ROOT/'explore/results.json')
    policy = read(ROOT/'policy.json')
    shadow = read(ROOT/'shadow.json')
    recovered = {(r['split'],r['case']):r for r in shadow['cases']}
    for case in layouts:
        batch = (case['plans'].get(2) or {}).get('batch',case['unissued'].get(2))
        if batch is None:
            continue
        trial = recovered.pop((case['split'],case['case']))
        if batch['fallback']!=trial['fallback'] or batch['support']!=trial['probability']:
            raise ValueError('Mismatched second search')
        case['open'] = {k:trial[k] for k in ('supported','selected','changed')}
    if recovered:
        raise ValueError('Unmapped second search')
    angular = read(ROOT/'uncertainty.json')
    refresh = angular['refresh']
    if refresh['layouts']!=forecast['all']['4']['windows']:
        raise ValueError('Different forecast populations')
    for r in refresh['rows']:
        case = layouts[r['index']]
        if (r['split'],r['case'])!=(case['split'],case['case']):
            raise ValueError('Wrong refresh alignment')
        case['restart'] = r['forecasts_deg']
    for i,(r,t) in enumerate(zip(layouts,angular['timing']['rows'],strict=True)):
        if (r['split'],r['case'],i)!=(t['split'],t['case'],t['index']):
            raise ValueError('Incorrect contact timing alignment')
        r['timing'] = t['steps']
    return dict(shadow=shadow['summary'],contrasts=effects['all'],triggered=effects['triggered'],refresh=refresh['by_start'],
                layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                joint={m:study[m]['joint'] for m in ARMS},
                paired=study['paired']['v46_vs_full']['success'],
                forks=restarts['cases'],audit=restarts['summary'],training=training['cases'],
                learning=training['summary'],policy=policy['summary'],screen=study['full']['screening']['all'],
                uncertainty=forecast['uncertainty'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const anchor108 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from anchor_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v108-review.zip')
    write(WEB/'anchor-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v108-'+name))


if __name__=='__main__':
    main()
