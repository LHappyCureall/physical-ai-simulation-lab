"""Build the V112 interactive benchmark from audited Franka traces."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import stats
from tools.vector_site import record
from rescue_lab import robot
from rescue_lab.score_protocol import verify_cases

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
    for key in ('action','regression','retry'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        picks[key] = next(j for j,r in enumerate(layouts) if
                          (r['split'],r['case'])==(sel['split'],sel['case']))
    shapes = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    restarts = read(ROOT/'restarts/results.json')
    training = read(ROOT/'explore/results.json')
    policy = read(ROOT/'policy.json')
    recovery = read(ROOT/'recovery.json')
    seen = {(r['split'],r['case']):r for r in policy['cases']}
    for case,tracked in zip(layouts,recovery['cases'],strict=True):
        key = case['split'],case['case']
        if key!=(tracked['split'],tracked['case']):
            raise ValueError('Misaligned recovery record')
        case['traces'] = {q['push']:q for q in tracked['calls']}
        batch = (case['plans'].get(2) or {}).get('batch',case['unissued'].get(2))
        if batch is not None:
            trial = seen.pop(key)
            if batch['fallback']!=trial['fallback'] or batch['support']!=trial['support']:
                raise ValueError('Different feasibility screen')
            case['supported'] = trial['feasible']
    if seen:
        raise ValueError('Missing screen')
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
    return dict(recovery=recovery['summary'],refresh=refresh['by_start'],
                layouts=layouts,films=picks,tiles=shapes,primary=stats(study,ARMS),
                joint={m:study[m]['joint'] for m in ARMS},
                paired=study['paired']['v46_vs_full']['success'],
                forks=restarts['cases'],audit=restarts['summary'],training=training['cases'],
                learning=training['summary'],policy=policy['summary'],screen=study['full']['screening']['all'],
                uncertainty=forecast['uncertainty'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const rescue112 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from rescue_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v112-review.zip')
    write(WEB/'rescue-data.js',payload)
    for key in payload['films']:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v112-'+name))


if __name__=='__main__':
    main()
