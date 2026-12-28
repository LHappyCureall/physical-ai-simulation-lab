"""Project the audited V116 traces onto the interactive study page."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import trace,stats
from reserve_lab import robot
from reserve_lab.score_protocol import verify_cases

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v112','full')
FILMS = (*robot.FAMILIES,'action','regression','retry')


def identity(row):
    return row['split'],row['case']


def pack(root,case,track):
    split,i = identity(case)
    folder = root/'paired'/split
    arms = [trace(folder,m,i,case[m]) for m in ARMS]
    if identity(case)!=identity(track):
        raise ValueError('Release and layout IDs differ')
    plans = read(folder/f'full-{i:03d}.json')['plans']
    data = {}
    for s in case['full']['searches']:
        k = s['stroke']+1
        h = plans[k-1]['horizon']
        chosen = h['selected']
        if chosen!=s['selected_index']:
            raise ValueError('Wrong command')
        q = h['reserve']
        first = h['rescue']['primary'] if 'rescue' in h else h
        rows = [f for f in first['finalists'] if f['early']]
        data[k] = dict(**{key:q[key] for key in ('active','reach','offered','kept','selected')},
                       checked=len(rows),allowed=sum(f['feasible'] for f in rows),
                       selected_index=chosen,warning=h.get('warning'),retry='rescue' in h,
                       count=len(first['finalists']),retained=h['vector']['retained'])
    for j,m in enumerate(ARMS):
        if arms[j]['ok']!=track[m]['ok']:
            raise ValueError('Conflicting outcome')
        arms[j]['timeline'] = track[m]['steps']
    return dict(split=split,case=i,arms=arms,search=data)


def export():
    study = read(ROOT/'scores/paired.json')
    controls = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(controls,'ablate')
    forecast = read(ROOT/'rollout.json')['paired']['full']
    release = read(ROOT/'release.json')
    reach = read(ROOT/'reach.json')['summary']['full']
    funnel = {s:reach['by_family'][s]['all']['funnel'] for s in robot.FAMILIES}
    funnel['all'] = reach['all']['funnel']
    if (funnel['all']['triggered']!=study['full']['early']['calls']
            or funnel['all']['issued']!=study['full']['early']['issued']):
        raise ValueError('Different reachability cohorts')
    angular = read(ROOT/'uncertainty.json')
    refresh = angular['refresh']
    layouts = []
    for i,(row,q,m,track) in enumerate(zip(study['cases'],forecast['cases'],angular['timing']['rows'],
                                           release['cases'],strict=True)):
        if identity(row)!=identity(q) or identity(row)!=identity(m) or i!=m['index']:
            raise ValueError('Forecast misalignment')
        r = pack(ROOT,row,track)
        r['errors'] = [[a['rotation_reference_deg'],a['rotation_after_deg'],a['radius_deg']]
                       for a in q['windows'][0]['steps']] if q['windows'] else []
        r['timing'] = {s['push']:{k:s[k] for k in ('profile','profile_measured','profile_valid',
                       'mode_profile','mode_prob','mode_peak','peak','peak_measured','error_deg',
                       'mode_error_deg','predicted_mode','measured_mode','radius_deg','tail_prob')}
                       for s in m['steps']}
        if len(r['timing'])!=max(0,len(r['arms'][1]['moves'])-1):
            raise ValueError('Incomplete one-step estimates')
        layouts.append(r)
    if refresh['layouts']!=forecast['all']['4']['windows']:
        raise ValueError('Different forecast populations')
    for r in refresh['rows']:
        case = layouts[r['index']]
        if identity(case)!=identity(r):
            raise ValueError('Wrong refresh alignment')
        case['restart'] = r['forecasts_deg']
    picks = {s:next(i for i,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    for key in ('action','regression','retry'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        picks[key] = next(j for j,r in enumerate(layouts) if identity(r)==identity(sel))
    tiles = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    return dict(funnel=funnel,layouts=layouts,films=picks,tiles=tiles,primary=stats(study,ARMS),
                paired=study['paired']['v112_vs_full']['success'],early=study['full']['early'],
                refresh=refresh['by_start'],release=release['summary'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['all']['4'])


def write(target,payload):
    target.write_text('const reserve116 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from reserve_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v116-review.zip')
    write(WEB/'reserve-data.js',payload)
    for key in FILMS:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v116-'+name))


if __name__=='__main__':
    main()
