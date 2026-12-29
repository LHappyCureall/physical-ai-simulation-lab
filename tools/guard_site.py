"""Project the audited V124 traces onto the interactive study page."""
import json
import shutil

from pose_lab.audit import read
from tools.relay_site import trace,stats
from guard_lab import robot
from guard_lab.score_protocol import verify_cases

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
ARMS = ('v120','full')
FILMS = (*robot.FAMILIES,'action','regression','retry','tip')


def identity(row):
    return row['split'],row['case']


def pack(root,case,track):
    split,i = identity(case)
    folder = root/'paired'/split
    arms = [trace(folder,m,i,case[m]) for m in ARMS]
    if identity(case)!=identity(track):
        raise ValueError('Release and layout IDs differ')
    plans = read(folder/f'full-{i:03d}.json')['plans']
    import numpy as np
    with np.load(folder/f'full-{i:03d}.npz',allow_pickle=False) as replay:
        case_goal = replay['goal'].tolist()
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
        final = h['finalists'][chosen] if chosen is not None else None
        joint = [f for f in first['finalists'] if len(f['commands'])==2 and f['feasible']]
        queued = final['commands'][1] if final and len(final['commands'])>1 else None
        issued = plans[k]['commands'][0] if len(plans)>k and plans[k]['commands'] else None
        guard = None
        if k in (2,3) and final:
            a = s['guard124']
            def alternative(control):
                i = a[control]['index']
                item = h['finalists'][i]
                command = item['commands'][0]
                if not item['feasible'] or s['review'][i]['first']!=command:
                    raise ValueError('Wrong alternative')
                return dict(command=command,changed=a[control]['command'],body=item['body'])
            guard = dict(**final['early124'],without=alternative('without'),actor=alternative('regression'),
                         faster=a['faster'])
        data[k] = dict(guard=guard,terminal=first['terminal120'],finish=final['finish120'] if final else None,
                       first=final['commands'][0] if final else None,queues=len(joint),queued=queued,issued=issued,
                       planned_mm=1000*sum((a-b)**2 for a,b in zip(final['path'][-1][0][:2],case_goal))**.5 if final else None,
                       **{key:q[key] for key in ('active','reach','offered','kept','selected')},
                       checked=len(rows),allowed=sum(f['feasible'] for f in rows),
                       selected_index=chosen,warning=h.get('warning'),retry='rescue' in h,
                       count=len(first['finalists']),retained=h['vector']['retained'])
    for j,m in enumerate(ARMS):
        if arms[j]['ok']!=track[m]['ok']:
            raise ValueError('Conflicting outcome')
        arms[j]['timeline'] = track[m]['steps']
    return dict(split=split,case=i,arms=arms,search=data)


def check_layout(row):
    """Require one curve per executed push and one forecast per post-probe command."""
    for a in row['arms']:
        if len(a['moves'])!=len(a['timeline']):
            raise ValueError('Missing stroke')
        for k,m in enumerate(a['timeline'],1):
            if m['push']!=k or len(m['curve'])!=m['end']-m['start']+1:
                raise ValueError('Non-contiguous push or lift samples')
    n = len(row['arms'][1]['moves'])
    if sorted(row['timing'])!=list(range(2,n+1)) or len(row['errors'])!=n-1:
        raise ValueError('Incomplete prediction series')
    for k,m in row['timing'].items():
        if row['search'][k]['finish'] is None:
            raise ValueError('Missing cost for executed command')
        if len(m['profile_valid'])!=9 or not m['profile_valid'][4]:
            raise ValueError('Missing angular peak')
        for key in ('angular','angular_measured'):
            a = m[key]
            if len(a)!=9 or any(len(t)!=4 or any(len(v)!=3 for v in t) for t in a):
                raise ValueError('Expected nine XYZ samples for each body and orbital momentum')
    fourth = row['search'].get(4)
    if fourth and fourth['queued'] is not None:
        if fourth['issued']!=row['search'].get(5,{}).get('first') or (fourth['issued'] is None)!=(n==4):
            raise ValueError('Fifth command differs from the one independently selected')


def tipping(row,focus,root=ROOT):
    """Show the entire most tilted contact, including vertical approach before pushing."""
    import numpy as np
    from guard_lab.release import tilt
    path = root/'paired'/row['split']/f"full-{row['case']:03d}.npz"
    step = row['arms'][1]['timeline'][focus-1]
    body = int(np.argmax(step['tilt_deg']))+1
    with np.load(path,allow_pickle=False) as z:
        lo,hi = map(int,z['ticks'][focus-1:focus+1])
        x = z['state'][:,body].astype(float)
        phase = z['phase'][lo:hi]
    angle = tilt(x[lo:hi+1,3:7])
    drift = 1000*np.linalg.norm(x[lo:hi+1,:2]-x[0,:2],axis=1)
    if abs(angle.max()-max(step['tilt_deg']))>1.e-5 or angle.max()<45.:
        raise ValueError('Wrong inclination event')
    first = int(np.flatnonzero(angle>=45.)[0])
    return dict(name=row['split'].capitalize()+f" {row['case']:03d}",push=focus,body=body,start=lo,
                angle=angle.round(4).tolist(),drift=drift.round(5).tolist(),
                first=first,limit=step['queue_bound_mm'],missing=body in step['missing'],
                crossed=int(np.flatnonzero(drift>20.)[0]) if drift.max()>20. else None,
                phase=phase.tolist())


def export():
    study = read(ROOT/'scores/paired.json')
    controls = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(controls,'ablate')
    forecast = read(ROOT/'rollout.json')['paired']['full']
    release = read(ROOT/'release.json')
    restarts = read(ROOT/'checkpoints/audit.json')['rows']
    if len(restarts)!=40 or len({(r['split'],r['source']) for r in restarts})!=40 or not all(
            r['eligible'] and r['push']==r['prefix']+1 for r in restarts):
        raise ValueError('Wrong checkpoint roster')
    roster = read(ROOT/'learning/training.json')['branches']['roster']
    samples = {identity(a):a for a in roster}
    if len(samples)!=len(restarts):
        raise ValueError('Training branch count differs')
    for row in restarts:
        label = samples[identity(row)]
        if row['source']!=label['source'] or row['push']!=label['push']:
            raise ValueError('Training labels out of order')
        row['returns'] = {key:label[key] for key in ('stay','swap')}
    funnel = {}
    for s in (*robot.FAMILIES,'all'):
        rows = [q['full'] for q in study['cases'] if s=='all' or s==q['split']]
        fourth = [(r,p) for r in rows for p in r['searches'] if p['stroke']==3]
        paired = [(r,p) for r,p in fourth if p['queue_length']==2]
        funnel[s] = dict(reached=len(fourth),issued=sum(bool(p['queue_length']) for r,p in fourth),
                         queued=len(paired),continued=sum(len(r['strokes'])==5 for r,p in paired),
                         passed=sum(r['success'] for r,p in paired))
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
        r['timing'] = {s['push']:{k:s[k] for k in ('profile_valid','error_deg',
                       'angular','angular_measured','tilt','tilt_measured','tilt_prob')}
                       for s in m['steps']}
        check_layout(r)
        layouts.append(r)
    if refresh['layouts']!=forecast['all']['4']['windows']:
        raise ValueError('Different forecast populations')
    for r in refresh['rows']:
        case = layouts[r['index']]
        if identity(case)!=identity(r):
            raise ValueError('Wrong refresh alignment')
        case['restart'] = r['forecasts_deg']
    picks = {s:next(i for i,r in enumerate(layouts) if r['split']==s) for s in robot.FAMILIES}
    focus = {}
    for key in ('action','regression','retry','tip'):
        sel = read(ROOT/(key+'-pair.json'))['selection']
        focus[key] = sel['focus']
        picks[key] = next(j for j,r in enumerate(layouts) if identity(r)==identity(sel))
    tiles = {s:[(1000*v).round(4).tolist() for v in robot.arm_layout(s)] for s in robot.FAMILIES}
    return dict(tip=tipping(layouts[picks['tip']],focus['tip']),focus=focus,restarts=restarts,funnel=funnel,layouts=layouts,films=picks,tiles=tiles,primary=stats(study,ARMS),
                paired=study['paired']['v120_vs_full']['success'],
                exact=study['paired']['v120_vs_full']['exact_mcnemar_p'],
                refresh=refresh['by_start'],release=release['summary'],
                controls=stats(controls,robot.BLOCKS['ablate'][2]),
                gate=read(ROOT/'promotion.json'),spin=forecast['reference']['all']['4'])


def write(target,payload):
    target.write_text('const guard124 = '+json.dumps(payload,separators=(',',':'),allow_nan=False)+'\n',
                      encoding='utf8',newline='\n')


def main():
    from guard_lab.score_report import archive
    payload = export()
    archive(ROOT,REPO/'examples/v124-review.zip')
    write(WEB/'guard-data.js',payload)
    for key in FILMS:
        for ext in ('.png','.mp4'):
            name = key+'-pair'+ext
            shutil.copyfile(ROOT/name,WEB/('v124-'+name))


if __name__=='__main__':
    main()
