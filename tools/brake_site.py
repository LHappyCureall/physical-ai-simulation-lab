"""V144 gallery of measured stroke dynamics, paired decisions and RGB-D exposures."""
import json
import shutil

import numpy as np

from brake_lab import robot
from brake_lab.score_protocol import verify_cases
from pose_lab.audit import read
from tools.focus_site import cameras
from tools.relay_site import trace,stats

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
FILMS = ('action','regression','peak',*robot.FAMILIES)


STAGES = ('approach','push','lift','settle')


def trajectory(x,phase,ticks,k,score,decision):
    """Preserve exact time boundaries and peaks despite thinning display samples."""
    a,b = map(int,ticks[k:k+2])
    code = phase[a:b]
    push = np.flatnonzero(code==2)
    lift = np.flatnonzero((code==3)&(np.arange(len(code))>push[-1]))
    cuts = [0,int(push[0]),int(lift[0]),int(lift[-1])+1,b-a]
    if any(i>=j for i,j in zip(cuts,cuts[1:])):
        raise ValueError('Nonmonotonic stroke clock')
    d = np.linalg.norm(x[a:b+1,1:]-x[0,1:],axis=2).max(axis=1)
    samples = [int(push[0])+(len(push)*i+2)//3 for i in (1,2,3)]+cuts[3:]
    np.testing.assert_allclose(x[a+np.array(samples)],score['centers_mm'],rtol=0.,atol=1.e-6)
    peaks = [i+int(d[i:j+1].argmax()) for i,j in zip(cuts,cuts[1:])]
    actual = [score['phase_actual'][s] for s in STAGES]
    np.testing.assert_allclose(d[peaks],actual,rtol=0.,atol=1.e-6)
    steps = np.unique([*range(0,len(d),4),*peaks,*cuts,*samples])
    f = decision['phase']
    predicted = [f[s+'_mm'] for s in STAGES]
    if max(predicted)!=f['peak_mm']:
        raise ValueError('Inconsistent predicted peak')
    return dict(tick=a,push=k+1,cuts=cuts,samples=samples,
                curve=np.column_stack([steps,d[steps].round(4)]).tolist(),
                origin=x[a].round(3).tolist(),observed=x[a+np.array(samples)].round(3).tolist(),
                predicted=np.asarray(f['xy_mm']).round(3).tolist(),actual=actual,forecast=predicted,
                prob=f['breach'],raw=f['breach_raw'],spread=f['spread_mm'],risk=decision['risk_m']*1000.,
                rl=decision['rl_m']*1000.,future=decision['rl']['prob'],event=score['phase_event'],
                reversal=decision['reverse_prob'],visual=decision['visual_gain'])


def strokes(z,case):
    x = 1000.*z['state'][:,:,:2].astype(float)
    times,phase = z['ticks'],z['phase']
    result = []
    for trial in case['searches']:
        k = trial['stroke']
        d = trial.get('descent128')
        if not d or d['selected'] is None:
            continue
        i = d['selected']
        t = trajectory(x,phase,times,k,case['strokes'][k],d['rows'][i])
        ticks = [f for f in case['servo'] if f['stroke']==k]
        events = case['events'][k]
        measurements = []
        for f,e in zip(ticks,events,strict=True):
            if f['tick']!=int(times[k])+t['cuts'][1]+e['tick'] or abs(e['trim_mm']-f['trim_mm'])>1.e-5:
                raise ValueError('Wrong feedback clock or command')
            measurements.append(dict(e,recorded=f['physical_mm']))
        rec = case['recovery']
        t.update(alarms=measurements,next_call=rec[k+1] if k+1<len(rec) else None,
                 cvar=d['rows'][i]['rl']['cvar'],high=d['rows'][i]['high_prob'],
                 depth=trial['depth'],body=trial['body'],
                 risk_change=d['proposed']!=trial['without_risk'],rl_change=d['proposed']!=trial['without_rl'])
        result.append(t)
    if len(result)!=len(case['strokes'])-1:
        raise ValueError('Missing issued contact')
    return result


def record(src,case,forecasts,images):
    split,i = case['split'],case['case']
    arms = [trace(src,m,i,case[m]) for m in robot.PAIR]
    if arms[0]['poses'][:2]!=arms[1]['poses'][:2]:
        raise ValueError('Unequal initial state or probe')
    current = case['full']
    with np.load(src/f'full-{i:03d}.npz',allow_pickle=False) as z:
        trajectories = strokes(z,current)
        views = cameras(z,current['preflight'],images)
        controls = []
        actions = z['actions']
        for f,t,delta in zip(current['servo'],z['servo_ticks'],z['servo_delta'],strict=True):
            if f['tick']!=t:
                raise ValueError('Feedback clock mismatch')
            cmd = actions[f['stroke']]
            u = cmd[2:4]-cmd[:2]
            u = u/max(np.linalg.norm(u),1.e-9)
            controls.append(dict(f,along=float(1000.*(u@delta)),
                                 left=float(1000.*np.array([-u[1],u[0]])@delta)))
    if (split,i)!=(forecasts['split'],forecasts['case']):
        raise ValueError('Wrong forecast population')
    steps = forecasts['windows'][0]['steps'] if forecasts['windows'] else []
    if len(steps)+1!=len(current['strokes']):
        raise ValueError('Missing open-loop forecast')
    keys = ('rotation_reference_deg','rotation_after_deg','tail_prob','tail_reference_prob','radius_deg')
    search = {}
    for s in current['searches']:
        offers = s['offers134']
        search[s['stroke']+1] = dict(allowed=s['allowed'],verified=s['verified'],issued=s['issued'],
                                    body=s['body'],depth=s['depth'],tested=s['evaluated'],added=len(offers),
                                    reviewed=sum(t['verified'] for t in offers),
                                    taken=any(t['issued'] for t in offers))
    return dict(split=split,case=i,arms=arms,traces=trajectories,views=views,feedback=controls,probe=current['probe'],
                search=search,errors=[{k:e[k] for k in keys} for e in steps])


def forks():
    """A common horizontal scale for all continuations of V140 failure starts."""
    data = read(ROOT/'branches/audit.json')
    if data['triples']!=20:
        raise ValueError('Incomplete failure groups')
    out = []
    for case in data['rows']:
        f = case['split']
        src = ROOT.parent/'phase'/'paired'/f/f"full-{case['source']:03d}.npz"
        with np.load(src,allow_pickle=False) as z:
            origin = z['state'][0,1:,:2].astype(float)
        tests = []
        for m in ('center','short','brake'):
            path = ROOT/'branches'/f/f"{m}-{case['case']:03d}.npz"
            with np.load(path,allow_pickle=False) as z:
                x = z['state'][:,:,:2].astype(float)
                miss = np.linalg.norm(x[:,0]-z['goal'],axis=1)*1000.
                drift = np.linalg.norm(x[:,1:]-origin,axis=2).max(1)*1000.
                ticks = z['ticks'].tolist()
            end = case[m]
            np.testing.assert_allclose([miss[-1],max(drift.max(),case['prefix_peak_mm'])],
                                       [end['miss_mm'],end['peak_mm']],atol=1.e-7,rtol=0.)
            samples = np.unique([*range(0,len(x),8),*ticks,len(x)-1,int(drift.argmax())])
            curve = np.column_stack((samples,miss[samples],drift[samples])).round(4).tolist()
            tests.append(dict(end,curve=curve,times=ticks))
        out.append(dict(split=f,case=case['source'],index=case['case'],tests=tests))
    return out


def export():
    study = read(ROOT/'scores/paired.json')
    control = read(ROOT/'scores/ablate.json')
    verify_cases(study,'paired')
    verify_cases(control,'ablate')
    fore = read(ROOT/'rollout.json')['paired']['full']
    images,layouts = {s:[] for s in robot.FAMILIES},[]
    for c,w in zip(study['cases'],fore['cases'],strict=True):
        layouts.append(record(ROOT/'paired'/c['split'],c,w,images[c['split']]))
    n = sum(map(len,images.values()))
    current = study['focus']['by_mode']['full']
    if n!=current['preflight']['frames'] or current['preflight']['refreshed']!=sum(
            side is not None for frames in images.values() for top,side in frames):
        raise ValueError('Camera totals differ from the score')
    films = {s:dict(i=next(i for i,r in enumerate(layouts) if r['split']==s),push=2)
             for s in robot.FAMILIES}
    for key in FILMS[:3]:
        m = read(ROOT/(key+'-pair.json'))['selection']
        j = next(i for i,r in enumerate(layouts) if (r['split'],r['case'])==(m['split'],m['case']))
        event = next(f for f in layouts[j]['views'] if f['tick']==m['event']['checked_tick'])
        if event['gained']!=m['event']['gained'] or event['stroke']+1!=m['focus']:
            raise ValueError('Movie observation differs from the independent replay')
        films[key] = dict(i=j,push=m['focus'])
    shapes = {s:[(1000*a).round(3).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    risk = read(ROOT/'uncertainty.json')['paired']['full']
    payload = dict(forks=forks(),braking=study['brake']['by_mode']['full'],layouts=layouts,films=films,tiles=shapes,primary=stats(study,robot.PAIR),
                   paired=study['paired']['v140_vs_full'],gate=read(ROOT/'promotion.json'),
                   phase=study['phase']['by_mode']['full'],
                   refresh=risk['refresh'],focus=study['focus'],risk={g:risk[g] for g in ('all','repeat')},
                   controls=stats(control,robot.CONTROLS))
    all_traces = [q for r in layouts for q in r['traces']]
    if len(all_traces)!=payload['phase']['selected']:
        raise ValueError('Forecast coverage differs from score')
    if sum(max(t['actual'])>20. for t in all_traces)!=payload['phase']['observed']:
        raise ValueError('Drift breaches disagree')
    return payload,images


def write(name,assignment,data):
    body = json.dumps(data,separators=(',',':'),allow_nan=False)
    (WEB/f'brake-{name}.js').write_text(assignment+' = '+body+'\n',encoding='utf8',newline='\n')


def main():
    from brake_lab.score_report import archive
    study,images = export()
    archive(ROOT,REPO/'examples/v144-review.zip')
    write('data','const brake144',study)
    for split,frames in images.items():
        write(split,'window.brakeFrames.'+split,frames)
    for f in FILMS:
        for ext in ('mp4','png'):
            name = f'{f}-pair.{ext}'
            shutil.copyfile(ROOT/name,WEB/('v144-'+name))
    print(len(study['layouts']),'layouts,',sum(map(len,images.values())),'preflight checks')


if __name__=='__main__':
    main()
