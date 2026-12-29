"""V136 gallery of physical interventions, paired decisions and RGB-D exposures."""
import json
import shutil

import numpy as np

from pivot_lab import branches,robot
from pivot_lab.score_protocol import verify_cases
from pose_lab.audit import read
from tools.focus_site import cameras
from tools.relay_site import trace,stats

ROOT = robot.ROOT
REPO = ROOT.parents[1]
WEB = REPO/'web'
FILMS = ('action','regression','branch',*robot.FAMILIES)


def path_samples(state,ticks,goal,origin,metrics,prefix_peak):
    """Display at 30 Hz with exact push boundaries and cumulative 240 Hz drift."""
    if ticks[0]!=0 or ticks[-1]!=len(state)-1 or np.any(np.diff(ticks)<=0):
        raise ValueError('Invalid stroke boundaries')
    t = np.union1d(np.arange(0,len(state),8),ticks)
    rel = (state[:,0,:2].astype(float)-goal)*1000.
    drift = np.linalg.norm(state[:,1:,:2].astype(float)-origin,axis=-1).max(axis=1)*1000.
    peak = np.maximum.accumulate(np.maximum(drift,prefix_peak))
    miss = np.linalg.norm(rel,axis=1)
    if not np.allclose([miss[-1],peak[-1]],[metrics['miss_mm'],metrics['peak_mm']],rtol=0.,atol=1.e-6):
        raise ValueError('Motion differs from branch score')
    return dict(stop=list(map(int,ticks[1:])),ok=metrics['success'],
                path=[[int(i),*row] for i,row in zip(t,np.c_[rel[t],miss[t],peak[t]].round(3).tolist(),strict=True)])


def checkpoints():
    audit = read(ROOT/'branches/audit.json')
    slopes = read(ROOT/'lateral/fit.json')['rows']
    film = read(ROOT/'branch-pair.json')['selection']['audit']
    output = []
    for r,g in zip(audit['rows'],slopes,strict=True):
        if any(r[k]!=g[k] for k in ('split','source','case')) or not r['eligible']:
            raise ValueError('Incomplete or mismatched checkpoint')
        family,name = r['split'],r['source']
        z = branches.source(family,name)[0]
        origin = z['state'][0,1:,:2].astype(float)
        entry = dict(split=family,case=name,prefix=r['prefix_peak_mm'],gain=g['sensitivity'],
                     estimate=g['prediction'],withheld=g['holdout'],film=r==film,tracks=[])
        for mode in ('right','center','left'):
            path = ROOT/'branches'/family/f"{mode}-{r['case']:03d}.npz"
            with np.load(path,allow_pickle=False) as f:
                np.testing.assert_array_equal(f['goal'],z['goal'])
                entry['tracks'].append(path_samples(f['state'],f['ticks'],f['goal'],origin,r[mode],entry['prefix']))
        output.append(entry)
    if len(output)!=24 or sum(x['film'] for x in output)!=1:
        raise ValueError('Incomplete branch gallery')
    return output


def record(src,case,forecasts,images):
    split,i = case['split'],case['case']
    arms = [trace(src,m,i,case[m]) for m in robot.PAIR]
    if arms[0]['poses'][:2]!=arms[1]['poses'][:2]:
        raise ValueError('Unequal initial state or probe')
    current = case['full']
    with np.load(src/f'full-{i:03d}.npz',allow_pickle=False) as z:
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
                                    body=s['body'],tested=s['evaluated'],added=len(offers),
                                    reviewed=sum(t['verified'] for t in offers),
                                    taken=any(t['issued'] for t in offers))
    return dict(split=split,case=i,arms=arms,views=views,feedback=controls,probe=current['probe'],
                search=search,errors=[{k:e[k] for k in keys} for e in steps])


def dispatches():
    """Match each learned command to its own third-stroke drift, including lift."""
    events = []
    for r in read(ROOT/'effects.json')['rows']:
        t = r['third']
        issued = [a for a in t.get('offers',[]) if a['issued']] if t else []
        if not issued:
            continue
        a, = issued
        key = ROOT/'paired'/r['split']/f"full-{r['case']:03d}"
        log = read(key.with_suffix('.json'))
        horizon = log['plans'][2]['horizon']
        finalist = horizon['finalists'][horizon['selected']]
        if len(finalist['commands'])!=1:
            raise ValueError('Queue is longer than one stroke')
        np.testing.assert_allclose(finalist['commands'][0],a['command'],rtol=0.,atol=1.e-8)
        with np.load(key.with_suffix('.npz'),allow_pickle=False) as z:
            np.testing.assert_allclose(z['actions'][2],a['command'],rtol=0.,atol=1.e-7)
            start,stop = map(int,z['ticks'][2:4])
            x = z['state'][:stop+1,1:,:2].astype(float)
            d = np.linalg.norm(x-x[0],axis=-1).max(axis=1)*1000.
            phase = z['phase'][start:stop]
            bad = np.flatnonzero(d>20.)
            events.append(dict(split=r['split'],case=r['case'],left=a['left_mm'],
                               plan=finalist['peak_mm'],prior=d[:start+1].max(),start=start,
                               peak=d.max(),tick=int(d.argmax()),breach=int(bad[0]) if bad.size else None,
                               push=start+int(np.flatnonzero(phase==2)[0]),
                               lift=start+int(np.flatnonzero(phase==3)[0]),curve=d[start:].round(4).tolist()))
    return events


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
    for key in FILMS[:2]:
        m = read(ROOT/(key+'-pair.json'))['selection']
        j = next(i for i,r in enumerate(layouts) if (r['split'],r['case'])==(m['split'],m['case']))
        event = next(f for f in layouts[j]['views'] if f['tick']==m['event']['checked_tick'])
        if event['gained']!=m['event']['gained'] or event['stroke']+1!=m['focus']:
            raise ValueError('Movie observation differs from the independent replay')
        films[key] = dict(i=j,push=m['focus'])
    shapes = {s:[(1000*a).round(3).tolist() for a in robot.arm_layout(s)] for s in robot.FAMILIES}
    risk = read(ROOT/'uncertainty.json')['paired']['full']
    payload = dict(layouts=layouts,films=films,tiles=shapes,primary=stats(study,robot.PAIR),
                   paired=study['paired']['v132_vs_full'],gate=read(ROOT/'promotion.json'),
                   forks=checkpoints(),dispatch=dispatches(),actor=study['pivot']['by_mode']['full'],
                   refresh=risk['refresh'],focus=study['focus'],risk={g:risk[g] for g in ('all','repeat')},
                   controls=stats(control,robot.CONTROLS))
    issued = {(r['split'],r['case']) for r in layouts if r['search'].get(3,{}).get('taken')}
    if (issued!={(r['split'],r['case']) for r in payload['dispatch']} or
            len(issued)!=payload['actor']['issued']):
        raise ValueError('Action audit and score disagree')
    return payload,images


def write(name,assignment,data):
    body = json.dumps(data,separators=(',',':'),allow_nan=False)
    (WEB/f'pivot-{name}.js').write_text(assignment+' = '+body+'\n',encoding='utf8',newline='\n')


def main():
    from pivot_lab.score_report import archive
    study,images = export()
    archive(ROOT,REPO/'examples/v136-review.zip')
    write('data','const pivot136',study)
    for split,frames in images.items():
        write(split,'window.pivotFrames.'+split,frames)
    for f in FILMS:
        for ext in ('mp4','png'):
            name = f'{f}-pair.{ext}'
            shutil.copyfile(ROOT/name,WEB/('v136-'+name))
    print(len(study['layouts']),'layouts,',sum(map(len,images.values())),'preflight checks')


if __name__=='__main__':
    main()
