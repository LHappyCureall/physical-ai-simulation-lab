"""V128 paired films. Rebuild the descent decisions from recorded measurements."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from budget_render import render
from continual_render import FPS,HZ,digest
from descent_lab import robot
from descent_lab.score_protocol import alternatives,validate_selection
from lateral_render import cross_track
from pose_lab.audit import read

MODES = robot.BLOCKS['paired'][2]
ORDER = ('gain','loss','retry')
PAIR_RULE = ('Select a unique joint pass by the requested policy. Prefer a changed first command '
             'after the descent review, then a rejected prior choice, then the largest endpoint '
             'change. Resolve ties by case number, then family.')
RETRY_RULE = ('Exclude the gain and loss. Prefer a withdrawal followed by a different push, then '
              'any withdrawal, then the largest predicted probability of reaching 45 degrees '
              'among the shortlists with a visual check. Resolve ties by case number, then family.')


def validate_clock(z,log):
    t = z['ticks']
    u = z['actions']
    phase = z['phase']
    end = len(phase)
    if (int(z['hz'])!=HZ or t.shape!=(len(u)+1,) or t[0]!=0 or t[-1]>end
            or z['q'].shape!=(end+1,9) or z['tcp'].shape!=(end+1,3)
            or z['state'].shape!=(end+1,3,13) or not np.all(np.diff(t)>0)
            or not 1<=len(u)<=5 or len(log['plans'])!=len(u)+(log['status']=='planner stop')):
        raise ValueError('Unexpected source clock or shape')
    for key in ('state','q','tcp','actions','goal'):
        if not np.isfinite(z[key]).all():
            raise ValueError('Nonfinite '+key)
    np.testing.assert_array_equal(t,log['ticks'])
    np.testing.assert_array_equal(u,log['actions'])
    checks = []
    for k,plan in enumerate(log['plans']):
        a = t[k]
        b = t[k+1] if k<len(u) else end
        checked = plan.get('descent128',{}).get('checks',[])
        for f in checked:
            j = f['tick']
            if j!=a+200 or not a<j<b or phase[j-1]!=1:
                raise ValueError('Unmatched descent observation')
            checks.append(j)
            if f['retreat']:
                if b<j+228 or np.any(phase[j:j+228]!=0):
                    raise ValueError('Unexpected motion during withdrawal')
                a = j+228
        if k<len(u):
            np.testing.assert_array_equal(plan['commands'][0],u[k])
            moving = np.flatnonzero(phase[t[k]:b]==2)+t[k]
            if not len(moving) or moving[0]!=a+252 or not np.all(np.diff(moving)==1):
                raise ValueError('Mismatched forward motion')
        elif plan['commands'] or b!=a or np.any(phase[t[k]:b]==2):
            raise ValueError('A canceled approach cannot include a push')
    np.testing.assert_array_equal(checks,z['pre_ticks'])
    return end


def load(stem):
    log = read(stem.with_suffix('.json'))
    with np.load(stem.with_suffix('.npz'),allow_pickle=False) as archive:
        z = {key:archive[key] for key in ('state','ticks','actions','goal','initial','hz',
                                         'q','tcp','phase','pre_ticks')}
    end = validate_clock(z,log)
    xy = z['state'][:,:,:2].astype(float)
    miss = 1000.*np.linalg.norm(xy[:,0]-z['goal'],axis=1)
    drift = 1000.*np.linalg.norm(xy[:,1:]-xy[:1,1:],axis=2).max(1)
    return dict(z,log=log,end=end,miss=miss,peak=np.maximum.accumulate(drift))


def review(plan,k,mode):
    h = plan['horizon']
    pool = h['finalists']
    d = plan.get('descent128')
    rows = [dict(body=f['body'],first=f['commands'][0],feasible=f['feasible'],cost_m=f['cost_m'],
                 prior_m=h['tandem']['rows'][i]['total_m'] if d and f['feasible'] else None,
                 learn_m=f.get('learn128',{}).get('fee_m',0.)) for i,f in enumerate(pool)]
    record = dict(review=rows,selected_index=h['selected'],queue_length=len(plan['commands']),
                  verified=len(pool),allowed=sum(f['feasible'] for f in pool),descent128=d)
    record['alternatives'] = alternatives(record)
    validate_selection(record,mode)
    if h['selected'] is not None:
        chosen = pool[h['selected']]
        if not chosen['feasible'] or chosen['commands']!=plan['commands']:
            raise ValueError('Dispatch differs from verified queue')
    if not d or not d['checks']:
        return None
    prior,selected = d['prior'],d['selected']
    risk = d['rows'][prior]
    before = rows[prior]['first']
    mm = 0.
    if selected is not None:
        diff = np.subtract(rows[selected]['first'][:4],before[:4]).reshape(2,2)
        mm = float(1000.*np.linalg.norm(diff,axis=1).max())
    retreat = any(f['retreat'] for f in d['checks'])
    candidates = [r for r in d['rows'] if r]
    return dict(push=k+1,retreat=retreat,replaced=retreat and selected is not None,
                blocked=risk['blocked'],endpoint_mm=mm,
                top_tip=max(r['p45'] for r in candidates),prior=prior,selected=selected,
                proposed=d['proposed'],checked_tick=d['checks'][0]['tick'],
                last_check=d['checks'][-1]['tick'],count=len(candidates),
                swept_out=sum(r['sweep_block'] for r in candidates),
                tip_out=sum(r['tip_block'] for r in candidates),
                alternatives=record['alternatives'])


def pair(root,split,i):
    folder = root/'paired'/split
    rows = {m:load(folder/f'{m}-{i:03d}') for m in MODES}
    a,b = rows.values()
    for name in ('goal','initial'):
        np.testing.assert_array_equal(a[name],b[name])
    if a['log']['properties']!=b['log']['properties']:
        raise ValueError('Different body properties')
    meta = dict(split=split,case=i,changes=[],side=[],reviews=[])
    for m,row in rows.items():
        log = row['log']
        if (log['mode'],log['case'],log['split'])!=(m,i,split):
            raise ValueError('Unexpected trial identity')
        final,peak = float(row['miss'][-1]),float(row['peak'][-1])
        hit = np.flatnonzero(row['peak']>20.)
        meta[m] = dict(success=final<=10. and peak<=20.,end_tick=row['end'],
                       status=log['status'],first_breach=int(hit[0]) if len(hit) else None,
                       pushes=len(row['actions']),peak_mm=peak,final_mm=final,
                       abort_ticks=row['end']-int(row['ticks'][-1]))
        for k,p in enumerate(log['plans'][1:],1):
            if 'horizon' in p:
                event = review(p,k,m)
                if event:
                    meta['reviews'].append(event)
    return rows,meta


def rank(event,direction):
    if direction=='retry':
        return (event['replaced'],event['retreat'],event['top_tip'])
    return (event['endpoint_mm']>1.e-6,event['blocked'],event['endpoint_mm'])


def focus(meta,direction):
    return max(meta['reviews'],key=lambda r:rank(r,direction))


def pick(study,direction):
    if direction not in ORDER:
        raise ValueError('Choose gain, loss or retry')
    allowed = [m for m in study if m['reviews']]
    if direction=='retry':
        used = []
        if len(study)>1:
            for key in ORDER[:2]:
                if any(m['full']['success']==(key=='gain') and m['v124']['success']==(key=='loss')
                       for m in allowed):
                    used.append(pick(study,key)[0])
        allowed = [m for m in allowed if m not in used]
    else:
        allowed = [m for m in allowed if m['full']['success']==(direction=='gain')
                   and m['v124']['success']==(direction=='loss')]
    if not allowed:
        raise ValueError('No qualifying comparison')
    return max(allowed,key=lambda m:rank(focus(m,direction),direction)),len(allowed)


def sample_ticks(row):
    """Base grid at 30 Hz. A 4x slower interval uses every other physics state."""
    lo,hi = row['slow_ticks']
    ticks = {t for t in range(0,row['end'],HZ//FPS) if t<lo or hi<t}
    ticks.update(range(lo,min(hi,row['end'])+1,2))
    ticks.update(t for t in row.get('review_ticks',()) if t<=row['end'])
    return sorted(ticks|{row['end']})


def annotate(root,rows,meta):
    split,i = meta['split'],meta['case']
    folder = root/'paired'/split
    manifest = read(folder/'manifest.json')
    paths = [folder/f'{m}-{i:03d}.{ext}' for m in MODES for ext in ('npz','json')]
    paths.append(folder/'manifest.json')
    meta['sources'] = {f.relative_to(root).as_posix():digest(f) for f in paths}
    for key in ('basegen','control','second','seed','world','model','frozen','lift',
                'reach_model','tip','value','early','regress','learned','sweep'):
        path = getattr(robot,{'reach_model':'REACH','learned':'LEARN'}.get(key,key.upper()))
        stamp = key+'_sha256'
        meta[stamp] = digest(path)
        if meta[stamp]!=manifest[stamp]:
            raise ValueError('Different checkpoint for '+key)
    _,splits,generate = robot.protocol('paired')
    state,goal,props = generate(split)[i]
    full = rows['full']
    np.testing.assert_allclose(full['initial'],state,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(full['goal'],goal,atol=1.e-7,rtol=0.)
    for col,name in enumerate(('masses_kg','friction')):
        np.testing.assert_allclose(full['log']['properties'][name],props[:,col],atol=1.e-7,rtol=0.)
    meta.update(version='V128',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
                friction=splits[split][2],offsets_m=[p.tolist() for p in robot.arm_layout(split)])
    for mode,row in rows.items():
        row['slow_ticks'] = meta['slow_ticks']
        row['review_ticks'] = [meta['event'][k] for k in ('checked_tick','last_check')]
        row['lateral'],row['normal'] = cross_track(row)
        axis = row['normal'][[1,0]]*np.array([1.,-1.])
        row['longitudinal'] = 1000.*((row['goal']-row['state'][:,0,:2].astype(float))@axis)
        np.testing.assert_allclose(np.hypot(row['lateral'],row['longitudinal']),row['miss'],atol=1.e-8)
        data = meta[mode]
        data['stages'] = []
        plans = row['log']['plans']
        for k,p in enumerate(plans):
            tick = int(row['ticks'][k])
            end = int(row['ticks'][k+1]) if k<len(row['actions']) else row['end']
            if end<=tick:
                continue
            d = p.get('descent128')
            stage = dict(push=k+1,tick=tick,end=end,planning_ms=p['planning_ms'],
                         issued=k<len(row['actions']),body=p['horizon']['body'] if k else 0)
            if d:
                pool = p['horizon']['finalists']
                ids = {d['prior'],*(f['index'] for f in d['checks'])}
                stage.update(checks=d['checks'],prior=d['prior'],proposed=d['proposed'],selected=d['selected'],
                             offers=[dict(index=j,command=pool[j]['commands'][0],body=pool[j]['body'],
                                          **d['rows'][j]) for j in sorted(ids)])
                for j in sorted(ids):
                    if j!=d['prior']:
                        meta['changes'].append(dict(push=k+1,original=pool[d['prior']]['commands'][0],
                                                    executed=pool[j]['commands'][0]))
            data['stages'].append(stage)
    with np.load(folder/f'full-{i:03d}.npz',allow_pickle=False) as z:
        for key in ('pre_rgb','pre_depth','pre_pose'):
            full[key] = z[key]
            if len(full[key])!=len(full['pre_ticks']):
                raise ValueError('Missing hover image')


def select(root,direction,split=None,case=None):
    families = robot.FAMILIES
    n = robot.BLOCKS['paired'][1]
    named = case is not None
    if named!=(split is not None) or (named and (not 0<=case<n or split not in families)):
        raise ValueError('Choose both split and case, or neither')
    for s in families:
        folder = root/'paired'/s
        if (folder/'complete.txt').read_text().strip()!='OK' or (folder/'failed.txt').exists():
            raise ValueError('Selection requires all paired trials')
    queue = [(case,split)] if named else [(i,s) for i in range(n) for s in families]
    study = [pair(root,s,i)[1] for i,s in queue]
    choice,count = pick(study,direction)
    rows,meta = pair(root,choice['split'],choice['case'])
    if meta!=choice:
        raise ValueError('Changed trial during selection')
    event = focus(meta,direction)
    tick = event['checked_tick']
    # Anchor the denser clock to the exact recorded hover observation.
    slow = [tick-40,tick+88]
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=meta['v124']['success']!=meta['full']['success'],
                rule='Named matched example' if named else RETRY_RULE if direction=='retry' else PAIR_RULE,
                priority=list(rank(event,direction)),focus=event['push'],event=event,slow_ticks=slow)
    annotate(root,rows,meta)
    return rows,meta


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--direction',choices=ORDER,required=True)
    cli.add_argument('--case',type=int,help='Explicit case ID, requires --split')
    cli.add_argument('--split',choices=('low','high','west','east'))
    target = cli.add_mutually_exclusive_group(required=True)
    target.add_argument('--select',action='store_true')
    target.add_argument('--out',type=Path)
    args = cli.parse_args()
    rows,meta = select(args.root,args.direction,args.split,args.case)
    print(json.dumps(meta, indent=2, allow_nan=False), flush=True)
    if args.select:
        return 0
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    sys.argv = sys.argv[:1]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True,multi_gpu=False,width=512,height=288,
                            renderer='RayTracedLighting',anti_aliasing=0,extra_args=[
                                '--/exts/isaacsim.physics.newton/auto_switch_on_startup=false',
                                '--/exts/isaacsim.core.simulation_manager/default_engine=physx',
                                '--/app/asyncRendering=false','--/app/hydraEngine/waitIdle=true',
                                '--/app/updateOrder/checkForHydraRenderComplete=1000']))
    status = 1
    try:
        render(out,rows,meta,study=robot,sample_ticks=sample_ticks)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__=='__main__':
    sys.exit(main())
