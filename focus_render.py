"""V132 paired films with a common probe and simultaneous camera observations."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from budget_render import render
from continual_render import FPS,HZ,digest
from descent_render import load, review, sample_ticks
from focus_lab import robot, view
from unified_lab.arm_score import _scan
from lateral_render import cross_track
from pose_lab.audit import read

MODES = robot.BLOCKS['paired'][2]
ORDER = ('gain','loss','vision')
PAIR_RULE = ('Require a unique joint pass and a V132 approach. Prefer the largest difference '
             'in executed contact endpoints at the same push number, then the most poses recovered. '
             'Resolve ties by case number, then family.')
VISION_RULE = ('Exclude the gain and loss. Choose the first check of a push that recovered '
               'the most poses. Prefer a recovered target, then the earlier push. '
               'Resolve ties by case number, then family.')


def exposure(top,visible):
    visible = np.asarray(visible,dtype=bool)
    if top.shape!=(3,) or visible.shape!=(3,) or np.any(top & ~visible):
        raise ValueError('The secondary view cannot displace a primary observation')
    return dict(gained=int(visible.sum()-top.sum()),target=bool(visible[0] and not top[0]),
                primary=int(top.sum()),top_visible=top.tolist(),visible=visible.tolist())


def inspect(folder,i,meta):
    """Rank examples from the primary RGB-D images and decisions, without a score table."""
    if not meta['reviews']:
        return
    scan = _scan(folder/'scan.npz',read(folder/'manifest.json')['scan_sha256'])
    with np.load(folder/f'full-{i:03d}.npz',allow_pickle=False) as z:
        tick,c,d,poses = (z[k] for k in ('pre_ticks','pre_rgb','pre_depth','pre_pose'))
        for e in meta['reviews']:
            j = list(tick).index(e['checked_tick'])
            top = view.valid(view.estimate(c[j],d[j],*scan,tabletop=True))
            if (not top.all())!=(tick[j] in z['aux_ticks']):
                raise ValueError('Inconsistent view choice')
            e.update(exposure(top,view.valid(poses[j])))


def pair(root,split,i):
    folder = root/'paired'/split
    rows = {m:load(folder/f'{m}-{i:03d}') for m in MODES}
    a,b = rows.values()
    for name in ('goal','initial'):
        np.testing.assert_array_equal(a[name],b[name])
    if a['log']['properties']!=b['log']['properties']:
        raise ValueError('Different body properties')
    t = int(a['ticks'][1])
    if t!=b['ticks'][1]:
        raise ValueError('Unaligned first push')
    for key in ('state','q','tcp'):
        np.testing.assert_array_equal(a[key][:t+1],b[key][:t+1])
    np.testing.assert_array_equal(a['actions'][0],b['actions'][0])
    meta = dict(probe_tick=t,split=split,case=i,changes=[],side=[],reviews=[])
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
            if m=='full' and 'horizon' in p:
                event = review(p,k,m)
                if event:
                    mm = 0.
                    if k<min(len(r['actions']) for r in (a,b)):
                        diff = np.subtract(a['actions'][k,:4],b['actions'][k,:4]).reshape(2,2)
                        mm = float(1000.*np.linalg.norm(diff,axis=1).max())
                    event['difference_mm'] = mm
                    meta['reviews'].append(event)
    inspect(folder,i,meta)
    return rows,meta


def rank(event,direction):
    if direction=='vision':
        return (event['gained'],event['target'],-event['push'])
    return (event['difference_mm'],event['gained'])


def focus(meta,direction):
    return max(meta['reviews'],key=lambda r:rank(r,direction))


def pick(study,direction):
    if direction not in ORDER:
        raise ValueError('Choose gain, loss or vision')
    allowed = [m for m in study if m['reviews']]
    if direction=='vision':
        used = []
        if len(study)>1:
            for key in ORDER[:2]:
                if any(m['full']['success']==(key=='gain') and m['v128']['success']==(key=='loss')
                       for m in allowed):
                    used.append(pick(study,key)[0])
        allowed = [m for m in allowed if m not in used and focus(m,direction)['gained']]
    else:
        allowed = [m for m in allowed if m['full']['success']==(direction=='gain')
                   and m['v128']['success']==(direction=='loss')]
    if not allowed:
        raise ValueError('No qualifying comparison')
    return max(allowed,key=lambda m:rank(focus(m,direction),direction)),len(allowed)


def annotate(root,rows,meta):
    split,i = meta['split'],meta['case']
    folder = root/'paired'/split
    manifest = read(folder/'manifest.json')
    paths = [folder/f'{m}-{i:03d}.{ext}' for m in MODES for ext in ('npz','json')]
    paths.extend([folder/'manifest.json', folder/'scan.npz'])
    meta['sources'] = {f.relative_to(root).as_posix():digest(f) for f in paths}
    for key in ('basegen','control','second','seed','world','model','frozen','lift',
                'reach_model','tip','value','early','regress','learned','sweep','tail','learn130'):
        path = getattr(robot,{'reach_model':'REACH','learned':'LEARN','learn130':'ACTOR'}.get(key,key.upper()))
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
    meta.update(version='V132',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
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
                    if mode=='full' and j!=d['prior']:
                        meta['changes'].append(dict(push=k+1,original=pool[d['prior']]['commands'][0],
                                                    executed=pool[j]['commands'][0]))
            data['stages'].append(stage)
        with np.load(folder/f'{mode}-{i:03d}.npz',allow_pickle=False) as z:
            for key in ('pre_rgb','pre_depth','pre_pose'):
                row[key] = z[key]
                if len(row[key])!=len(row['pre_ticks']):
                    raise ValueError('Missing hover image')
            aux = dict(zip(map(int,z['aux_ticks']),z['aux_rgb'],strict=True))
            row['aux'] = {int(t):aux[t] for t in row['pre_ticks'] if t in aux}
            if mode=='full' and meta['event']['gained'] and meta['event']['checked_tick'] not in row['aux']:
                raise ValueError('Missing oblique exposure')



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
                unique_pass=meta['v128']['success']!=meta['full']['success'],
                rule='Named matched example' if named else VISION_RULE if direction=='vision' else PAIR_RULE,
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
