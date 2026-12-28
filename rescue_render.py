"""Select measured V112 outcomes and verify the winner risk and each recovery stroke."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import numpy as np

from budget_render import render
from continual_render import FPS,HZ,MODES,digest
from pose_lab.audit import read
from stage_render import contacts
from tandem_render import pair as measured_pair,ranking
from rescue_lab import robot
from rescue_lab.score_protocol import validate_record,_risk


RULE = ('Choose cases where only the requested controller passes. Prefer an executed recovery '
        'stroke after primary rejection, then an expanded search from winner-only angular feedback, '
        'then any risk reserve, an executed learned stroke and a changed second command. '
        'Break ties by case number and family.')
RETRY_RULE = ('Among layouts with an executed recovery, choose the largest immediate decrease '
              'in target distance over a recovery stroke. Break ties by case number and family.')


def summarize(pool):
    return [dict(body=f['body'],first=f['commands'][0],generated=f['generated'],
                 feasible=f['feasible'],peak_mm=f['peak_mm']) for f in pool]


def rescue(h):
    retry = h.get('rescue')
    if not retry:
        return None
    first = retry['primary']
    if first['selected'] is not None:
        raise ValueError('Recovery started despite a primary selection')
    proof = dict(review=summarize(first['finalists']),solver=first['solver'])
    return dict(primary=proof,proposed=retry['proposed'],retained=retry['retained'],
                success=retry['success'])


def source(plan,k):
    """Audit warning provenance, recovery status and the command actually issued."""
    h = plan['horizon']
    v,pool,j = h['vector'],h['finalists'],h['selected']
    _,_,fees = ranking(plan)
    fees['generated'] = pool[j]['generated']
    retry = rescue(h)
    validate_record(dict(deployed='full',stroke=k,stage=h['stage'],vector=v,angular=h['warning'],
                         selected_index=j,review=summarize(pool),queue_length=len(plan['commands']),
                         allowed=sum(f['feasible'] for f in pool),rescue=retry,fees=fees),'full')
    if retry:
        return 'rescued'
    if v['selected']:
        return 'selected'
    if any(q['generated'] and q['feasible'] for q in pool):
        return 'alternative'
    if v['kept']:
        return 'kept'
    return 'discarded' if v['generated'] else 'none'


def pair(root,split,i):
    rows,meta = measured_pair(root,split,i)
    meta.update(generation='no_second',reserve=[],recovered=[],winner_reserve=[],progress_mm=[])
    full = rows['full']
    previous = {}
    for k in range(1,len(full['actions'])):
        plan = full['log']['plans'][k]
        origin = source(plan,k)
        h = plan['horizon']
        if h['vector']['cautious']!=_risk(previous):
            raise ValueError('Unexpected risk reserve')
        if h['vector']['cautious']:
            meta['reserve'].append(k+1)
            if previous['angular']['source']!='ranked':
                meta['winner_reserve'].append(k+1)
        if origin=='rescued':
            meta['recovered'].append(k+1)
            a,b = full['ticks'][k:k+2]
            meta['progress_mm'].append(float(full['miss'][a]-full['miss'][b]))
        if k==1:
            meta['generation'] = origin
        previous = dict(angular=h['warning'])
    return rows,meta


def priority(meta):
    return (16*int(not meta['recovered'])+8*int(not meta['winner_reserve'])+
            4*int(not meta['reserve'])+2*int(meta['generation']!='selected')+
            int(not any(c['push']==2 for c in meta['changes'])))


def pick(study,direction):
    if direction=='retry':
        eligible = [m for m in study if m['recovered']]
        if not eligible:
            raise ValueError('No executed recovery')
        return max(eligible,key=lambda m:max(m['progress_mm'])),len(eligible)
    if direction not in ('gain','loss'):
        raise ValueError('Choose gain, loss or retry')
    eligible = [m for m in study if m['full']['success']==(direction=='gain')
                and m['v46']['success']==(direction=='loss')]
    if not eligible:
        raise ValueError('No measured outcome satisfies the selection rule')
    return min(eligible,key=priority),len(eligible)


def annotate(root,rows,meta):
    split,i = meta['split'],meta['case']
    folder = root/'paired'/split
    manifest = read(folder/'manifest.json')
    paths = [folder/f'{m}-{i:03d}.{ext}' for m in MODES for ext in ('npz','json')]
    meta['sources'] = {f.relative_to(root).as_posix():digest(f) for f in paths}
    for key in ('basegen','control','second','seed','world','model','frozen'):
        path = getattr(robot,key.upper())
        stamp = key+'_sha256'
        meta[stamp] = digest(path)
        if meta[stamp]!=manifest[stamp]:
            raise ValueError('Different checkpoint for '+key)
    _,splits,generate = robot.protocol('paired')
    state,goal,properties = generate(split)[i]
    full = rows['full']
    np.testing.assert_allclose(full['initial'],state,atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(full['goal'],goal,atol=1.e-7,rtol=0.)
    for col,name in enumerate(('masses_kg','friction')):
        np.testing.assert_allclose(full['log']['properties'][name],properties[:,col],atol=1.e-7,rtol=0.)
    meta.update(version='V112',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
                friction=splits[split][2],offsets_m=[p.tolist() for p in robot.arm_layout(split)])
    for mode,row in rows.items():
        data = meta[mode]
        log = row['log']
        hit = np.flatnonzero(row['peak']>20.)
        data.update(first_breach=int(hit[0]) if len(hit) else None,status=log['status'],
                    reason=log['plans'][-1].get('reason'),stages=[])
        for k,info in enumerate(contacts(root,meta,mode,row)):
            p = log['plans'][k]
            h = p.get('horizon',{})
            a,b = row['ticks'][k:k+2]
            hand = float(sum(info['hand_Ns_by_body']))
            np.testing.assert_allclose(hand,log['hand_impulse_Ns'][k],atol=1.e-8,rtol=0.)
            info.update(push=k+1,tick=int(a),body=h.get('body',0),route=h.get('route','probe'),
                        lateral_start_mm=float(row['lateral'][a]),lateral_end_mm=float(row['lateral'][b]),
                        longitudinal_start_mm=float(row['longitudinal'][a]),
                        longitudinal_end_mm=float(row['longitudinal'][b]),
                        miss_after_mm=float(row['miss'][b]),peak_after_mm=float(row['peak'][b]),
                        hand_impulse_Ns=hand,planning_ms=p['planning_ms'])
            if k:
                f = h['finalists'][h['selected']]
                np.testing.assert_array_equal(f['commands'][0],row['actions'][k])
                info['forecast_mm'] = float(1000.*np.linalg.norm(np.asarray(f['path'][0][0][:2])-goal))
                info['forecast_peak_mm'] = float(f['peak_mm'])
                if mode=='full':
                    _,chosen,fees = ranking(p)
                    info.update(side=fees['side'],scores=fees,generated=chosen['generated'],vector=h['vector'],
                                warning=h['warning'],rescue=rescue(h),requested_hz=p['requested_hz'],
                                prior=h['lateral']['prior'],intermediate=h['tandem']['prior'],
                                selected=h['selected'],verified=len(h['finalists']),
                                candidate_base_mm=1000.*chosen['base_cost_m'])
            data['stages'].append(info)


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
    if direction=='retry':
        meta['focus'] = meta['recovered'][int(np.argmax(meta['progress_mm']))]
    rule = RETRY_RULE if direction=='retry' else RULE
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=meta['v46']['success']!=meta['full']['success'],
                rule='Named matched example' if named else rule,priority=priority(meta))
    annotate(root,rows,meta)
    return rows,meta


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--direction',choices=('gain','loss','retry'),required=True)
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
        render(out,rows,meta,study=robot)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=status)
    return status


if __name__=='__main__':
    sys.exit(main())
