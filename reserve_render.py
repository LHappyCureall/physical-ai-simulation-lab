"""Select measured V116 outcomes and verify the winner risk and each recovery stroke."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np

from budget_render import render
from continual_render import FPS,HZ,digest,load_trial
from lateral_render import cross_track
from pose_lab.audit import read
from stage_render import contacts
from tandem_render import ranking
from reserve_lab import robot
from reserve_lab.score_protocol import validate_record as validate_early
from rescue_lab.score_protocol import validate_record,_risk


MODES = robot.BLOCKS['paired'][2]
RULE = ('Choose trials where only the requested controller passed. Prefer a new stroke on push three '
        'or four, then an expanded search, then any risk reserve and a changed second ranking. '
        'Break ties by case number and family.')
RETRY_RULE = ('Exclude both discordant examples. Prefer a new stroke on push three or four, then '
              'a triggered search, then an ordinary stroke. Within each group choose the greatest '
              'immediate reduction in target error. Tie by case number, family and push.')


def summarize(pool):
    return [dict(body=f['body'],first=f['commands'][0],generated=f['generated'],
                 feasible=f['feasible'],peak_mm=f['peak_mm'],early=f.get('early',False)) for f in pool]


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


def source(plan,k,mode='full'):
    """Audit warning provenance, recovery status and the command actually issued."""
    h = plan['horizon']
    v,pool,j = h['vector'],h['finalists'],h['selected']
    _,_,fees = ranking(plan)
    fees['generated'] = pool[j]['generated']
    retry = rescue(h)
    record = dict(deployed='full',stroke=k,stage=h['stage'],vector=v,angular=h['warning'],
                  selected_index=j,review=summarize(pool),queue_length=len(plan['commands']),
                  requested_hz=plan['requested_hz'],body=pool[j]['body'],
                  raw_first_peak_mm=max(t[0] for t in pool[j]['raw_peaks_mm']),
                  allowed=sum(f['feasible'] for f in pool),fees=fees,reserve=h.get('reserve'))
    if retry:
        record['rescue'] = retry
    validate_record(record,'full')
    validate_early(record,mode)
    if retry:
        return 'rescued'
    if v['selected']:
        return 'selected'
    if any(q['generated'] and q['feasible'] for q in pool):
        return 'alternative'
    if v['kept']:
        return 'kept'
    return 'discarded' if v['generated'] else 'none'


def measured_pair(root,split,i):
    folder = root/'paired'/split
    rows = {m:load_trial(folder/f'{m}-{i:03d}') for m in MODES}
    a,b = rows.values()
    for name in ('goal','initial'):
        np.testing.assert_array_equal(a[name],b[name])
    if a['log']['properties']!=b['log']['properties']:
        raise ValueError('Different body properties')
    meta = dict(split=split,case=i,changes=[],side=[],offered=[])
    for m,row in rows.items():
        log = row['log']
        row['lateral'],row['normal'] = cross_track(row)
        axis = row['normal'][[1,0]]*np.array([1.,-1.])
        row['longitudinal'] = 1000.*((row['goal']-row['state'][:,0,:2].astype(float))@axis)
        np.testing.assert_allclose(np.hypot(row['lateral'],row['longitudinal']),row['miss'],atol=1.e-8)
        if (log['mode'],log['case'],log['split'])!=(m,i,split):
            raise ValueError('Unexpected trial identity')
        final,peak = float(row['miss'][-1]),float(row['peak'][-1])
        second = log['plans'][1]['horizon']['body'] if len(row['actions'])>=2 else None
        meta[m] = dict(success=final<=10. and peak<=20.,end_tick=row['end'],second=second,
                       lateral_mm=float(row['lateral'][-1]),longitudinal_mm=float(row['longitudinal'][-1]),
                       pushes=len(row['actions']),peak_mm=peak,final_mm=final,
                       margin_mm=min(10.-final,20.-peak))
        for k,cmd in enumerate(row['actions']):
            plan = log['plans'][k]
            np.testing.assert_array_equal(plan['commands'][0],cmd)
            if not k or m!='full':
                continue
            before,chosen,_ = ranking(plan)
            h = plan['horizon']
            if any(f.get('side') for f in h['finalists']):
                meta['offered'].append(k+1)
            if chosen.get('side'):
                meta['side'].append(k+1)
            if before['commands'][0]!=chosen['commands'][0]:
                meta['changes'].append(dict(push=k+1,tick=int(row['ticks'][k]),
                      before=h['lateral']['prior'],selected=h['selected'],
                      original=before['commands'][0],executed=chosen['commands'][0],
                      original_body=before['body'],executed_body=chosen['body']))
    return rows,meta


def pair(root,split,i):
    rows,meta = measured_pair(root,split,i)
    meta.update(generation='no_second',reserve=[],recovered=[],winner_reserve=[],early=[],active=[],decisions=[])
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
        if k in (2,3):
            q = h['reserve']
            if q['active']:
                meta['active'].append(k+1)
            if q['selected']:
                meta['early'].append(k+1)
            a,b = full['ticks'][k:k+2]
            meta['decisions'].append(dict(push=k+1,selected=q['selected'],active=q['active'],
                                          progress_mm=float(full['miss'][a]-full['miss'][b])))
        if k==1:
            meta['generation'] = origin
        previous = dict(angular=h['warning'])
    return rows,meta


def priority(meta):
    return (8*int(not meta['early'])+4*int(not meta['active'])+2*int(not meta['reserve'])+
            int(not any(c['push']==2 for c in meta['changes'])))


def best(row):
    return max(row['decisions'],key=lambda d:(d['selected'],d['active'],d['progress_mm']))


def pick(study,direction):
    if direction=='retry':
        used = [pick(study,key)[0] for key in ('gain','loss')] if len(study)>1 else []
        eligible = [m for m in study if m['decisions'] and m not in used]
        if not eligible:
            raise ValueError('No additional third or fourth push')
        return max(eligible,key=lambda m:tuple(best(m)[k] for k in ('selected','active','progress_mm'))),len(eligible)
    if direction not in ('gain','loss'):
        raise ValueError('Choose gain, loss or retry')
    eligible = [m for m in study if m['full']['success']==(direction=='gain')
                and m['v112']['success']==(direction=='loss')]
    if not eligible:
        raise ValueError('No measured outcome satisfies the selection rule')
    return min(eligible,key=priority),len(eligible)


def annotate(root,rows,meta):
    split,i = meta['split'],meta['case']
    folder = root/'paired'/split
    manifest = read(folder/'manifest.json')
    paths = [folder/f'{m}-{i:03d}.{ext}' for m in MODES for ext in ('npz','json')]
    meta['sources'] = {f.relative_to(root).as_posix():digest(f) for f in paths}
    for key in ('basegen','control','second','seed','world','model','frozen','lift','reach_model'):
        path = robot.REACH if key=='reach_model' else getattr(robot,key.upper())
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
    meta.update(version='V116',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
                friction=splits[split][2],offsets_m=[p.tolist() for p in robot.arm_layout(split)])
    for mode,row in rows.items():
        data = meta[mode]
        log = row['log']
        hit = np.flatnonzero(row['peak']>20.)
        data.update(first_breach=int(hit[0]) if len(hit) else None,status=log['status'],
                    reason=log['plans'][-1].get('reason'),stages=[])
        with np.load(folder/f'{mode}-{i:03d}.npz',allow_pickle=False) as z:
            updates = z['servo_ticks']
            corrections = z['servo_delta']
        xy = row['state'][:,1:,:2].astype(float)
        drift = 1000.*np.linalg.norm(xy-xy[0],axis=-1).max(axis=1)
        for k,info in enumerate(contacts(root,meta,mode,row)):
            p = log['plans'][k]
            h = p.get('horizon',{})
            a,b = row['ticks'][k:k+2]
            lift = a+np.flatnonzero(row['phase'][a:b]==3)
            start,end = int(lift[0]),int(lift[-1])+1
            moving = (updates>=start)&(updates<end)
            sel = (updates>=a)&(updates<b)
            delta = corrections[sel]
            changes = np.linalg.norm(np.diff(delta,axis=0,prepend=np.zeros((1,2))),axis=-1)
            feedback = [dict(tick=int(t),change_mm=float(v*1000.))
                        for t,v in zip(updates[moving],changes[moving[sel]],strict=True)]
            info.update(lift_start=start,lift_end=end,through_push_mm=float(drift[a:start+1].max()),
                        lift_mm=float(drift[start+1:end+1].max()),lift_frames=int(moving.sum()),
                        lift_changes=int((changes[moving[sel]]>1.e-9).sum()),lift_feedback=feedback)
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
                source(p,k,mode)
                _,chosen,fees = ranking(p)
                reserve = h.get('reserve')
                info.update(side=fees['side'],scores=fees,generated=chosen['generated'],vector=h['vector'],
                            warning=h['warning'],rescue=rescue(h),requested_hz=p['requested_hz'],
                            prior=h['lateral']['prior'],intermediate=h['tandem']['prior'],
                            selected=h['selected'],verified=len(h['finalists']),
                            early=f.get('early',False),reserve=reserve,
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
        meta['focus'] = best(meta)['push']
    rule = RETRY_RULE if direction=='retry' else RULE
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=meta['v112']['success']!=meta['full']['success'],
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
