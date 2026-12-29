"""Select V124 outcomes with auditable changes to early contact selection."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np

from budget_render import render
from continual_render import FPS,HZ,digest,load_trial,samples
from lateral_render import cross_track
from pose_lab.audit import read
from stage_render import contacts
from tandem_render import ranking
from finale_lab import tip
from finale_render import decisions
from guard_lab import robot
from guard_lab.score_protocol import active,attribution,validate_record as validate_guard
from rescue_lab.score_protocol import validate_record,_risk


MODES = robot.BLOCKS['paired'][2]
TIP_RULE = ('Choose the highest V124 neighbor inclination over all recorded physics ticks. '
            'Break ties by case then family.')
RULE = ('Prefer discordant outcomes, then changes in the second or third command when removing '
        'the actor, then the full early fee, then faster imaging and larger endpoint shifts. '
        'Break ties by case then family.')
RETRY_RULE = ('Exclude the gain and loss. Prefer the largest endpoint shift under actor removal, '
              'then under full early-cost removal, then the largest peak-drift error. '
              'Break ties by case then family.')


def summarize(pool):
    return [dict(body=f['body'],first=f['commands'][0],generated=f['generated'],
                 feasible=f['feasible'],peak_mm=f['peak_mm'],early=f.get('early',False),
                 depth=len(f['commands']),costs=dict(full=f['cost_m']),
                 **(dict(early124=f['early124']) if 'early124' in f else {}),
                 **(dict(finish120=f['finish120']) if 'finish120' in f else {})) for f in pool]


def rescue(h):
    retry = h.get('rescue')
    if not retry:
        return None
    first = retry['primary']
    if first['selected'] is not None:
        raise ValueError('Recovery started despite a primary selection')
    proof = dict(review=summarize(first['finalists']),solver=first['solver'],
                 terminal120=first.get('terminal120'),stage=first['stage'])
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
                  terminal120=h.get('terminal120'),cap=h['cap'],
                  allowed=sum(f['feasible'] for f in pool),fees=fees,reserve=h.get('reserve'))
    if retry:
        record['rescue'] = retry
    stage = retry['primary']['stage'] if retry else h['stage']
    validate_record(dict(record,stage=stage),'full')
    if active(mode,k):
        record['guard124'] = attribution(record,mode)
    validate_guard(record,mode)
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


def intervention(plan,k,peak):
    """Keep the verified queues fixed and compare a single score at a time."""
    h = plan['horizon']
    candidates = h['finalists']
    chosen = candidates[h['selected']]
    record = dict(review=summarize(candidates),selected_index=h['selected'],body=h['body'],
                  angular=h['warning'],queue_length=len(plan['commands']),reserve=h['reserve'],
                  raw_first_peak_mm=max(r[0] for r in chosen['raw_peaks_mm']),
                  rescue=h.get('rescue'),requested_hz=plan['requested_hz'])
    info = attribution(record,'full')
    for term in ('regression','without'):
        test = info[term]
        cmd = candidates[test['index']]['commands'][0]
        diff = np.subtract(cmd[:4],plan['commands'][0][:4]).reshape(2,2)
        test.update(cmd=cmd,mm=float(1000.*np.linalg.norm(diff,axis=1).max()))
    score = chosen['early124']
    return dict(push=k+1,**info,forecast=score,drift_mm=float(peak),
                error_mm=abs(float(peak)-score['peak_mm']))


def pair(root,split,i):
    rows,meta = measured_pair(root,split,i)
    meta.update(generation='no_second',effects=[],reserve=[],recovered=[],winner_reserve=[],early=[],active=[],decisions=[],interventions=[])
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
        decision = decisions(h,full,k)
        if decision['changed']:
            meta['effects'].append(decision)
        if k==3:
            meta['decisions'].append(decision)
        if k in (1,2):
            a,b = full['ticks'][k:k+2]
            drift = np.linalg.norm(full['state'][a:b+1,1:,:2].astype(float)
                                   -full['state'][0,1:,:2],axis=2)
            meta['interventions'].append(intervention(plan,k,1000.*drift.max()))
        if k==1:
            meta['generation'] = origin
        previous = dict(angular=h['warning'])
    return rows,meta


def rank(item,shift=False):
    a,b = item['regression'],item['without']
    if shift:
        return (a['mm'],b['mm'],item['error_mm'])
    return (int(a['command']),int(b['command']),int(item['faster']),a['mm'],b['mm'])


def priority(meta,shift=False):
    return max((rank(r,shift) for r in meta['interventions']),default=(-1,))


def tip_event(row):
    """Locate the largest neighbor inclination on the 240 Hz state clock."""
    angles = tip.inclination(row['state'][:,1:,3:7].astype(float))
    if not np.isfinite(angles).all():
        raise ValueError('Nonfinite inclination')
    tick,j = np.unravel_index(angles.argmax(),angles.shape)
    # State t is the result of the action at t-1. Assign boundaries to that action.
    push = max(1,int(np.searchsorted(row['ticks'],tick,side='left')))
    phase = int(row['phase'][max(0,tick-1)])
    return dict(tick=int(tick),body=int(j+1),push=push,phase=phase,peak_deg=float(angles[tick,j]))


def tip_clock(rows,meta,root):
    """Restore a dense window around the recorded 3D event on both cameras."""
    event = meta['tip']
    full = rows['full']
    nb = event['body']
    stage = meta['full']['stages'][event['push']-1]
    start,end = full['ticks'][event['push']-1:event['push']+1]
    if abs(stage['tilt_deg'][nb]-event['peak_deg'])>=1.e-7:
        raise ValueError('Wrong recorded peak or body')
    folder = root/'paired'/meta['split']
    with np.load(folder/f"full-{meta['case']:03d}.npz",allow_pickle=False) as z:
        selected = (z['servo_ticks']>=start)&(z['servo_ticks']<end)
        seen = np.isfinite(z['servo_pose'][selected,nb]).all(axis=1)
        missing = np.isnan(z['observed'][-1]).all(axis=1)
        if (meta['full']['status']=='lost pose')!=bool(missing.any()):
            raise ValueError('Terminal RGB-D status disagrees with stored poses')
        event.update(terminal_missing=np.flatnonzero(missing).tolist(),
                     servo_ticks=z['servo_ticks'][selected].tolist(),servo_visible=seen.tolist())
    step = HZ//FPS
    lo = max(0,(event['tick']//step-6)*step)
    hi = min(full['end'],(event['tick']//step+5)*step)
    drift_phase = int(full['phase'][max(0,int(full['peak'].argmax())-1)])
    event.update(slow_ticks=[lo,hi],drift_phase=drift_phase,forecast_peak_mm=stage.get('forecast_peak_mm'),
                 measured_peak_mm=stage['peak_after_mm'],peak_drift_tick=int(full['peak'].argmax()),
                 prior_peak_mm=float(full['peak'][start]),advance_tick=int(start)+int(
                    np.flatnonzero(full['phase'][start:end]==2)[0]))
    for row in rows.values():
        row['slow_ticks'] = (lo,hi)


def sample_ticks(row):
    """Use the original camera cadence outside the optional slow interval."""
    regular = samples(row)
    if 'slow_ticks' not in row:
        return regular
    lo,hi = row['slow_ticks']
    return sorted(set(regular).union(range(lo,min(row['end'],hi)+1)))


def candidate(root,split,case,direction):
    rows,meta = pair(root,split,case)
    if direction=='tip':
        meta['tip'] = tip_event(rows['full'])
    return rows,meta


def pick(study,direction):
    if direction=='tip':
        return max(study,key=lambda m:m['tip']['peak_deg']),len(study)
    if direction=='retry':
        used = [pick(study,key)[0] for key in ('gain','loss')] if len(study)>1 else []
        eligible = [m for m in study if m['interventions'] and m not in used]
        if not eligible:
            raise ValueError('No additional early push')
        return max(eligible,key=lambda m:priority(m,True)),len(eligible)
    if direction not in ('gain','loss'):
        raise ValueError('Choose gain, loss, retry or tip')
    eligible = [m for m in study if m['full']['success']==(direction=='gain')
                and m['v120']['success']==(direction=='loss')]
    if not eligible:
        raise ValueError('No measured outcome satisfies the selection rule')
    return max(eligible,key=priority),len(eligible)


def annotate(root,rows,meta):
    split,i = meta['split'],meta['case']
    folder = root/'paired'/split
    manifest = read(folder/'manifest.json')
    paths = [folder/f'{m}-{i:03d}.{ext}' for m in MODES for ext in ('npz','json')]
    meta['sources'] = {f.relative_to(root).as_posix():digest(f) for f in paths}
    for key in ('basegen','control','second','seed','world','model','frozen','lift','reach_model','tip','value','early','regress'):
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
    meta.update(version='V124',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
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
        angles = tip.inclination(row['state'][...,3:7].astype(float))
        data['tilt_deg'] = angles.max(0).tolist()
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
            info.update(tilt_deg=angles[a:b+1].max(0).tolist(),settled_deg=angles[b].tolist(),
                        lift_start=start,lift_end=end,through_push_mm=float(drift[a:start+1].max()),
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
                if mode=='full':
                    if k in (1,2):
                        info['intervention'] = meta['interventions'][k-1]
                    info.update(terminal=h['terminal120'],finish=f['finish120'],decision=decisions(h,row,k),
                                paired=sum(len(r['commands'])==2 for r in h['finalists']))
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
    study = [candidate(root,s,i,direction)[1] for i,s in queue]
    choice,count = pick(study,direction)
    rows,meta = candidate(root,choice['split'],choice['case'],direction)
    if meta!=choice:
        raise ValueError('Changed trial during selection')
    if direction=='tip':
        rule,best = TIP_RULE,(meta['tip']['peak_deg'],)
        meta['focus'] = meta['tip']['push']
    else:
        best = priority(meta,direction=='retry')
        meta['focus'] = next((r['push'] for r in meta['interventions']
                              if rank(r,direction=='retry')==best),1)
        rule = RETRY_RULE if direction=='retry' else RULE
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=meta['v120']['success']!=meta['full']['success'],
                rule='Named matched example' if named else rule,priority=list(best))
    annotate(root,rows,meta)
    if direction=='tip':
        tip_clock(rows,meta,root)
    return rows,meta


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--direction',choices=('gain','loss','retry','tip'),required=True)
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
