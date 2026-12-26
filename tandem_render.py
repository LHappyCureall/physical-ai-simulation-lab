"""Choose measured V100 versus V46 outcomes for a synchronized Isaac Sim replay."""
import sys
import numpy as np

from budget_render import main
from continual_render import FPS,HZ,MODES,digest,load_trial
from lateral_render import cross_track
from pose_lab.audit import read
from stage_render import contacts
from tandem_lab import robot


RULE = ('First choose trials where only the requested controller passes. Prefer second pushes '
        'with a change of intended body on the same candidate pool, then a changed second '
        'command, then a second body difference between executions, then any change of '
        'command, then any pair with a second push. Break ties by case number and family.')
FIELDS = ('joint_m','geometry_m','spill_m','value_m')


def ranking(plan):
    """Replay the original solver, intermediate policy and final rankings."""
    h = plan['horizon']
    first,layer,pool = h['lateral'],h['tandem'],h['finalists']
    feasible = [j for j,f in enumerate(pool) if f['feasible']]
    if not feasible or layer['mode']!='full':
        raise ValueError('Missing feasible V100 decision')
    j = h['selected']
    if (first['prior']!=min(feasible,key=lambda i:pool[i]['base_cost_m']) or
            layer['prior']!=min(feasible,key=lambda i:first['rows'][i]['total_m']) or
            j!=min(feasible,key=lambda i:pool[i]['cost_m'])):
        raise ValueError('Unexpected ranked winner')
    for f,a,b in zip(pool,first['rows'],layer['rows'],strict=True):
        prior = f['base_cost_m']+a['lateral_m']+a['world_m']+a['learn_m']
        final = prior+sum(b[k] for k in FIELDS)
        np.testing.assert_allclose([a['total_m'],b['total_m'],f['cost_m']],[prior,final,final],
                                   rtol=0.,atol=1.e-9)
        if abs(a['world_m'])>.001:
            raise ValueError('Excessive angular charge')
        if layer['world_skipped'] and (a['world_m']!=0. or a['tail_prob'] is not None or a['radius_deg'] is not None):
            raise ValueError('Skipped forecast cannot supply risk evidence')
        if a['tail_prob'] is not None and not (0.<=a['tail_prob']<=1. and 0.<=a['radius_deg']<=180.):
            raise ValueError('Invalid risk')
    if pool[j]['commands']!=plan['commands'] or pool[j]['body']!=h['body']:
        raise ValueError('Different executed queue')
    scores = dict(first['rows'][j],prior_m=first['rows'][j]['total_m'])
    scores.update(layer['rows'][j],world_skipped=layer['world_skipped'])
    return pool[first['prior']],pool[j],scores


def pair(root,split,i):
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


def priority(meta):
    second = next((a for a in meta['changes'] if a['push']==2),None)
    if second:
        return 0 if second['executed_body']!=second['original_body'] else 1
    a,b = meta['v46']['second'],meta['full']['second']
    if None not in (a,b) and a!=b:
        return 2
    if meta['changes']:
        return 3
    return 4 if None not in (a,b) else 5


def pick(study,direction):
    if direction not in ('gain','loss'):
        raise ValueError('Choose gain or loss')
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
    for key,path in (('world',robot.WORLD),('model',robot.MODEL),('frozen',robot.FROZEN)):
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
    meta.update(version='V100',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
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
                    info.update(side=fees['side'],scores=fees,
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
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=True,rule='Named matched example' if named else RULE,priority=priority(meta))
    annotate(root,rows,meta)
    return rows,meta


if __name__=='__main__':
    sys.exit(main(selector=select,bench=robot,description=__doc__))
