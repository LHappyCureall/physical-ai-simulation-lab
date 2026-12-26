"""Choose two measured V96 / V46 comparisons and replay recorded states in Isaac Sim."""
import sys
import numpy as np

from budget_render import main
from continual_render import FPS,HZ,MODES,digest,load_trial
from pose_lab.audit import read
from lateral_lab import robot
from lateral_lab.score_protocol import TERMS
from stage_render import contacts


RULE = ('Prefer a unique joint pass for the named controller. Within that group, prefer an '
        'executed side proposal, then a changed first command, then an available side proposal. '
        'Use ascending layout ID and Low, High, West, East order for ties. If the desired '
        'outcome is missing, compare the smaller of the goal and drift margins on ties.')


def cross_track(row):
    """Signed distance to the reset-to-goal line. Positive is left of the approach."""
    xy = row['state'][:,0,:2].astype(float)
    axis = row['goal']-xy[0]
    if np.linalg.norm(axis)<1.e-8:
        raise ValueError('Degenerate reference line')
    normal = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
    return 1000.*((xy-row['goal'])@normal),normal


def lateral_info(plan):
    """Check the score arithmetic and the winner on the recorded feasible pool."""
    h = plan['horizon']
    r,pool,j = h['lateral'],h['finalists'],h['selected']
    allowed = [i for i,f in enumerate(pool) if f['feasible']]
    if (not allowed or r['mode']!='full'
            or r['prior']!=min(allowed,key=lambda i:pool[i]['base_cost_m'])
            or j!=min(allowed,key=lambda i:pool[i]['cost_m'])):
        raise ValueError('Unexpected V96 winner')
    for f,fees in zip(pool,r['rows'],strict=True):
        total = f['base_cost_m']+sum(fees[key] for key in TERMS.values())
        np.testing.assert_allclose([f['cost_m'],fees['total_m']],total,rtol=0.,atol=1.e-9)
        if fees['side']!=f.get('side',False):
            raise ValueError('Wrong side flag')
        if fees['tail_prob'] is not None and not (0.<=fees['tail_prob']<=1. and 0.<=fees['radius_deg']<=180.):
            raise ValueError('Inconsistent rotation uncertainty')
    if pool[j]['commands']!=plan['commands'] or pool[j]['body']!=h['body']:
        raise ValueError('Inconsistent selected action')
    return pool[r['prior']],pool[j],r['rows'][j]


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
        if (log['mode'],log['case'],log['split'])!=(m,i,split):
            raise ValueError('Unexpected trial identity')
        final,peak = float(row['miss'][-1]),float(row['peak'][-1])
        meta[m] = dict(success=final<=10. and peak<=20.,end_tick=row['end'],
                       lateral_mm=float(row['lateral'][-1]),pushes=len(row['actions']),peak_mm=peak,final_mm=final,
                       margin_mm=min(10.-final,20.-peak))
        for k,cmd in enumerate(row['actions']):
            plan = log['plans'][k]
            np.testing.assert_array_equal(plan['commands'][0],cmd)
            if not k or m!='full':
                continue
            before,chosen,_ = lateral_info(plan)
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
    return 0 if meta['side'] else 1 if meta['changes'] else 2 if meta['offered'] else 3


def pick(study,direction):
    if direction not in ('gain','loss'):
        raise ValueError('Choose gain or loss')
    discord = [m for m in study if m['full']['success']!=m['v46']['success']]
    eligible = [m for m in discord if m['full']['success']==(direction=='gain')]
    if eligible:
        return min(eligible,key=priority),len(eligible),True
    ties = [m for m in study if m not in discord]
    if not ties:
        raise ValueError('No outcome-matched control available')
    def gap(m):
        return m['full']['margin_mm']-m['v46']['margin_mm']
    # Opposite input order keeps the two selections distinct on an exact tie.
    choice = max(ties,key=gap) if direction=='gain' else min(reversed(ties),key=gap)
    return choice,len(ties),False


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
    meta.update(version='V96',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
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
                        miss_after_mm=float(row['miss'][b]),peak_after_mm=float(row['peak'][b]),
                        hand_impulse_Ns=hand,planning_ms=p['planning_ms'])
            if k:
                f = h['finalists'][h['selected']]
                np.testing.assert_array_equal(f['commands'][0],row['actions'][k])
                info['forecast_mm'] = float(1000.*np.linalg.norm(np.asarray(f['path'][0][0][:2])-goal))
                info['forecast_peak_mm'] = float(f['peak_mm'])
                info['lateral_plan_mm'] = float(1000.*((np.asarray(f['path'][0][0][:2])-goal)@row['normal']))
                if mode=='full':
                    _,chosen,fees = lateral_info(p)
                    info.update(side=fees['side'],scores=fees,
                                prior=h['lateral']['prior'],selected=h['selected'],verified=len(h['finalists']),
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
    choice,count,unique = pick(study,direction)
    rows,meta = pair(root,choice['split'],choice['case'])
    if meta!=choice:
        raise ValueError('Changed trial during selection')
    meta.update(direction=direction,named=named,inspected=len(queue),candidates=count,
                unique_pass=unique,rule='Named matched example' if named else RULE,
                priority=priority(meta))
    annotate(root,rows,meta)
    return rows,meta


if __name__=='__main__':
    sys.exit(main(selector=select,bench=robot,description=__doc__))
