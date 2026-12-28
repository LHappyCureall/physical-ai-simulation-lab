"""Select measured V108 outcomes and verify the origin of each chosen stroke."""
import sys
import numpy as np

from budget_render import main
from continual_render import FPS,HZ,MODES,digest
from pose_lab.audit import read
from stage_render import contacts
from tandem_render import pair as measured_pair,ranking
from anchor_lab import robot
from anchor_lab.score_protocol import validate_record,_risk


RULE = ('Choose cases where only the requested controller passes. Prefer an executed fallback '
        'on push two, then an executed learned stroke, then a feasible learned alternative. '
        'Favor a later risk reserve, then a changed second command. Break ties by case number and family.')


def source(plan,k):
    """Match the pre-screen log, retained proposal, verified candidate and action."""
    h = plan['horizon']
    v,pool,j = h['vector'],h['finalists'],h['selected']
    review = [dict(body=f['body'],first=f['commands'][0],generated=f['generated']) for f in pool]
    validate_record(dict(deployed='full',stroke=k,stage=h['stage'],vector=v,
                         selected_index=j,review=review,queue_length=len(plan['commands']),
                         fees=pool[j]),'full')
    if pool[j]['commands']!=plan['commands'] or pool[j]['body']!=h['body']:
        raise ValueError('A different stroke was issued')
    if v['fallback']:
        return 'fallback'
    if v['selected']:
        return 'selected'
    if any(q['generated'] and q['feasible'] for q in pool):
        return 'alternative'
    if v['kept']:
        return 'kept'
    return 'discarded' if v['generated'] else 'none'


def pair(root,split,i):
    rows,meta = measured_pair(root,split,i)
    meta['generation'] = 'no_second'
    full = rows['full']
    meta['reserve'] = []
    previous = {}
    for k in range(1,len(full['actions'])):
        plan = full['log']['plans'][k]
        origin = source(plan,k)
        h = plan['horizon']
        if h['vector']['cautious']!=_risk(previous):
            raise ValueError('Unexpected risk reserve')
        previous = dict(fees=h['lateral']['rows'][h['selected']])
        if h['vector']['cautious']:
            meta['reserve'].append(k+1)
        if k==1:
            meta['generation'] = origin
    return rows,meta


def priority(meta):
    order = ('fallback','selected','alternative','kept','discarded','none','no_second')
    return (4*order.index(meta['generation'])+2*int(not meta['reserve'])+
            int(not any(c['push']==2 for c in meta['changes'])))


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
    meta.update(version='V108',hz=HZ,fps=FPS,shape_ids=list(splits[split][3]),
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
