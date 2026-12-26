"""Select V88 successes and regressions and audit the hazard and recovery scores."""
import sys

import numpy as np

from bound_lab import backward
from budget_render import main, select as select_pair
from clearance_render import first_contact
from continual_render import MODES, digest
from drive_render import without
from pose_lab.audit import read
from reach_lab import contact
from recovery_lab import robot, safety, score
from stage_render import compare_openings, contacts, evidence
from unified_lab.arm_score import _scan


RULE = ('Prefer no probe-descent contact on either side. Next prefer a second command '
        'change when dropping only the V85 safety cost, then a later change when dropping '
        'only the recovery cost. Next prefer both arms using five pushes, then V88 using '
        'at least four, then remaining trials. Break ties by case index and then family.')


def priority(root,direction,rows,report):
    early = any(first_contact(root,report,m,rows[m])['on_descent'] for m in MODES)
    n = len(rows['full']['actions'])
    plans = rows['full']['log']['plans']
    changed = n>=2 and without(plans[1]['horizon'],'safety_cost_m')['command_change']
    later = any(without(p['horizon'],'recovery_cost_m')['command_change'] for p in plans[2:n])
    both = all(len(r['actions'])==5 for r in rows.values())
    count = 0 if both else 1 if n>=4 else 2
    return 12*int(early)+6*int(not changed)+3*int(not later)+count


def annotate(root,meta,full):
    """Recompute the V85 pre-dispatch score from just the settled RGB-D poses."""
    folder = root/'paired'/meta['split']
    manifest = read(folder/'manifest.json')
    for name,path in [('drive',robot.DRIVE),('world',robot.WORLD),('safety',robot.SAFETY),
                      ('model',robot.MODEL)]:
        key = name+'_sha256'
        meta[key] = digest(path)
        if manifest[key]!=meta[key]:
            raise ValueError('Unexpected V88 checkpoint for '+name)
    layout = _scan(folder/'scan.npz',meta['scan_sha256'])[2]
    with np.load(folder/f"full-{meta['case']:03d}.npz",allow_pickle=False) as z:
        observed = z['observed']
    drive = dict(drive=backward.load())
    weights = safety.load()
    for stage in meta['full']['stages'][1:]:
        k = stage['push']
        plan = full['log']['plans'][k-1]
        h = plan['horizon']
        f = h['finalists'][h['selected']]
        gap = score.bound.clearance(contact.frame(observed[k-1],layout),f['commands'][0])
        np.testing.assert_allclose(gap,f['clearance_mm'],rtol=0.,atol=1.e-6)
        check = dict(stroke=k-1,queue_length=stage['planned_strokes'])
        score.bound.drive_matches(check,h,observed,full['goal'],layout,plan,drive)
        for group in ('safe','recovery'):
            n = h[group+'_rays']
            stage[group+'_rays'] = n
            stage.update(score.stage.matches(h,h[group+'_proposals'],[0]*n,group))
        if k==2:
            expected = safety.predict(weights,h['finalists'],observed[1],observed[0],full['goal'],
                                      plan['estimated_friction'],plan['estimated_mass'])
            np.testing.assert_allclose(expected,[x['hazard'] for x in h['finalists']],rtol=0.,atol=1.e-8)
            alt = without(h,'safety_cost_m')
            stage.update(hazard=f['hazard'],threshold=safety.THRESHOLD,without_safety=alt,
                         alternate_hazard=h['finalists'][alt['index']]['hazard'])
        else:
            stage['without_recovery'] = without(h,'recovery_cost_m')
        stage.update(clearance_mm=f['clearance_mm'],capacity_mm=f['capacity_mm'],
                     residual_mm=f['residual_mm'],safety_cost_mm=1000*f['safety_cost_m'],
                     recovery_cost_mm=1000*f['recovery_cost_m'],
                     observed_residual_mm=check.get('observed_residual_mm'))


def select(root,direction,split=None,case=None):
    winner = 'V88' if direction=='gain' else 'V46'
    terms = ('reach_cost_m','fork_cost_m','world_cost_m','stage_cost_m',
             'drive_cost_m','guard_cost_m','safety_cost_m','recovery_cost_m')
    rows,meta = select_pair(root,direction,split,case,bench=robot,priority=priority,
                            rule=winner+' alone passes. '+RULE,extra_terms=terms)
    meta['version'] = 'V88'
    for m in MODES:
        score.project(rows[m]['log']['plans'],m)
        meta[m]['probe'] = first_contact(root,meta,m,rows[m])
        for stage,details in zip(meta[m]['stages'],contacts(root,meta,m,rows[m]),strict=True):
            np.testing.assert_allclose(sum(details['hand_Ns_by_body']),stage['hand_impulse_Ns'],
                                       rtol=0.,atol=1.e-8)
            stage.update(details)
    full = rows['full']
    plans = full['log']['plans']
    # The inset isolates one cost at a time on the verified candidate set.
    meta['base_changes'] = meta['changes']
    meta['changes'] = []
    c = meta['clearance'] = plans[0]['clearance']
    action = full['actions'][0].tolist()
    if (not c['accepted'] or c['modified']!=(c['original']!=action)
            or not c['after_mm']>=c['margin_mm'] or c['margin_mm']!=8.):
        raise ValueError('Unverified opening policy')
    if c['modified']:
        meta['changes'].insert(0,dict(push=1,tick=0,original=c['original'],executed=action,
                                      original_body=0,executed_body=0))
    for stage in meta['full']['stages'][1:]:
        k = stage['push']
        stage.update(evidence(plans[k-1],full['goal'],k))
        h = plans[k-1]['horizon']
        term = 'safety_cost_m' if k==2 else 'recovery_cost_m'
        alt = without(h,term)
        if alt['command_change']:
            before = h['finalists'][alt['index']]
            selected = h['finalists'][h['selected']]
            meta['changes'].append(dict(push=k,tick=stage['tick'],removed=term,
                                        before=alt['index'],selected=h['selected'],
                                        original=before['commands'][0],executed=selected['commands'][0],
                                        original_body=before['body'],executed_body=selected['body']))
    compare_openings(root,meta,full)
    annotate(root,meta,full)
    return rows,meta


if __name__=='__main__':
    sys.exit(main(selector=select,bench=robot,description=__doc__))
