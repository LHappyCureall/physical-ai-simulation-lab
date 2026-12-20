"""Pick a V72 gain or loss and render the measured robot poses without running dynamics."""
import sys

import numpy as np

from budget_render import main,select as select_pair
from clearance_render import first_contact
from continual_render import MODES
from cycle_lab import robot
from cycle_lab.score import legacy


RULE = ('Prefer pairs where both arms are outside the goal within the drift limit after push three '
        'and execute push five. Within that group, prefer a late generated proposal and a change of '
        'fourth or fifth command on removal of the world cost, then late proposals, then the rest. '
        'Next prefer V72 reaching push four, then any discordant pair. Sort by increasing case '
        'number, then low, high, west and east.')


def before_world_cost(h):
    """Remove only one cost term while holding the candidate list and trajectories fixed."""
    pool = h['finalists']
    valid = [j for j,r in enumerate(pool) if r['feasible']]
    reduced = min(valid,key=lambda j:pool[j]['cost_m']-pool[j]['world_cost_m'])
    return reduced,pool[reduced]['commands'][0]!=pool[h['selected']]['commands'][0]


def priority(root,direction,rows,report):
    full = rows['full']
    if len(full['actions'])<4:
        return 4
    for row in rows.values():
        if len(row['actions'])<5:
            return 3
        t = row['ticks'][3]
        if row['miss'][t]<=10. or row['peak'][t]>20.:
            return 3
    late = [p['horizon'] for p in full['log']['plans'][3:5]]
    if not any(h['generated'] for h in late):
        return 2
    return 0 if any(before_world_cost(h)[1] for h in late) else 1


def evidence(plan,goal,k):
    """Record the model update on the selected command before observing its outcome."""
    h = plan['horizon']
    pool = h['finalists']
    f = pool[h['selected']]
    valid = [r for r in pool if r['feasible']]
    reduced,changed = before_world_cost(h)
    xy = np.asarray(f['path'][0][0][:2])
    prev = np.asarray(f['unrotated'][0][0][:2])
    end = np.asarray(f['path'][-1][0][:2])
    forecasts = [1000*np.linalg.norm(np.asarray(r['path'][0][0][:2])-goal) for r in valid]
    count = {name:h[name] for name in ('gpu','generated','screened','kept')}
    return dict(reach=f['reach'],rays=h['extra_rays'],feasible=len(valid),**count,
                selected=h['selected'],world_cost_mm=1000*f['world_cost_m'],
                without_world_fee=reduced,fee_changes_command=changed,
                yaw_delta_deg=float(np.rad2deg(f['yaw_delta'][0])),
                xy_delta_mm=float(1000*np.linalg.norm(xy-prev)),
                closest_forecast_mm=float(min(forecasts)),planned_strokes=len(f['commands']),
                queue_end_mm=float(1000*np.linalg.norm(end-goal)),
                forecast_before_mm=float(1000*np.linalg.norm(prev-goal)),
                forecast_mm=float(1000*np.linalg.norm(xy-goal)))


def select(root,direction,split=None,case=None):
    winner = 'V72' if direction=='gain' else 'V46'
    rows,meta = select_pair(root,direction,split,case,bench=robot,priority=priority,
                            rule=winner+' alone passes. '+RULE,extra_terms=('reach_cost_m','fork_cost_m','world_cost_m'))
    meta['version'] = 'V72'
    for m in MODES:
        meta[m]['probe'] = first_contact(root,meta,m,rows[m])
        src = root/'paired'/meta['split']/f"{m}-{meta['case']:03d}.npz"
        with np.load(src,allow_pickle=False) as z:
            hand = z['paddle'].astype(float)
        for stage in meta[m]['stages']:
            k = stage['push']
            a,b = rows[m]['ticks'][k-1:k+1]
            start,end = rows[m]['state'][[a,b],:,:2].astype(float)
            impulse = hand[a:b].sum(axis=0)
            np.testing.assert_allclose(impulse.sum(),stage['hand_impulse_Ns'],rtol=0.,atol=1.e-8)
            stage.update(hand_Ns_by_body=impulse.tolist(),
                         settled_motion_mm=(1000*np.linalg.norm(end-start,axis=1)).tolist())
    full = rows['full']
    plans = full['log']['plans']
    c = meta['clearance'] = plans[0]['clearance']
    action = full['actions'][0].tolist()
    if (not c['accepted'] or c['modified']!=(c['original']!=action)
            or not c['after_mm']>=c['margin_mm'] or c['margin_mm']!=8.):
        raise ValueError('Unverified opening policy')
    if c['modified']:
        meta['changes'].insert(0,dict(push=1,tick=0,original=c['original'],executed=action,
                                      original_body=0,executed_body=0))
    legacy(plans,'full')
    for stage in meta['full']['stages'][1:]:
        k = stage['push']
        stage.update(evidence(plans[k-1],full['goal'],k))
        if k==5 and len(plans[3]['commands'])==2:
            previous = np.asarray(plans[3]['commands'][1][:4]).reshape(2,2)
            actual = full['actions'][4,:4].reshape(2,2)
            stage['replan_xy_shift_mm'] = (1000*np.linalg.norm(actual-previous,axis=1)).tolist()
    return rows,meta


if __name__=='__main__':
    sys.exit(main(selector=select,bench=robot,description=__doc__))
