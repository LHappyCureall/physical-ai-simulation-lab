"""Select a V68 vs V46 comparison and render measured poses without advancing physics."""
import sys

import numpy as np

from budget_render import main,select as select_pair
from clearance_render import first_contact
from continual_render import MODES
from fork_lab import robot


RULE = ('Prefer both arms outside the goal but inside the drift limit after push three, both executing '
        'push five and V68 testing fifth-push continuations at push four. Within these, prefer a changed '
        'V68 fourth command after reranking. Next prefer a V68 fifth push with continuation search, then '
        'a V68 fourth push, then any discordant pair. Order by case and then low, high, west and east.')


def priority(root,direction,rows,report):
    full = rows['full']
    if len(full['actions'])<4:
        return 4
    fourth = full['log']['plans'][3]['horizon']
    if len(full['actions'])<5 or not fourth['fork'] or not fourth['tested_children']:
        return 3
    for row in rows.values():
        t = row['ticks'][3] if len(row['actions'])>=3 else None
        if len(row['actions'])<5 or row['miss'][t]<=10. or row['peak'][t]>20.:
            return 2
    return 0 if any(c['push']==4 for c in report['changes']) else 1


def evidence(plan,goal,k):
    """Keep the selected forecast separate from the subsequent physical execution."""
    h = plan['horizon']
    pool = h['finalists']
    f = pool[h['selected']]
    valid = [j for j,r in enumerate(pool) if r['feasible']]
    reduced = min(valid,key=lambda j:pool[j]['cost_m']-pool[j]['fork_cost_m'])
    if (h['fork']!=(k==4) or not h['rotation'] or not 0.<=f['reach']<=1.
            or not 0<=f.get('future_rays',0)<=25 or h['tested_children']<0
            or h['tested_children']%25 or (h['fork'] and 'future_rays' not in f)
            or not np.isfinite(f['yaw_delta']).all()):
        raise ValueError('Inconsistent V68 search trace')
    xy = np.asarray(f['path'][0][0][:2])
    forecasts = [1000*np.linalg.norm(np.asarray(pool[j]['path'][0][0][:2])-goal) for j in valid]
    end = np.asarray(f['path'][-1][0][:2])
    return dict(reach=f['reach'],rays=h['extra_rays'],feasible=len(valid),
                tested_children=h['tested_children'],future_rays=f.get('future_rays'),
                selected=h['selected'],fork_cost_mm=1000*f['fork_cost_m'],
                without_fork_fee=reduced,fee_changes_command=pool[reduced]['commands'][0]!=f['commands'][0],
                yaw_delta_deg=float(np.rad2deg(f['yaw_delta'][0])),
                closest_forecast_mm=float(min(forecasts)),planned_strokes=len(f['commands']),
                queue_end_mm=float(1000*np.linalg.norm(end-goal)),
                forecast_mm=float(1000*np.linalg.norm(xy-goal)))


def select(root,direction,split=None,case=None):
    winner = 'V68' if direction=='gain' else 'V46'
    rows,meta = select_pair(root,direction,split,case,bench=robot,priority=priority,
                            rule=winner+' alone passes. '+RULE,extra_terms=('reach_cost_m','fork_cost_m'))
    meta['version'] = 'V68'
    for m in MODES:
        meta[m]['probe'] = first_contact(root,meta,m,rows[m])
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
