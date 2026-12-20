"""Select and re-render paired V64 Franka state traces without stepping the simulator."""
import sys

import numpy as np

from budget_render import main,select as select_pair
from clearance_lab import robot
from continual_render import MODES

ORDER = (' Order by case number, then low, high, west and east within each priority.')
RULES = {
    'gain': ('V64 passes and V46 fails. Prefer a revised probe with descent contact on V46 '
             'and none on V64, then a revised probe, then any such gain.'+ORDER),
    'loss': ('V46 passes and V64 fails. Prefer a fourth or fifth push after both arms were '
             'short of success and inside the drift limit at push three, then any fourth '
             'or fifth V64 push, then any such loss.'+ORDER),
}


def first_contact(root,report,m,row):
    fn = root/'paired'/report['split']/f"{m}-{report['case']:03d}.npz"
    end = row['ticks'][1]
    descent = row['phase'][:end]==1
    with np.load(fn,allow_pickle=False) as z:
        j = z['paddle'][:end].astype(float)
    if j.shape!=(end,3) or not np.isfinite(j).all() or (j<0.).any() or not descent.any():
        raise ValueError('Unknown probe contact history')
    contact = np.flatnonzero(descent & (j>1.e-7).any(1))
    return dict(on_descent=bool(len(contact)),first_tick=int(contact[0]) if len(contact) else None,
                descent_Ns=float(j[descent].sum()),
                target_Ns=float(j[:,0].sum()),target_shift_mm=float(1000*np.linalg.norm(
                    row['state'][end,0,:2].astype(float)-row['state'][0,0,:2])))


def priority(root,direction,rows,report):
    """Lower values rank first. Only matched pairs with the requested outcome reach here."""
    if direction=='gain':
        if not rows['full']['log']['plans'][0]['clearance']['modified']:
            return 2
        a,b = (first_contact(root,report,m,rows[m])['on_descent'] for m in MODES)
        return 0 if a and not b else 1
    if len(rows['full']['actions'])<4:
        return 2
    for row in rows.values():
        if len(row['actions'])<4:
            return 1
        t = row['ticks'][3]
        if row['miss'][t]<=10. or row['peak'][t]>20.:
            return 1
    return 0


def select(root,direction,split=None,case=None):
    rows,meta = select_pair(root,direction,split,case,bench=robot,priority=priority,
                            rule=RULES[direction],extra_terms=('reach_cost_m',))
    meta['version'] = 'V64'
    plans = rows['full']['log']['plans']
    for m in MODES:
        meta[m]['probe'] = first_contact(root,meta,m,rows[m])
    c = meta['clearance'] = plans[0]['clearance']
    executed = rows['full']['actions'][0].tolist()
    if (not c['accepted'] or c['modified']!=(c['original']!=executed)
            or not c['after_mm']>=c['margin_mm'] or c['margin_mm']!=8.):
        raise ValueError('Unverified V61 approach')
    if c['modified']:
        meta['changes'].insert(0,dict(push=1,tick=0,original=c['original'],executed=executed,
                                      original_body=0,executed_body=0))
    for stage,p in zip(meta['full']['stages'][1:],plans[1:]):
        h = p['horizon']
        f = h['finalists'][h['selected']]
        if not 0.<=f['reach']<=1. or h['extra_rays']<0:
            raise ValueError('Invalid V64 contact or reachability score')
        stage.update(reach=f['reach'],rays=h['extra_rays'])
    return rows,meta


if __name__=='__main__':
    sys.exit(main(selector=select,bench=robot,description=__doc__))
