"""V173. Convert a confirmed brake prediction into fresh, short contact alternatives."""
import numpy as np
from reach_lab import contact


def propose(state, origin, goal, mu, geometry, event):
    info = dict(request=False, confirmed=False, commands=[])
    hint = (event or {}).get('runout173')
    if not (hint and event.get('stop_latched') and hint['request'] and hint['supported']):
        return info
    info['request'] = True
    p = state[0,:2]
    measured = 1000.*(goal-p)
    prior = np.asarray(hint['xy_mm'])
    gap = np.linalg.norm(measured)
    cosine = float(prior@measured/max(1.e-8,gap*np.linalg.norm(prior)))
    drift = np.linalg.norm(state[1:,:2]-origin[1:,:2],axis=1).max()
    if (not np.isfinite([gap,cosine,drift,hint['amount_mm'],mu,hint['confidence']]).all()
            or not np.isfinite(state).all() or gap<=10. or cosine<.80 or drift>=.019
            or abs(state[0,2]-origin[0,2])>.004 or not .45<=hint['confidence']<=1.
            or not 0.<hint['amount_mm']<=32.):
        return info
    # The independent settled exposure carries at least 70% of the weight.
    residual = measured+.30*hint['confidence']*(prior-measured)
    amount = min(hint['amount_mm'],gap-3.)
    heading = np.arctan2(residual[1],residual[0])
    angles = heading+np.deg2rad([0.,0.,-11.,11.,-22.,22.,-32.,32.])
    offset = np.array([0.,0.,.003,-.003,.006,-.006,.007,-.007])
    travel = .001*amount*np.clip(.94+.6*(mu-.30),.90,1.12)
    cmd,ok = contact.rays(geometry,p,angles,offset,travel*np.array([1.,.80,.94,.94,.90,.90,.82,.82]))
    info.update(confirmed=True,observed_mm=float(gap),cosine=cosine,amount_mm=float(amount),
                commands=cmd[ok][:2].tolist())
    return info
