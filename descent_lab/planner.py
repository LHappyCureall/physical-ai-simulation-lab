"""V125–128. A contact is committed after risk review and a final visual approach check."""
import numpy as np

from guard_lab import planner as baseline,servo
from guard_lab.planner import WORKERS,warmup
from lateral_lab import planner as lateral
from reserve_lab.servo import Guard
from . import learn,robot,spin,sweep

# Fixed before qualification. Distance in mm. Additional 2 mm for lost poses.
PREDICTED_MIN = 1.2
VISIBLE_MIN = 2.0
HIDDEN_MIN = 4.0
MAX_TIP = .35


def load_models(path=robot.MODEL):
    models = baseline.load_models(path)
    models[2].update(response128=sweep.load(),world128=spin.load(),learn128=learn.load())
    return models


def encoder(q):
    """Only arm joint measurements, no object state or contact labels."""
    from probe_push.franka_ik import hand_jacobian
    return hand_jacobian(q,.155)[0]


def select_servo(mode,k,p):
    if mode=='v46':
        return servo.select(mode,k,p)
    policy = servo.select('full',k,p)
    if k and mode not in ('v124','notip') and p['commands']:
        d = p['descent128']
        r = d['rows'][d['selected']]
        if r['p15']>=.1 and servo.frequency(policy)<30.:
            return Guard(True,bool(p['horizon']['body']))
    return policy


def price(gap,forecast,mode):
    """Reject an unsafe descent even if the previous push solver accepted it."""
    p15,p45 = np.max(forecast['tilt_prob'],axis=0)[1:]
    g = float(min(gap))
    tip = 0. if mode=='notip' else min(.018,.009*p15+.020*p45)
    edge = 0. if mode=='nosweep' else .00060*max(0.,4.-g)
    angular = 0. if mode=='nospin' else .002*forecast['prob']+.00002*min(30.,forecast['spread_deg'])
    geometry = mode!='nosweep' and g<PREDICTED_MIN
    reject = mode!='notip' and p45>=MAX_TIP
    return dict(**forecast,gap_mm=list(map(float,gap)),p15=float(p15),p45=float(p45),
                tip_m=float(tip),edge_m=float(edge),angular_m=float(angular),
                fee_m=float(tip+edge+angular),sweep_block=bool(geometry),
                tip_block=bool(reject),blocked=bool(geometry or reject))


def commit(p,pick,observed,goal,remaining,cache,mode):
    """Synchronize the stateful route cache with any change in contact or body."""
    h = p['horizon']
    d = p['descent128']
    d['selected'] = pick
    if pick is None:
        h.update(selected=None,route='stop')
        h.pop('warning',None)
        p.update(commands=[],predicted=[],reason='descent safety stop',requested_hz=0.)
        cache.update(follow=None,cautious=False)
        return
    pool = h['finalists']
    if d['rows'][pick] is None or d['rows'][pick]['blocked']:
        raise ValueError('Cannot commit a rejected contact')
    # Use the V96 state transition but leave the original verifier flags intact.
    h['finalists'] = [dict(f,feasible=i==pick) for i,f in enumerate(pool)]
    try:
        lateral.select(p,observed,goal,remaining,cache)
    finally:
        h['finalists'] = pool
    h['vector']['selected'] = pool[pick]['generated']
    h['reserve']['selected'] = pool[pick]['early']
    row = d['rows'][pick]
    h['warning'] = dict(radius_deg=row['radius'],tail_prob=row['prob'],source='approach')
    cache['cautious'] = baseline.risk(p)
    p['requested_hz'] = servo.frequency(select_servo(mode,5-remaining,p))


def plan(observed,goal,remaining,models,inferred,mode,history):
    if mode not in (*robot.BLOCKS['ablate'][2],'v124','v46'):
        raise ValueError('Invalid policy')
    p = baseline.plan(observed,goal,remaining,models,inferred,
                      'v46' if mode=='v46' else 'full',history)
    if mode in ('v46','v124') or not history or not p['commands']:
        return p
    h,cache = p['horizon'],models[2]
    pool = h['finalists']
    ids = [i for i,f in enumerate(pool) if f['feasible']]
    candidates = [pool[i] for i in ids]
    mu = p['estimated_friction']
    learn.price(candidates,cache['learn128'],observed,history[0][0],goal,remaining,mu,mode)
    xy = np.array([f['commands'][0][:2] for f in candidates])
    gaps = sweep.assess(xy,cache['response128'],observed,inferred)
    forecasts = []

    def predict(_net,*args):
        return spin.forecast(cache['world128'],*args,history=history,details=forecasts,
                             nospin=mode=='nospin')

    # Use exactly the same target-response guidance as the matched open-loop audit.
    lateral.rotation(cache,candidates,observed,goal,mu,p['estimated_mass'],history[-1][3],
                     inferred,forecast=predict,allow_single=True)
    rows = [None]*len(pool)
    for i,g,f in zip(ids,gaps,forecasts,strict=True):
        row = rows[i] = price(g,f,mode)
        pool[i]['cost_m'] += row['fee_m']
        row['total_m'] = float(pool[i]['cost_m'])
    valid = [i for i in ids if not rows[i]['blocked']]
    pick = min(valid,key=lambda i:rows[i]['total_m'],default=None)
    p['descent128'] = dict(prior=int(h['selected']),proposed=pick,selected=pick,checks=[],rows=rows)
    commit(p,pick,observed,goal,remaining,cache,mode)
    return p


def preflight(p,pose,tick,observed,goal,remaining,models,inferred,mode,history,*,tcp):
    """Use a new image and encoder correction before crossing the tabletop approach plane.

    A withdrawn action can be replaced once from the same physically verified
    queues. A new descent must pass its own sensor check. Missing estimates fall
    back to the last observation with a larger clearance requirement.
    """
    d = p['descent128']
    checks,rows,pool = d['checks'],d['rows'],p['horizon']['finalists']
    i = d['selected']
    if mode in ('v124','novision','v46') or i is None or len(checks)>=2 or (
            checks and (not checks[-1]['retreat'] or tick<=checks[-1]['tick'])):
        raise ValueError('Invalid pre-contact check')
    cache = models[2]
    visible = np.isfinite(pose).all(1)
    fused = np.where(visible[:,None],pose,observed)
    delta = fused[:,:2]-observed[:,:2]
    shift = 1000*np.linalg.norm(delta,axis=1)
    # Bounded extrapolation between the exposure and the closest pass.
    fused[:,:2] += delta*np.minimum(.25,1./np.maximum(shift,1.))[:,None]
    cmd = pool[i]['commands'][0]
    gap = sweep.assess([cmd[:2]],cache['response128'],fused,inferred,tcp=tcp)[0]
    limits = np.where(visible,VISIBLE_MIN,HIDDEN_MIN)
    # A large displacement invalidates the verifier's initial condition.
    stale = bool(np.any(shift>4.))
    retreat = bool(stale or (gap<limits).any())
    nxt = i
    offers = []
    if retreat:
        nxt = None
        if not checks and not stale:
            ids = [j for j,r in enumerate(rows) if r and not r['blocked'] and j!=i]
            if ids:
                xy = np.array([pool[j]['commands'][0][:2] for j in ids])
                alternative = sweep.assess(xy,cache['response128'],fused,inferred)
                for j,g in zip(ids,alternative):
                    # Retrying the same first contact with a different second push cannot help.
                    move = np.linalg.norm(np.subtract(pool[j]['commands'][0][:2],cmd[:2]))
                    if (g>=limits+.5).all() and move>=.004:
                        offers.append(dict(index=j,gap_mm=g.tolist(),cost_m=rows[j]['total_m']))
                if offers:
                    nxt = min(offers,key=lambda f:f['cost_m'])['index']
    checks.append(dict(tick=int(tick),index=i,retreat=retreat,next=nxt,
                       visible=visible.tolist(),shift_mm=shift.tolist(),tcp=list(map(float,tcp)),
                       stale=stale,gap_mm=gap.tolist(),limits_mm=limits.tolist(),offers=offers))
    if retreat:
        commit(p,nxt,observed,goal,remaining,cache,mode)
    return retreat
