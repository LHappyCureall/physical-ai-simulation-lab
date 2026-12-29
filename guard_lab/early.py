"""V121–122. First-contact exposure and execution-return pricing for pushes two and three."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from finale_lab import value


DEST = Path(__file__).resolve().parents[1]/'reference/guard/learning'
MODEL = DEST/'weights.npz'
CONTROL = DEST/'control.npz'
OUTPUTS = ('breach','peak_mm','return_value','advantage')
# Use the body and route features common to both budgets. Do not include a
# final-push indicator or any feature from the issued continuation.
FIELDS = (*value.FIELDS[1:-2],'third','neighbor','nominal','max','mean','spread',
          'uncertainty','sweep','tangent','lever','heading','start_response')
PEAK = FIELDS.index('max')
SHAPES = dict(w=(len(FIELDS),32),b=(32,),v=(32,3),c=(3,),
              actor=(len(FIELDS),),center=(len(FIELDS),),calibration=(3,2))


def _load(path):
    with np.load(path,allow_pickle=False) as z:
        if tuple(z['fields'])!=FIELDS or tuple(z['outputs'])!=OUTPUTS:
            raise ValueError('Incompatible early-contact schema')
        net = {k:z[k] for k in SHAPES}
    for k,a in net.items():
        if a.shape!=SHAPES[k] or not np.isfinite(a).all():
            raise ValueError('Invalid early-contact weights')
        a.flags.writeable = False
    if (net['calibration'][:,0]<=0.).any():
        raise ValueError('Nonpositive calibration slope')
    return net


@lru_cache(maxsize=4)
def load(path=MODEL):
    models = dict(full=_load(path),control=_load(Path(path).with_name('control.npz')))
    for k in SHAPES:
        if k!='actor' and not np.array_equal(models['full'][k],models['control'][k]):
            raise ValueError('Control must share the same critic')
    if np.any(models['control']['actor']):
        raise ValueError('The regression-only control must not have a policy residual')
    return models


def features(pool,state,origin,goal,remaining,mu):
    """Only include the first proposed contact, sensed poses and solver predictions."""
    if remaining not in (3,4):
        raise ValueError('Expected a second or third push')
    cmd = np.array([f['commands'][0] for f in pool])
    end = np.array([f['path'][0] for f in pool])
    # The V117 geometric block has no dependence on budget after removing
    # 'last', 'last_miss' and 'last_margin'. Use its non-terminal form.
    geom = value.features(state,origin,goal,2,mu,cmd,end)[:,1:-2]
    other = np.array([bool(f['body']) for f in pool])
    raw = np.array([[row[0] for row in f['raw_peaks_mm']] for f in pool])/20.
    sigma = np.array([f['sigma_mm'] for f in pool])/10.
    step = cmd[:,2:4]-cmd[:,:2]
    length = np.linalg.norm(step,axis=1)
    axis = step/length.clip(.001)[:,None]
    side = np.column_stack((-axis[:,1],axis[:,0]))
    start = np.asarray(state)[0,:2]
    neighbors = np.asarray(state)[1:,:2]
    along = axis@(neighbors-start).T
    # Distance between a likely target sweep and the nearest neighbor.
    advance = ((end[:,0,:2]-start)*axis).sum(1).clip(0.)
    sweep = (neighbors-start)-along.clip(0.,advance[:,None])[:,:,None]*axis[:,None]
    closest = np.linalg.norm(sweep,axis=2).min(1)
    tangent = abs(side@(neighbors-start).T).min(1)
    lever = ((start-cmd[:,:2])*side).sum(1)
    x,y,z,w = np.asarray(state)[0,3:7]
    theta = np.arctan2(2.*(x*y+w*z),1.-2.*(y*y+z*z))
    heading = np.cos(4.*(np.arctan2(axis[:,1],axis[:,0])-theta))
    shift = np.linalg.norm(start-np.asarray(origin)[0,:2])
    one = np.ones(len(pool))
    features = np.column_stack((geom,one*(remaining==3),other,raw[:,0],raw.max(1),
        raw.mean(1),np.ptp(raw,axis=1),sigma,(closest-.075)/.025,
        (tangent-.065)/.04,lever/.025,heading,one*shift/.04))
    if features.shape!=(len(pool),len(FIELDS)) or not np.isfinite(features).all():
        raise ValueError('Invalid early-contact features')
    return features.clip(-4.,4.)


def raw_predictions(net,x):
    h = np.tanh(x@net['w']+net['b'])
    p = h@net['v']+net['c']
    p[:,1] += x[:,PEAK]
    return h,p


def sigmoid(a):
    return 1./(1.+np.exp(-a.clip(-40.,40.)))


def forward(net,x):
    p = raw_predictions(net,x)[1]
    p = p*net['calibration'][:,0]+net['calibration'][:,1]
    return dict(breach=sigmoid(p[:,0]),peak_mm=np.maximum(0.,p[:,1]*20.),
                return_value=p[:,2],advantage=np.tanh((x-net['center'])@net['actor']))


def predict(net,pool,state,origin,goal,remaining,mu):
    if not pool:
        return {k:np.empty(0) for k in OUTPUTS}
    return forward(net,features(pool,state,origin,goal,remaining,mu))


def cost(pred):
    """Return meters. Safer moves earn a credit. The hard admissibility check is unchanged."""
    fee = (32.*(pred['breach']-.10)+.5*np.maximum(0.,pred['peak_mm']-14.)
           -7.*pred['return_value']-6.*pred['advantage'])
    return .001*np.clip(fee,-16.,16.)


def price(pool,net,state,origin,goal,remaining,mu,mode):
    if not pool or remaining not in (3,4):
        return
    pred = predict(net['control' if mode=='nopair' else 'full'],pool,state,origin,goal,remaining,mu)
    fee = cost(pred) if mode!='noearly' else np.zeros(len(pool))
    for i,candidate in enumerate(pool):
        record = {k:float(v[i]) for k,v in pred.items()}
        alarm = mode!='noearly' and (record['breach']>=.20 or record['peak_mm']>=17.)
        candidate['early124'] = dict(**record,fee_m=float(fee[i]),alarm=alarm)
        candidate['cost_m'] += float(fee[i])
