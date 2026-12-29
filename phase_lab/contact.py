"""V138. Predict stroke motion and calibrated probability of a 20 mm neighbor breach."""
from functools import lru_cache
import numpy as np

from . import contact_model
from .contact_model import MODEL

ROOT = MODEL.parents[1]/'risk'
RISK = ROOT/'weights.npz'


def sigmoid(logit):
    return 1./(1.+np.exp(-np.clip(logit,-40.,40.)))


def physical(x):
    """A small second opinion using geometry and first-step nominal motion."""
    # Features from contact_model.features, keyed to the frozen V137 design.
    if x.shape[1]!=58:
        raise ValueError('Wrong contact feature version')
    travel = 1000.*x[:,29]
    nominal = x[:,47:53].reshape(-1,3,2)*1000.
    progress = contact_model.norm(nominal[:,0])
    impulse = contact_model.norm(nominal[:,1:]).max(1)
    distance = x[:,43:45].min(1)*1000.
    lateral = abs(x[:,[36,38]]).min(1)*1000.
    clearance = x[:,41:43].min(1)*1000.
    drift,guide = x[:,55:57].T
    closure = progress*np.clip((90.-distance)/35.,0.,1.)
    return np.column_stack((travel,progress,impulse,drift,guide,guide-drift,
                            distance,lateral,clearance,closure,abs(x[:,34]),x[:,27]+x[:,28]))


def geometry_score(x,net):
    z = np.clip((physical(x)-net['mean'])/net['scale'],-4.,4.)
    return net['weights'][0]+z@net['weights'][1:]


def calibrated(x,logit,net):
    c = net['coef']
    return sigmoid(c[0]+c[1]*logit+c[2]*geometry_score(x,net))


@lru_cache(maxsize=2)
def load(model=MODEL,risk=RISK):
    base = contact_model.load(model)
    with np.load(risk,allow_pickle=False) as f:
        net = {k:f[k] for k in f.files}
    sizes = dict(coef=3,mean=12,scale=12,weights=13)
    if (set(net)!=set(sizes) or (net['coef'][1:]<0.).any() or (net['scale']<=0.).any()
            or any(net[k].shape!=(n,) or not np.isfinite(net[k]).all() for k,n in sizes.items())):
        raise ValueError('Invalid risk calibration')
    for a in net.values():
        a.flags.writeable = False
    return base,net


def predict(net,observed,initial,goal,remaining,mu,mass,history,candidates):
    """Return one JSON-safe forecast per physically verified first command."""
    if not candidates:
        return []
    x,b = contact_model.features(observed,initial,goal,remaining,mu,mass,history,candidates)
    y,logits,spread = contact_model.decode(net[0],x,b)
    raw = sigmoid(logits)
    probability = calibrated(x,logits,net[1])
    trajectories = y[:,:30].reshape(-1,5,3,2)+1000.*observed[:,:2]
    return [dict(approach_mm=float(a),push_mm=float(p),lift_mm=float(l),settle_mm=float(s),
                 peak_mm=float(max(a,p,l,s)),breach=float(probability[i]),breach_raw=float(raw[i]),
                 spread_mm=float(spread[i]),xy_mm=trajectories[i].tolist())
            for i,(a,p,l,s) in enumerate(y[:,30:])]
