"""Second-push predictions of terminal placement, clearance and execution return."""
from pathlib import Path

import numpy as np

from lateral_lab import learn as lateral


DEST = Path(__file__).resolve().parents[1]/'reference/tandem/learning'
MODEL = DEST/'weights.npz'
FIELDS = lateral.FIELDS+('probe_length','left_to_go','end_across','line_gap',
                         'clear_lane','center_distance','near_goal','peak_all','lever')
OUTPUTS = ('probability','longitudinal_mm','lateral_mm','peak_mm','return_value')
HIDDEN = 24
SHAPES = dict(w=(len(FIELDS),HIDDEN),b=(HIDDEN,),v=(HIDDEN,len(OUTPUTS)),c=(len(OUTPUTS),))
JOINT,VALUE = .003,.002
JOINT_WEIGHTS = np.array([-1.,.20,.24,.24])
SCALE = np.array([1.,20.,20.,20.,1.])


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if tuple(data['fields'])!=FIELDS or tuple(data['outputs'])!=OUTPUTS:
            raise ValueError('Wrong controllability schema')
        net = {k:data[k] for k in SHAPES}
    if any(net[k].shape!=shape or not np.isfinite(net[k]).all() for k,shape in SHAPES.items()):
        raise ValueError('Invalid controllability weights')
    return net


def features(pool,observed,origin,goal,remaining,mu,mass):
    """Clearance between predicted neighbor centers and the post-contact route."""
    if remaining!=4:
        raise ValueError('Controllability is defined at push two')
    common = lateral.features(pool,observed,origin,goal,remaining,mu,mass)
    along,cross = lateral.frame(origin,goal)
    pos = np.array([p['path'][0] for p in pool])[:,:,:2]
    to_goal = goal-pos[:,0]
    other = pos[:,1:]-pos[:,:1]
    length2 = (to_goal*to_goal).sum(1).clip(1.e-9)
    fraction = np.einsum('ijk,ik->ij',other,to_goal)/length2[:,None]
    residual = other-fraction.clip(0.,1.)[:,:,None]*to_goal[:,None]
    gap = np.linalg.norm(residual,axis=2)
    peak = np.array([np.max(f['raw_peaks_mm']) for f in pool])
    cmd = np.array([p['commands'][0] for p in pool])
    direction = cmd[:,2:4]-cmd[:,:2]
    distance = observed[0,:2]-cmd[:,:2]
    lever = abs(distance[:,0]*direction[:,1]-distance[:,1]*direction[:,0])
    lever /= np.linalg.norm(direction,axis=1).clip(.001)
    one = np.ones(len(pool))
    x = np.column_stack((common,one*np.linalg.norm(observed[0,:2]-origin[0,:2])/.03,
                         (to_goal@along)/.060,abs(to_goal@cross)/.030,
                         (gap.min(1)-.09)/.050,(gap.max(1)-.09)/.050,
                         (np.linalg.norm(other,axis=2).min(1)-.09)/.05,
                         (np.linalg.norm(pos[:,1:]-goal,axis=2).max(1)-.09)/.05,
                         peak/20.,lever/.04))
    if not np.isfinite(x).all() or x.shape[1]!=len(FIELDS):
        raise ValueError('Invalid candidate features')
    return x.clip(-3.,3.)


def forward(net,x):
    """Outputs use units of 20 mm internally. Softplus enforces unsigned distances."""
    h = np.tanh(x@net['w']+net['b'])
    y = h@net['v']+net['c']
    y[:,0] = 1./(1.+np.exp(-y[:,0].clip(-40.,40.)))
    y[:,1:4] = np.logaddexp(0.,y[:,1:4])
    return h,y


def cost_inputs(y):
    return np.column_stack((y[:,:4]@JOINT_WEIGHTS,-y[:,4]))


def costs(y,feasible):
    out = np.zeros((len(y),2))
    ids = np.flatnonzero(feasible)
    if len(ids)>1:
        terms = cost_inputs(y[ids])
        out[ids] = (terms-terms.mean(0)).clip(-1.,1.)*np.array([JOINT,VALUE])
    return out


def predict(net,pool,observed,origin,goal,remaining,mu,mass,*,diagnostics=False):
    """Joint and return costs in meters, with optional unscaled forecasts for all plans."""
    if remaining!=4 or not pool:
        zero = np.zeros((len(pool),2))
        return (zero,None) if diagnostics else zero
    x = features(pool,observed,origin,goal,remaining,mu,mass)
    _,y = forward(net,x)
    fees = costs(y,[f['feasible'] for f in pool])
    return (fees,y*SCALE) if diagnostics else fees
