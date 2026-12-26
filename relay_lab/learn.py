"""V91–V92. Bounded fourth-stroke handoff and execution-return terms for V46 MPC."""
from pathlib import Path

import numpy as np


DEST = Path(__file__).resolve().parents[1]/'reference/relay/learning'
MODEL = DEST/'weights.npz'
FIELDS = ('fourth','miss','after','residual','near_hit','hit_mass','moves_neighbor',
          'risk','viability','sigma','peak','spread','drift','drive','alignment',
          'advance','lateral','distance_to_neighbor','goal_gap','followup','mu','mass')
HIDDEN = 24
SHAPES = dict(w=(len(FIELDS),HIDDEN),b=(HIDDEN,),v=(HIDDEN,2),c=(2,))
# Maximum amplitude about the feasible mean, in meters.
REACH = .003
RETURN = .004


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if tuple(data['fields'])!=FIELDS:
            raise ValueError('Wrong endgame inputs')
        net = {k:data[k] for k in SHAPES}
    if any(net[k].shape!=shape or not np.isfinite(net[k]).all() for k,shape in SHAPES.items()):
        raise ValueError('Invalid endgame weights')
    return net


def features(pool,observed,origin,goal,remaining,mu,mass):
    """RGB-D state, proposals and solver outputs available before the push."""
    items = np.array([[r['predicted_hit_mass'],r['body']!=0,r['risk'],r['q'],r['sigma_mm'],
                       len(r['commands'])>1] for r in pool])
    commands = np.array([r['commands'][0] for r in pool])
    after = np.array([r['path'][0] for r in pool])
    final = np.array([r['path'][-1][0][:2] for r in pool])
    peak = np.array([[p[0] for p in r['raw_peaks_mm']] for r in pool])
    axis = goal-observed[0,:2]
    miss = np.linalg.norm(axis)
    unit = axis/max(miss,.001)
    drive = commands[:,2:4]-commands[:,:2]
    length = np.linalg.norm(drive,axis=1)
    shift = after[:,0,:2]-observed[0,:2]
    first = np.linalg.norm(after[:,0,:2]-goal,axis=1)
    last = np.linalg.norm(final-goal,axis=1)
    drift = np.linalg.norm(observed[1:,:2]-origin[1:,:2],axis=1).max()
    near = np.linalg.norm(after[:,1:,:2]-after[:,:1,:2],axis=2).min(1)
    gap = np.linalg.norm(after[:,1:,:2]-goal,axis=2).min(1)
    one = np.ones(len(pool))
    x = np.column_stack((one*(remaining==2),one*miss/.05,first/.025,last/.025,
                         (first-.010).clip(-.010,.010)/.010,items[:,:4],items[:,4]/5.,
                         peak.max(1)/20.,np.ptp(peak,axis=1)/10.,one*drift/.020,length/.080,
                         (drive@unit)/length.clip(.001),(shift@unit)/.040,
                         abs(shift@np.array([-unit[1],unit[0]]))/.025,
                         (near-.09)/.05,(gap-.09)/.05,items[:,5],
                         one*(mu-.32)/.15,one*(mass-.2)/.15))
    if not np.isfinite(x).all() or x.shape[1]!=len(FIELDS):
        raise ValueError('Invalid endgame features')
    return x.clip(-3.,3.)


def forward(net,x):
    hidden = np.tanh(x@net['w']+net['b'])
    y = hidden@net['v']+net['c']
    y[:,0] = 1./(1.+np.exp(-y[:,0].clip(-35.,35.)))
    return hidden,y


def predict(net,pool,observed,origin,goal,remaining,mu,mass):
    """Costs in meters. Column zero values a safe handoff, one values realized return."""
    result = np.zeros((len(pool),2))
    ids = [i for i,r in enumerate(pool) if r['feasible']]
    if remaining not in (1,2) or len(ids)<2:
        return result
    x = features([pool[j] for j in ids],observed,origin,goal,remaining,mu,mass)
    _,scores = forward(net,x)
    advantage = scores-scores.mean(0)
    if remaining==2:
        result[ids,0] = -REACH*advantage[:,0]
    result[ids,1] = -RETURN*advantage[:,1].clip(-1.,1.)
    return result
