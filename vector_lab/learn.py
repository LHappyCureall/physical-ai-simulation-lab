"""V101 conditional density of first contact, signed offset and travel after impact."""
from pathlib import Path

import numpy as np

from reach_lab import contact
from sequence_lab.actions import focus

DEST = Path(__file__).resolve().parents[1]/'reference/vector/learning'
MODEL = DEST/'weights.npz'
FIELDS = ('friction','remaining','cos','sin','advance','across','target_front','target_back',
          'target_left','target_right','near_long','near_across','near_drift','far_long',
          'far_across','far_drift','clearance','side','near_radius','target_yaw_change')
# Components 0..3 act on the target. Components 4..5 move the closest body to the goal.
OTHER = np.array([False]*4+[True]*2)
K = len(OTHER)
SD = np.array([.52,.64,.56])
HIDDEN = 24
SHAPES = dict(w=(len(FIELDS),HIDDEN),b=(HIDDEN,),v=(HIDDEN,4*K),c=(4*K,))
# Deterministic, antithetic samples per mode. Keep the conditional means too.
_NOISE = np.random.default_rng(101).normal(size=(K,6,3))
OFFSETS = np.concatenate((np.zeros((K,1,3)),
                          np.stack((_NOISE,-_NOISE),axis=2).reshape(K,-1,3)),axis=1)


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if tuple(data['fields'])!=FIELDS or not np.array_equal(data['sd'],SD):
            raise ValueError('Wrong contact policy schema')
        net = {k:data[k] for k in SHAPES}
    if any(a.shape!=SHAPES[k] or not np.isfinite(a).all() for k,a in net.items()):
        raise ValueError('Invalid contact policy')
    return net


def context(state,origin,goal,geometry,mu):
    """Use only the same RGB-D geometry and friction estimate available before push two."""
    p = state[:,:2]
    order = np.linalg.norm(p[1:]-goal,axis=1).argsort(kind='stable')+1
    j = int(order[0])
    to_goal = goal-p[0]
    distance = np.linalg.norm(to_goal)
    if distance<1.e-8:
        raise ValueError('Undefined goal direction')
    u = to_goal/distance
    axes = np.array([[u[0],-u[1]],[u[1],u[0]]])
    body = (geometry[0][0]-p[0])@axes
    others = (p[order]-goal)@axes
    shift = p-origin[:,:2]
    near = (geometry[0][j]-p[j])@axes
    nearest = np.linalg.norm(near,axis=1).max()
    path = (p[order]-p[0])@axes
    gap = path.copy()
    gap[:,0] -= gap[:,0].clip(0.,distance)
    d = np.linalg.norm(gap,axis=1)
    turn = 2.*(state[0,5]*origin[0,6]-state[0,6]*origin[0,5])
    x = np.array([(float(mu)-.32)/.15,(distance-.09)/.04,*u,*(shift[0]@axes/.03),
                  body[:,0].max()/.03,-body[:,0].min()/.03,
                  body[:,1].max()/.03,-body[:,1].min()/.03,
                  *np.column_stack((others/.10,np.linalg.norm(shift[order],axis=1)/.01)).ravel(),
                  (d.min()-.09)/.04,np.sign(path[d.argmin(),1]),nearest/.03,abs(turn)])
    # Coordinate scales differ for short obstacle nudges and full target strokes.
    bearing = np.arctan2([u[1],p[j,1]-goal[1]],[u[0],p[j,0]-goal[0]])
    center = np.array([min(.124,distance),.013])
    scale = np.array([[.36,.018,.031],[1.05,.024,.005]])
    if not np.isfinite(x).all():
        raise ValueError('Invalid contact observation')
    return x.clip(-3.,3.),j,bearing,center,scale


def encode(ctx,state,geometry,moves,bodies):
    """Invert a ray at the first intersection with the observed paddle-expanded tiles."""
    _,j,bearing,center,scale = ctx
    y = np.asarray(moves,dtype=float)
    labels = np.asarray(bodies,dtype=int)
    if y.shape!=(len(labels),5) or not np.isin(labels,[0,j]).all():
        raise ValueError('Wrong contact labels')
    other = (labels!=0).astype(int)
    delta = y[:,2:4]-y[:,:2]
    lengths = np.linalg.norm(delta,axis=1)
    u = delta/lengths[:,None]
    starts,ends = contact.intervals(geometry,y[:,:2],u)
    entry = np.where(ends>=0.,starts,np.inf)[np.arange(len(y)),labels].min(axis=1)
    angle = np.arctan2(u[:,1],u[:,0])-bearing[other]
    lever = y[:,:2]-state[labels,:2]
    raw = np.column_stack(((angle+np.pi)%(2.*np.pi)-np.pi,
                           lever[:,1]*u[:,0]-lever[:,0]*u[:,1],lengths-entry-center[other]))
    if not np.isfinite(raw).all() or np.any((entry<0.) | (entry>=lengths)):
        raise ValueError('Action missed designated body')
    return np.column_stack((other,raw/scale[other]))


def forward(net,x):
    h = np.tanh(x@net['w']+net['b'])
    raw = (h@net['v']+net['c']).reshape(-1,K,4)
    logits = raw[:,:,0]
    return h,logits-np.logaddexp.reduce(logits,axis=1,keepdims=True),raw[:,:,1:]


def density(log_weights,means,action):
    """Log density in standardized coordinates before geometric rejection."""
    d = (action[:,None,1:]-means)/SD
    joint = log_weights-.5*np.sum(d*d,axis=2)
    joint = np.where(action[:,:1]==OTHER,joint,-np.inf)
    total = np.logaddexp.reduce(joint,axis=1)
    posterior = np.exp(joint-total[:,None])
    grad = np.concatenate(((posterior-np.exp(log_weights))[:,:,None],
                           posterior[:,:,None]*d/SD),axis=2)
    return total-np.log(np.sqrt(2*np.pi)*SD).sum(),grad.reshape(len(total),-1)


def logp(net,state,origin,goal,geometry,mu,moves,bodies):
    if not len(moves):
        return np.empty(0)
    ctx = context(state,origin,goal,geometry,mu)
    y = encode(ctx,state,geometry,moves,bodies)
    _,w,m = forward(net,ctx[0][None])
    return density(w,m,y)[0]


def propose(net,state,origin,goal,geometry,mu,*,allow_neighbor=True,limit=12):
    """Allocate screened draws by mixture mass. Only the MPC may execute one."""
    if not 0<=limit<=16:
        raise ValueError('Expected at most sixteen draws')
    x,j,bearing,center,scale = context(state,origin,goal,geometry,mu)
    _,w,m = forward(net,x[None])
    commands,labels,priorities = [],[],[]
    for other,body in enumerate((0,j) if allow_neighbor else (0,)):
        ids = np.flatnonzero(OTHER==other)
        sample = m[0,ids,None]+SD*OFFSETS[ids]
        a,b,t = (sample.reshape(-1,3)*scale[other]).T
        angle = bearing[other]+a.clip(-1.46,1.46)
        travel = (center[other]+t).clip(.004,.018 if other else .124)
        offset = b.clip(-.035,.035)
        u,ok = contact.rays(focus(geometry,body),state[body,:2],angle,offset,travel)
        # Rejected rays take no quota. The first surviving ray of each mode
        # gets half a unit of priority offset to encourage diverse contacts.
        mask = ok.reshape(len(ids),-1)
        priority = np.exp(w[0,ids,None]) / np.maximum(.5,mask.cumsum(1)-.5)
        commands.append(u[ok])
        labels.append(np.full(ok.sum(),body,dtype=int))
        priorities.append(priority[mask])
    raw = np.vstack(commands)
    idx = np.argsort(-np.concatenate(priorities),kind='stable')
    if len(idx):
        # Saturation may collapse samples to the very same stroke.
        _,keep = np.unique(raw[idx,:4].round(7),axis=0,return_index=True)
        idx = idx[np.sort(keep)[:limit]]
    return raw[idx],np.concatenate(labels)[idx]
