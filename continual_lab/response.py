"""Small event-conditioned model used in the Franka control loop. Only NumPy at deployment."""
import numpy as np

from reach_lab.residual import wrap, yaw

N_IN, HIDDEN = 26, 32
SCALE = np.array([.004,.004,np.deg2rad(8.)])
SHAPES = dict(w=(N_IN,HIDDEN), b=(HIDDEN,), v=(HIDDEN,12), c=(12,))
VARIANTS = ('full','noreplay')


def events(contact):
    """Rising edges of each target-neighbor impulse channel inside this stroke."""
    x = contact[:,0,1:]
    if x.ndim!=2 or not len(x) or x.shape[1]!=2 or not np.isfinite(x).all():
        raise ValueError('Expected target-neighbor impulse history')
    return min(2,int(np.sum(np.diff((x>1.e-7).astype(np.int8),axis=0,prepend=0)>0)))


def features(start,cmd,end,mu,mass,previous_impulse):
    """Vectorized over candidates. No future observations or true properties."""
    d = cmd[:,2:4]-cmd[:,:2]
    length = np.linalg.norm(d,axis=1)
    a = d/np.maximum(length[:,None],1.e-8)
    b = np.stack([-a[:,1],a[:,0]],1)
    basis = np.stack([a,b],1)
    project = lambda v: np.einsum('nij,nj->ni',basis,v)
    movement = project(end[:,0,:2]-start[0,:2])
    offset = project(cmd[:,:2]-start[0,:2])
    angle = yaw(start[0])-np.arctan2(a[:,1],a[:,0])
    turn = wrap(yaw(end[:,0])-yaw(start[0]))
    delta = end[:,1:,:2]-end[:,0:1,:2]
    near = 1+np.argmin(np.linalg.norm(delta,axis=-1),axis=1)
    idx = np.arange(len(d))
    neigh = end[idx,near]
    old = start[near]
    initial = project(old[:,:2]-start[0,:2])
    final = project(neigh[:,:2]-end[:,0,:2])
    other = project(neigh[:,:2]-old[:,:2])
    other_turn = wrap(yaw(neigh)-yaw(old))
    same = lambda f: np.full(len(d),f,dtype=float)
    x = np.stack([(length-.08)/.04,(cmd[:,4]-.43)/.05,a[:,1],
        offset[:,0]/.035,offset[:,1]/.022,movement[:,0]/.05,movement[:,1]/.012,
        np.sin(angle),np.cos(angle),np.sin(2*angle),np.cos(2*angle),turn/.5,abs(turn)/.5,
        initial[:,0]/.08,initial[:,1]/.06,final[:,0]/.06,final[:,1]/.06,
        (np.linalg.norm(final,axis=1)-.055)/.02,other[:,0]/.010,other[:,1]/.010,
        np.linalg.norm(other,axis=1)/.01,other_turn/.3,abs(other_turn)/.3,
        same((mu-.30)/.13),same((mass-.22)/.09),same(previous_impulse/.15)],axis=1)
    if x.shape!=(len(cmd),N_IN) or not np.isfinite(x).all():
        raise ValueError('Invalid pre-action features')
    return x.clip(-3.,3.),basis


def forward(w,x):
    h = np.tanh(x@w['w']+w['b'])
    out = h@w['v']+w['c']
    logits = out[:,:3]
    p = np.exp(logits-logits.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    return h,p,out[:,3:].reshape(-1,3,3)


def predict(w,x,basis,mode):
    if mode not in ('full','noevent','norotation','noreplay'):
        raise ValueError('Unknown planner variant')
    _,p,heads = forward(w,x)
    if mode=='noevent':
        p = np.broadcast_to(w['prior'],p.shape)
    delta = (p[:,:,None]*heads).sum(1).clip(-1.,1.)*SCALE
    if mode=='norotation':
        delta[:,2] = 0.
    delta[:,:2] = np.einsum('nji,nj->ni',basis,delta[:,:2])
    return p,delta


def load(path):
    results = {}
    with np.load(path,allow_pickle=False) as z:
        for variant in VARIANTS:
            params = {}
            for name,shape in dict(**SHAPES,prior=(3,)).items():
                a = z[variant+'_'+name]
                if a.shape!=shape or not np.isfinite(a).all():
                    raise ValueError('Invalid V51 checkpoint')
                a.flags.writeable = False
                params[name] = a
            if (params['prior']<=0.).any() or not np.isclose(params['prior'].sum(),1.):
                raise ValueError('Invalid event prior')
            results[variant] = params
    return results
