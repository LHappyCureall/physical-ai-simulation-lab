"""V137. Predict a complete commanded stroke from the last registered scene."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reference/phase/contact'
MODEL = ROOT/'weights.npz'
# A linear-in-contact prior. Physical residuals learn when each body starts and stops.
PRIOR = np.array([.1,.55,1.,1.,1.])[:,None,None]
SCALE = np.r_[np.tile([10.,10.,5.,5.,5.,5.],5),[3.,6.,6.,6.]]
WIDTH = 48
ENSEMBLE = 4


def norm(x):
    return np.sqrt(np.square(x).sum(-1))


def segment(point,start,end):
    """Minimum distance to the finite segment. Degenerate guide motion is valid."""
    d = end-start
    u = np.clip(((point-start)*d).sum(-1)/np.maximum(1.e-10,(d*d).sum(-1)),0.,1.)
    return norm(point-start-u[...,None]*d)


def features(observed,initial,goal,remaining,mu,mass,history,candidates):
    """Use the first proposed action and nominal first pose, never the selected outcome."""
    n = len(candidates)
    if n<1 or not 1<=remaining<=4 or len(history)!=5-remaining:
        raise ValueError('Expected a post-probe search')
    xy = np.asarray(observed,dtype=float)[:,:2]
    reset = np.asarray(initial,dtype=float)[:,:2]
    u = np.array([c['commands'][0] for c in candidates],float)
    body = np.array([c['body'] for c in candidates],int)
    poses = np.array([c['path'][0] for c in candidates],float)
    if u.shape!=(n,5) or poses.shape!=(n,3,7) or not np.isin(body,[0,1,2]).all():
        raise ValueError('Missing first-action geometry')
    start,end = u[:,:2],u[:,2:4]
    forward = end-start
    length = norm(forward)
    if np.any(length<.001) or np.any(u[:,4]<=0.):
        raise ValueError('Invalid contact command')
    forward /= length[:,None]
    side = forward[:,::-1]*[-1.,1.]
    axes = np.stack([forward,side],axis=2)
    nominal = poses[:,:,:2]
    drift = 1000.*(xy[1:]-reset[1:])
    shifted = 1000.*(nominal[:,1:]-reset[1:])
    peak = np.full(n,norm(drift).max())
    guide = norm(shifted).max(1)
    previous,command,_,impulse = history[-1]
    command = np.asarray(command)
    delta = 1000.*(xy-np.asarray(previous)[:,:2])
    q = observed[:,3:7]
    x,y,z,w = q.T
    # Project yaw axes into the world without a wrap discontinuity.
    orientation = np.stack([1.-2.*(y*y+z*z),2.*(x*y+w*z)],axis=1)
    fixed = np.r_[remaining,float(mu),float(mass),float(impulse),norm(command[2:4]-command[:2]),
                  delta.ravel(),drift.ravel(),orientation.ravel(),xy[:,1],norm(drift),
                  norm(goal-xy[0])]
    gaps = xy[1:]-xy[0]
    near = segment(xy[None,1:],start[:,None],end[:,None])
    predicted_near = segment(xy[None,1:],xy[0],nominal[:,0:1])
    stationary_gap = norm(nominal[:,1:]-nominal[:,0:1])
    contact = (xy[body]-start)[:,None]@axes
    extra = np.column_stack([np.broadcast_to(fixed,(n,len(fixed))),body==1,body==2,
        length,u[:,4],forward,contact[:,0],(gaps@axes).reshape(n,-1),
        ((np.asarray(goal)-end)[:,None]@axes)[:,0],near,predicted_near,stationary_gap,
        (nominal-xy).reshape(n,-1),norm(shifted),peak,guide,np.maximum(guide,peak)])
    base = np.column_stack([(PRIOR[None]*((nominal-xy)*1000.)[:,None]).reshape(n,30),
                            peak,np.maximum(peak,guide),guide,guide])
    if not np.isfinite(extra).all() or not np.isfinite(base).all():
        raise ValueError('Non-finite observed geometry')
    return extra,base


def standardize(x,net):
    return np.clip((x-net['mean'])/net['scale'],-5.,5.)


def forward(net,x):
    """Batched small ensemble. Every output in a row comes from the same first action."""
    first = np.tanh(x@net['W1']+net['b1'])
    second = np.tanh(first@net['W2']+net['b2'])
    return second@net['W3']+net['b3']


def decode(net,x,base):
    values = forward(net,standardize(x,net))
    mean = values.mean(0)
    y = base+mean[:,:-1]*SCALE
    y[:,30:] = np.maximum(y[:,30:],0.)
    # The measured displacement at approach is already known to the planner.
    y[:,30] = np.maximum(y[:,30],base[:,30])
    logit = mean[:,-1]
    spread = np.std(values[:,:,31:34]*SCALE[31:34],axis=0).max(1)
    return y,logit,spread


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as f:
        net = {k:f[k] for k in f.files}
    dim = len(net['mean'])
    shapes = dict(mean=(dim,),scale=(dim,),W1=(ENSEMBLE,dim,WIDTH),
        W2=(ENSEMBLE,WIDTH,WIDTH),W3=(ENSEMBLE,WIDTH,35),
        b1=(ENSEMBLE,1,WIDTH),b2=(ENSEMBLE,1,WIDTH),b3=(ENSEMBLE,1,35))
    if (set(net)!=set(shapes) or (net['scale']<=0.).any() or
            any(net[k].shape!=s or not np.isfinite(net[k]).all() for k,s in shapes.items())):
        raise ValueError('Damaged V137 forecast')
    for a in net.values():
        a.flags.writeable = False
    return net
