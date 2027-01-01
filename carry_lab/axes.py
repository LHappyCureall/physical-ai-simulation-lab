"""V166. Predict residual travel in the push frame and correct both axes together."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from belief_lab import joint

ROOT = Path(__file__).resolve().parents[1]/'reference/carry/axes'
WEIGHTS = ROOT/'weights.npz'
GRID = np.array([(a,b) for a in (0.,.6,1.2,1.8,2.4,3.) for b in (0.,-.6,.6,-1.2,1.2,-1.8,1.8)])
SHAPES = dict(forward=(joint.NF+6,),left=(joint.NS+6,),blend=(2,),response=(2,2))


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    with np.load(path,allow_pickle=False) as z:
        net = {k:z[k] for k in z.files}
    if set(net)!=set(SHAPES) or any(v.shape!=SHAPES[k] or not np.isfinite(v).all() for k,v in net.items()):
        raise ValueError('Invalid two-axis estimator')
    if np.any((net['blend']<0.)|(net['blend']>1.)):
        raise ValueError('Invalid mixing weight')
    for v in net.values():
        v.flags.writeable = False
    return net


def inputs(sample,remaining):
    x,y,gap,nominal,speed = sample
    old = joint.forecast(joint.load(),sample)
    along,side = (gap-old)/10.
    slip = y[1]
    t = remaining/36.
    # Mirror the signed features while preserving the longitudinal fit.
    a = np.r_[x,old[0]/20.,abs(old[1])/10.,t*abs(side),t*t*speed,side*slip,abs(nominal[1])/20.]
    b = np.r_[y,old[1]/10.,side*abs(along),t*side,t*t*slip,speed*side,slip*abs(along)]
    return np.clip(a,-4.,4.),np.clip(b,-4.,4.),old


def predict(net,sample,remaining):
    x,y,prior = inputs(sample,remaining)
    update = np.array([net['forward']@x,net['left']@y])
    return prior+net['blend']*np.clip(update,-8.,8.)


def solve(error,base,prior,response,remaining,scale):
    """Require progress under weak and strong actuation. Never fight a brake."""
    if (not np.isfinite([*error,*base,*prior,scale,remaining]).all() or
            min(base[0],prior[0])<-.0001 or not 7<=remaining<=42 or
            np.linalg.norm(error)<6. or not 0.<scale<=1.):
        return np.zeros(2),0.
    requests = GRID*scale
    commands = base+requests
    valid = ((commands[:,0]<=5.) & (np.abs(commands[:,1])<=5.) &
             (np.linalg.norm(commands,axis=1)<=6.) &
             ((requests[:,0]==0.) | (error[0]>3.)) &
             ((requests[:,1]==0.) | ((requests[:,1]*error[1]>0.) & (abs(error[1])>3.))))
    effect = (requests@response.T)*min(.9,remaining/22.)
    # The same contact can introduce cross-track motion during a forward correction.
    scenarios = error-effect[:,None,:]*np.array([.55,1.,1.25])[None,:,None]
    loss = np.linalg.norm(scenarios,axis=-1)
    robust = .55*loss.mean(1)+.45*loss.max(1)+.04*np.sum(requests**2,axis=1)
    valid &= loss.max(1)<np.linalg.norm(error)-.025
    if not valid.any():
        return np.zeros(2),0.
    index = int(np.argmin(np.where(valid,robust,np.inf)))
    gain = float(np.linalg.norm(error)-robust[index])
    return (requests[index],gain) if gain>.025 else (np.zeros(2),0.)


def adjust(net,sample,cmd,tick,previous,delta,expert,peak,braked,row,enabled):
    step,gain = np.zeros(2),0.
    forward = side = None
    left = int(240.*cmd[4])-tick
    if sample is not None:
        error = sample[2]-predict(net,sample,left)
        forward,side = map(float,error)
        if (enabled and expert!='guard' and not braked and not row['early_latched']
                and peak<10. and max(row['forecast_mm'],row['early_peak_mm'])<14.
                and sample[4]>=.045 and np.linalg.norm(sample[2]-sample[3])<=25.):
            frame = np.stack(joint.lateral.prior.basis(cmd))
            step,gain = solve(error,1000.*frame@delta,1000.*frame@previous,
                              net['response'],left,.4 if expert=='damped' else 1.)
            if gain:
                delta = delta+.001*step@frame
    row.update(axes_forward_mm=float(step[0]),axes_left_mm=float(step[1]),
               axes_gain_mm=gain,axes_error_forward_mm=forward,axes_error_left_mm=side)
    return delta
