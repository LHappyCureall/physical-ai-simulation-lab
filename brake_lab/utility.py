"""V143. Tail-sensitive continuation values and a learned second-stroke preference."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from phase_lab import safe

ROOT = Path(__file__).resolve().parents[1]/'reference/brake/policy'
MODEL = ROOT/'weights.npz'
# Joint return and cost outcomes. Breaches cannot receive the success bonus.
BREACH = np.linspace(-.60,0.,5)
CLEAN = np.r_[BREACH,.65,.80,1.]
GAIN = np.r_[BREACH,CLEAN]
COST = np.r_[np.ones(len(BREACH)),np.zeros(len(CLEAN))]
ALPHA = .25
MIX = .35
AVERSION = .20
PREFERENCE = .12
N_FORK = 7


def softmax(z):
    mass = np.exp(z-z.max(-1,keepdims=True))
    return mass/mass.sum(-1,keepdims=True)


def lower_tail(mass,support,alpha=ALPHA):
    """Probability-weighted mean of the lowest alpha fraction, splitting its last atom."""
    order = np.argsort(support,kind='stable')
    p = mass[...,order]
    weights = np.clip(alpha-(np.cumsum(p,axis=-1)-p),0.,p)
    return (weights@support[order])/alpha


def fork_features(x):
    """Travel relative to the goal, interacted with decision-time context.

    Indices refer to the V137 geometry prefix of phase_lab.safe.features.
    The nominal future is intentionally absent. Physical forks retain the center guide.
    """
    length,goal = x[:,29],x[:,26]
    exertion = (length-goal)/.04
    # A smooth basis so an endpoint perturbation changes the preference continuously.
    c = 2.*np.tanh(exertion/2.)
    clutter = np.hypot(x[:,35],x[:,36])
    return np.column_stack((c,.5*c*c,c*np.tanh((length-.095)/.04),
            c*np.tanh((x[:,1]-.33)/.12),c*np.tanh(abs(x[:,34])/.015),
            c*np.tanh((clutter-.09)/.03),c*np.tanh((goal-.09)/.03)))


def basis(x):
    """Compact distributional features, with the nominal goal error and progress."""
    if x.ndim!=2 or x.shape[1]!=65 or not np.isfinite(x).all():
        raise ValueError('Invalid V138 feature matrix')
    target_motion = np.linalg.norm(x[:,47:49],axis=1)
    neighbor_motion = np.linalg.norm(x[:,49:53].reshape(-1,2,2),axis=2).max(1)
    return np.column_stack((x[:,[0,1,2,3,4,26,27,28,29,31,33,34,55,56,60,61,62]],
            abs(x[:,34]),x[:,41:43].min(1),x[:,43:45].min(1),x[:,45:47].min(1),
            target_motion,neighbor_motion,x[:,29]-x[:,26],
            np.linalg.norm(x[:,58:60],axis=1)))


def logits(net,x):
    z = np.clip((basis(x)-net['mean'])/net['scale'],-4.,4.)
    return net['bias']+z@net['weights']


def values(net,x):
    prior = net['prior']
    dual = float(prior['dual'])
    base_gain,base_prob = safe.values(prior,x)
    mass = softmax(logits(net,x))
    predicted = mass@GAIN
    breach = mass@COST
    mean = predicted-dual*breach
    cvar = lower_tail(mass,GAIN-dual*COST)
    target = (x[:,27]==0.)&(x[:,28]==0.)
    fork = target&(x[:,0]==4.)&(x[:,29]>=.030)
    preference = PREFERENCE*fork*np.tanh(fork_features(x)@net['policy'])
    discount = MIX*AVERSION*np.maximum(mean-cvar,0.)
    gain = np.clip(base_gain+target*(MIX*(predicted-base_gain)-discount+preference),-1.,1.)
    prob = np.clip(base_prob+target*MIX*(breach-base_prob),0.,1.)
    return [dict(gain=float(gain[i]),prob=float(prob[i]),dual=dual,
                 prior=dict(gain=float(base_gain[i]),prob=float(base_prob[i]),dual=dual),
                 expected=float(mean[i]),cvar=float(cvar[i]),fork=bool(fork[i]),
                 preference=float(preference[i]),target=bool(target[i]))
            for i in range(len(x))]


def predict(net,*args):
    if not args[-1]:
        return []
    return values(net,safe.features(*args))


def charge(rl,disable=False):
    """Ablating V143 keeps the original V138 policy and price clipping."""
    return safe.charge(rl['prior'] if disable else rl)


@lru_cache(maxsize=2)
def load(path=MODEL):
    with np.load(path,allow_pickle=False) as f:
        net = {k:f[k] for k in f.files}
    size = len(GAIN)
    shapes = dict(policy=(N_FORK,),weights=(25,size),mean=(25,),scale=(25,),bias=(size,))
    if (set(net)!=set(shapes) or np.any(net['scale']<=0.) or
            any(net[k].shape!=s or not np.isfinite(net[k]).all() for k,s in shapes.items())):
        raise ValueError('Bad V143 distribution or policy')
    for value in net.values():
        value.flags.writeable = False
    return dict(net,prior=safe.load())
