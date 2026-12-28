"""V110. Estimate learned queue support after the cheap sweep, before shortlisting."""
from pathlib import Path

import numpy as np

from anchor_lab import learn as previous
from anchor_lab.learn import (FIELDS,SD,SHAPES,threshold,value,propose,probability,logit,
                              context,encode,forward,density,logp)

DEST = Path(__file__).resolve().parents[1]/'reference/rescue/learning'
MODEL = DEST/'weights.npz'
SWEEP = ('best_gap','second_gap','best_learned','best_regular','competitive','first_rank',
         'rank_share','learned_spread','regular_spread','close_regular','close_learned')
SUPPORT = previous.SUPPORT+SWEEP
EXTRA = {**previous.EXTRA,'support_w':(len(SUPPORT)+1,)}


def load(path=MODEL):
    with np.load(path,allow_pickle=False) as data:
        if (tuple(data['fields'])!=FIELDS or tuple(data['support'])!=SUPPORT
                or not np.array_equal(data['sd'],SD)):
            raise ValueError('Wrong V110 schema')
        net = {k:data[k] for k in {**SHAPES,**EXTRA}}
    if (any(net[k].shape!=s or not np.isfinite(net[k]).all() for k,s in {**SHAPES,**EXTRA}.items())
            or not 0.<threshold(net)<1.):
        raise ValueError('Invalid proposal checkpoint')
    return net


def sweep_features(scores_mm,generated):
    """The V104+ samplers append their learned rays after the conventional roots."""
    a = np.asarray(scores_mm,dtype=float)
    if (type(generated) is not int or not 0<=generated<=min(16,len(a)) or a.ndim!=1
            or not np.isfinite(a).all() or not len(a)):
        raise ValueError('Malformed pre-admission scores')
    split = len(a)-generated
    left,right = np.sort(a[:split]),np.sort(a[split:])
    if not len(left):
        left = np.array([150.])
    if not len(right):
        right = np.array([150.])
    b,r = left[0],right[0]
    order = np.argsort(a,kind='stable')[:8]
    return np.array([(r-b)/10.,(right[min(1,len(right)-1)]-b)/10.,
                     (r-15.)/10.,(b-15.)/10.,(right<b+6.).sum()/4.,
                     (left<=r).sum()/10.,np.mean(order>=split),
                     (right[len(right)//2]-r)/20.,(left[len(left)//2]-b)/20.,
                     (left<b+4.).sum()/8.,(right<r+4.).sum()/5.]).clip(-3.,3.)


def features(state,origin,goal,geometry,mu,*,scores_mm,generated):
    return np.concatenate([previous.features(state,origin,goal,geometry,mu),
                           sweep_features(scores_mm,generated)])


def support(net,state,origin,goal,geometry,mu,*,scores_mm,generated):
    """Only the pre-screening cost vector and RGB-D state may enter this prediction."""
    if generated==0:
        return 0.
    x = features(state,origin,goal,geometry,mu,scores_mm=scores_mm,generated=generated)
    return float(probability(net,x))
