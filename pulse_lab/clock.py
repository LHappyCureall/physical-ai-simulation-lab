"""V170. Place an existing second-push image budget where contact is most informative."""
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reference/pulse/clock'
TICKS = np.arange(180)
# A camera exposure at t is taken before the control at t. An impulse
# during the preceding physics step is first observable in this exposure.
DELAY = TICKS[:,None]-TICKS[None,:]
VALUE = np.where(DELAY>=0, np.exp(-DELAY/6.), 0.)


@lru_cache(maxsize=1)
def load():
    with np.load(ROOT/'clock.npz',allow_pickle=False) as archive:
        return dict(archive)


def features(cmd,plan):
    u = np.asarray(cmd[2:4])-cmd[:2]
    length = np.linalg.norm(u)
    if not 0.<length<1. or not np.isfinite(cmd).all():
        raise ValueError('Malformed command')
    x = np.r_[length/.025,cmd[4]/.04,u/length,plan['estimated_mass']/.1,
              plan['estimated_friction']/.10,3.*bool(plan['horizon']['body'])]
    if not np.isfinite(x).all():
        raise ValueError('Missing probe estimates')
    return x


def distribution(model,x):
    dist = np.sum((model['x']-x)**2,axis=1)
    order = np.argsort(dist,kind='stable')[:int(model['neighbors'])]
    weights = 1./(.15+dist[order])
    return (weights/weights.sum())@model['activity'][order]


def allocate(times,extra,cmd,plan,*,model=None):
    """Maximize expected timely coverage. Keep every base sample and all fallback slots."""
    if not extra:
        return set()
    fixed = set(map(int,times))
    spare = set(map(int,extra))
    end = min(len(TICKS),round(240*(cmd[4]+.16)))
    if (not fixed or fixed & spare or min(fixed|spare)<0 or max(fixed|spare)>=end
            or min(np.diff(sorted(fixed|spare)))<4):
        raise ValueError('Invalid starting clock')
    p = distribution(load() if model is None else model,features(cmd,plan))
    best = VALUE[sorted(fixed)].max(axis=0)
    # Use the original 4-tick grid. Late redundant slots can move before
    # the first nominal image without changing the overall frame count.
    pool = sorted((set(range(32,end,4))|spare)-fixed)
    selected = set()
    for _ in range(len(spare)):
        allowed = [t for t in pool if all(abs(t-a)>=4 for a in fixed|selected)]
        if not allowed:
            return spare
        gain = np.maximum(0.,VALUE[allowed]-best)@p
        tick = allowed[int(np.argmax(gain))]
        best = np.maximum(best,VALUE[tick])
        selected.add(tick)
    return selected
