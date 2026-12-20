"""Budget-aware value and action logits for the V58–V59 Franka planner."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'reference/budget'
WIDTH, HIDDEN = 35, 32
SHAPES = dict(w=(WIDTH, HIDDEN), b=(HIDDEN,), v=(HIDDEN, 2), c=(2,))


def features(observed, origin, goal, remaining, pool):
    """The candidate path is its nominal forecast at the time of ranking."""
    s, initial, g = (np.asarray(v, float) for v in (observed, origin, goal))
    if not 1 <= remaining <= 4:
        raise ValueError('Expected 1 to 4 remaining strokes after the probe')
    if not pool:
        return np.empty((0, WIDTH))
    start = s[0, :2]
    axis = g-start
    miss = np.linalg.norm(axis)
    axis /= max(miss, 1.e-9)
    normal = np.array([-axis[1], axis[0]])
    def norm(x):
        return np.linalg.norm(x, axis=-1)
    def constant(x):
        return np.full(len(pool), x)
    u = np.array([r['commands'][0] for r in pool])
    ray = u[:, 2:4]-u[:, :2]
    length = norm(ray)
    ray /= np.maximum(length[:, None], 1.e-9)
    offset = u[:, :2]-start
    first = np.array([r['path'][0] for r in pool])
    last = np.array([r['path'][-1] for r in pool])
    first_dist = norm(first[:, 0, :2]-g)
    last_dist = norm(last[:, 0, :2]-g)
    move = np.array([float(r['body'] != 0) for r in pool])
    peak = np.array([r['peak_mm'] for r in pool])*.001
    prefix = np.array([max(lane[0] for lane in r['raw_peaks_mm']) for r in pool])*.001
    drift = norm(s[1:, :2]-initial[1:, :2]).max()
    next_drift = norm(first[:, 1:, :2]-initial[None, 1:, :2]).max(1)
    near = norm(first[:, 1:, :2]-first[:, 0:1, :2]).min(1)
    late = float(remaining <= 2)
    finish = float(remaining == 1)
    gain = (miss-first_dist)/.04
    proximity = np.clip((.018-first_dist)/.012, 0., 1.)
    values = [constant(remaining/4.), constant(late), constant(finish),
              constant(miss/.08), constant(miss/(.025*remaining)), constant(drift/.02),
              move, move*late, move*finish, gain, gain*late, gain*finish, first_dist/.05,
              proximity, proximity*late, last_dist/.05, np.maximum(last_dist-.010, 0.)/.03,
              (first_dist-last_dist)/.04, (first[:, 0, :2]-g)@axis/.04,
              np.abs((first[:, 0, :2]-g)@normal)/.02, next_drift/.02, (near-.06)/.02,
              prefix/.02, peak/.02, np.maximum(prefix-.014, 0.)/.006,
              np.array([r['q'] for r in pool]), np.array([r['risk'] for r in pool]),
              np.array([r['predicted_hit_mass'] for r in pool]),
              np.array([len(r['commands']) for r in pool])/remaining,
              length/.08, ray@axis, ray@normal, (offset*ray).sum(1)/.04,
              (offset[:, 0]*ray[:, 1]-offset[:, 1]*ray[:, 0])/.02, (u[:, 4]-.43)/.05]
    x = np.column_stack(values)
    if x.shape != (len(pool), WIDTH) or not np.isfinite(x).all():
        raise ValueError('Invalid pre-action budget features')
    return x.clip(-3., 3.)


def forward(net, x):
    hidden = np.tanh(x@net['w']+net['b'])
    return hidden, hidden@net['v']+net['c']


def infer(nets, observed, origin, goal, remaining, pool):
    """Return one discounted action value and one policy logit per finalist."""
    return forward(nets, features(observed, origin, goal, remaining, pool))[1]


def load(path):
    path = Path(path)
    if path.is_dir():
        path /= 'weights.npz'
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(SHAPES):
            raise ValueError('Unexpected budget checkpoint')
        net = {k: z[k] for k in SHAPES}
    for k, v in net.items():
        if v.shape != SHAPES[k] or not np.isfinite(v).all() or v.dtype.kind != 'f':
            raise ValueError('Invalid budget parameter '+k)
        v.flags.writeable = False
    return net
