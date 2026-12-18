"""Score identical force schedules. Ground truth is only used for metrics and feedback."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from .ensemble import candidates, paths
from .events import event_masks
from .protocol import HZ, LIMIT, SPLITS, sample
from .rollout import error, read, rollout, weights

SPLIT_NAMES = ('test', 'rapid', 'crowded')
COMPARISONS = [('analytic', 'learned'), ('nominal', 'learned'), ('smoothed', 'learned'),
               ('learned', 'ensemble'), ('median', 'ensemble'), ('learned', 'feedback'),
               ('learned', 'projected'), ('ensemble', 'projected')]


def project(points, attrs):
    """Repair point forecasts independently at each time, without feeding them back."""
    b, t, n, _ = points.shape
    p = points.copy().reshape(b*t, n, 2)
    r = attrs[:, :, 1].repeat(t, axis=0)
    wall = (LIMIT-r)[..., None]
    i, j = np.triu_indices(n, 1)
    rows = np.arange(len(p))
    for _ in range(24):
        if not len(rows):
            break
        q = np.clip(p[rows], -wall[rows], wall[rows])
        p[rows] = q
        v = q[:, i]-q[:, j]
        norm = np.sqrt((v*v).sum(-1))
        delta = r[rows][:, i]+r[rows][:, j]-norm
        l, k = np.where(delta > 1.e-5)
        direction = v[l, k]/np.maximum(norm[l, k, None], 1.e-10)
        direction[norm[l, k] < 1.e-10] = [1., 0.]
        offset = .5*delta[l, k, None]*direction
        np.add.at(p, (rows[l], i[k]), offset)
        np.add.at(p, (rows[l], j[k]), -offset)
        rows = rows[np.unique(l)]
    np.clip(p, -wall, wall, out=p)
    return p.reshape(points.shape)


def blend(x, choices, model):
    for k in (0, 2, 4):
        x = x @ model[f'{k}.weight'].T + model[f'{k}.bias']
        if k != 4:
            x = np.tanh(x)
    w = np.exp(x-x.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (choices*w[..., None]).sum(-2)


def predict(initial, attrs, actions, models):
    """No access to reference observations beyond time zero."""
    contact, mix = models
    pred = {method: rollout(initial, attrs, actions, method)[..., :2] for method in ('analytic', 'nominal')}
    pred['learned'] = rollout(initial, attrs, actions, contact)[..., :2]
    b, _, n, _ = actions.shape
    # Known offline plan, equal total impulse in each block. No future measured states.
    avg = actions.reshape(b, -1, 12, n, 2).astype(float).mean(2).astype('f')
    pred['smoothed'] = rollout(initial, attrs, avg.repeat(12, axis=1), contact)[..., :2]
    pred['median'] = np.empty_like(pred['learned'])
    pred['ensemble'] = np.empty_like(pred['learned'])
    for l in range(0, b, 16):
        sl = slice(l, l+16)
        forecast = paths(initial[sl], attrs[sl], actions[sl], contact)
        x, y = candidates(forecast)
        pred['median'][sl] = y[..., 2, :]
        pred['ensemble'][sl] = blend(x, y, mix)
    for name in ('ensemble', 'median'):
        pred[name][:, 0] = initial[..., :2]
    pred['projected'] = project(pred['ensemble'], attrs)
    return pred


def feedback(state, attrs, actions, model):
    rng = np.random.default_rng(13451)
    obs = {t: state[:, t]+rng.normal(size=state[:, t].shape)*[.0002, .0002, .005, .005]
           for t in range(HZ, actions.shape[1], HZ)}
    return rollout(state[:, 0], attrs, actions, model, obs)[..., :2]


def windows(e, mask):
    """Means for full one-second windows, one vote per eligible world."""
    b, t = e.shape
    cum = np.pad(np.cumsum(e, axis=1), ((0, 0), (1, 0)))
    vals = (cum[:, HZ:]-cum[:, :-HZ])/HZ
    valid = mask[:, :t-HZ+1]
    count = valid.sum(1)
    return (vals*valid).sum(1)/np.maximum(count, 1), count


def overlap(p, a):
    """Fraction of future ticks with any pair interpenetrating by more than 5 mm."""
    i, j = np.triu_indices(a.shape[1], 1)
    d = np.linalg.norm(p[:, 1:, i, :2]-p[:, 1:, j, :2], axis=-1)
    return float((d < a[:, None, i, 1]+a[:, None, j, 1]-.005).any(-1).mean())


def paired(diff):
    diff = np.asarray(diff)
    rng = np.random.default_rng(13017)
    values = diff[rng.integers(len(diff), size=(5000, len(diff)))].mean(1)
    return dict(n=len(diff), mean_mm=float(diff.mean()), ci95_mm=np.percentile(values, [2.5, 97.5]).tolist(),
                wins=int((diff > 0).sum()))


def score(state, attrs, actions, pred):
    masks = event_masks(state, attrs, actions)
    result = dict(worlds=len(state), bodies=attrs.shape[1], reference_overlap=overlap(state, attrs),
                  events={}, methods={}, gains={})
    world = {}
    for name, p in pred.items():
        e = error(state, p)
        by_world = dict(path=e.mean(1), end=e[:, -1])
        entry = dict(path_mm=float(e.mean()), end_mm=float(e[:, -1].mean()),
                     p95_world_path_mm=float(np.percentile(by_world['path'], 95)),
                     overlap=overlap(p, attrs), curve_mm=e.mean(0).round(6).tolist(), events={})
        for kind, mask in masks.items():
            values, count = windows(e, mask)
            use = count > 0
            result['events'][kind] = dict(ticks=int(mask.sum()), eligible_ticks=int(count.sum()),
                                           eligible_worlds=int(use.sum()))
            if use.any():
                by_world[kind] = values[use]
                entry['events'][kind] = float(values[use].mean())
        world[name] = by_world
        result['methods'][name] = entry
    for first, second in COMPARISONS:
        result['gains'][f'{first}_minus_{second}'] = {
            k: paired(values-world[second][k]) for k, values in world[first].items()}
    result['world_path_mm'] = {name: values['path'].round(6).tolist() for name, values in world.items()}
    return result, masks


def validate(source, split):
    meta = json.loads((source/'manifest.json').read_text())
    if meta['smoke'] or meta['physics_hz'] != HZ:
        raise ValueError('Wrong dataset')
    path = source/f'{split}.npz'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != meta['files'][path.name]['sha256']:
            raise ValueError('Bad trajectory digest')
    s, a, f = read(path)
    initial, expected_a, expected_f = sample(split)
    w, n, ticks = SPLITS[split]
    if s.shape != (w, ticks+1, n, 4):
        raise ValueError(s.shape)
    np.testing.assert_allclose(s[:, 0], initial, atol=2e-6)
    np.testing.assert_allclose(a, expected_a, rtol=1e-6)
    np.testing.assert_allclose(f, expected_f, atol=1e-6)
    return s, a, f


def example_ids(metrics):
    # Illustrate the distribution of single-trajectory misses, including the failure.
    order = np.argsort(metrics['world_path_mm']['learned'], kind='stable')
    return order[[0, len(order)//2, 9*len(order)//10, -1]]


def examples(split, s, a, f, pred, metrics, masks):
    ids = example_ids(metrics)
    n = a.shape[1]
    def pad(data):
        shape = list(data.shape)
        shape[-2] = 6
        out = np.zeros(shape, data.dtype)
        out[..., :n, :] = data
        return out
    records = dict(ids=np.array([f'{split}-{i:03d}' for i in ids]), n=np.full(len(ids), n),
                   attrs=pad(a[ids]), truth=pad(s[ids, ::4, :, :2]), actions=pad(f[ids, ::4]),
                   events=np.stack([masks[k][ids].reshape(len(ids), -1, 4).any(2)
                                    for k in ('pair', 'chain', 'reversal', 'joint')], -1))
    for name in ('analytic', 'nominal', 'learned', 'ensemble', 'projected', 'feedback'):
        records[name] = pad(pred[name][ids, ::4])
    return records


def evaluate(source, model_dir, splits):
    models = weights(model_dir/'contact.npz'), weights(model_dir/'mix.npz')
    for split in splits:
        s, a, f = validate(source, split)
        pred = predict(s[:, 0], a, f, models)
        pred['feedback'] = feedback(s, a, f, models[0])
        result, masks = score(s, a, f, pred)
        print(split, {k: round(v['path_mm'], 3) for k, v in result['methods'].items()}, flush=True)
        yield split, result, examples(split, s, a, f, pred, result, masks)


def save(source, model_dir, out, splits=SPLIT_NAMES):
    out.mkdir(parents=True, exist_ok=False)
    samples = []
    for split, metrics, records in evaluate(source, model_dir, splits):
        (out/split).mkdir()
        (out/split/'scores.json').write_text(json.dumps(metrics, indent=2, allow_nan=False)+'\n',
                                             encoding='utf8', newline='\n')
        samples.append(records)
    np.savez_compressed(out/'viewer.npz', **{k: np.concatenate([s[k] for s in samples]) for k in samples[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'models', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--validation', action='store_true')
    arg = parser.parse_args()
    save(arg.source, arg.models, arg.out, ('val',) if arg.validation else SPLIT_NAMES)
