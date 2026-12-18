"""V14 open-loop, retrospective and optical tests with frozen checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np

from impact_lab.events import event_masks
from impact_lab.rollout import weights, rollout, read, error
from impact_lab.score import project, blend, paired, overlap
from .data import checked, write_json, shared
from .feedback import arm_trial, atlas_trial, metrics, models
from .horizon import hypotheses
from .protocol import HZ, LIMIT
from .solver import proximity

SPLITS = ('test', 'rapid', 'star')


def repaired(initial, a, f, base, coupled, mix):
    parts = []
    for start in range(0, len(a), 24):
        sl = slice(start, start+24)
        x, choices = hypotheses(initial[sl], a[sl], f[sl], base, coupled)
        xy = blend(x, choices, mix)
        xy[:, 0] = initial[sl, :, :2]
        parts.append(project(xy, a[sl]))
    return np.concatenate(parts)


def events(s, a, f):
    # First shared proximity after launch. Use simulator data exclusively for scoring.
    multi = np.concatenate([shared(s[k:k+24, :-1], a[k:k+24]) for k in range(0, len(a), 24)])
    hit = event_masks(s, a, f)['pair']
    return multi & hit


def run(split, source, root, base, methods, examples=None):
    s, a, f = checked(source, split)
    tags = events(s, a, f)
    eligible = tags[:, :48].any(-1)
    w = np.flatnonzero(eligible)
    t = tags[w, :48].argmax(1)
    if not len(w):
        raise ValueError('Expected shared collisions')
    info = dict(worlds=len(a), bodies=a.shape[1], eligible_worlds=len(w),
                shared_pair_ticks=int(tags.sum()), eligible_ids=w.tolist(),
                steps=int(f.shape[1]), methods={}, gains={})
    p = {k: rollout(s[:, 0], a, f, base, coupled=method) for k, method in methods.items()}
    p['v13_repaired'] = repaired(s[:, 0], a, f, base, None,
                                 weights(root.parent/'impact/models/mix.npz'))
    p['repaired'] = repaired(s[:, 0], a, f, base, methods['gnn'], weights(root/'models/mix.npz'))
    per_world = {}
    for name, q in p.items():
        values = metrics(s, q, HZ)
        d = error(s, q)
        # Never reset at the triggering event or inject its label into the forecast.
        after = d[w[:, None], t[:, None]+np.arange(HZ)].mean(1)
        values.update(post_mm=float(after.mean()), post_world_mm=after.round(6).tolist(),
                      overlap=overlap(q, a), p95_path_mm=float(np.percentile(d.mean(1), 95)))
        per_world[name] = dict(path=d.mean(1), post=after)
        info['methods'][name] = values
    for x, y in [('independent', 'joint'), ('joint', 'gnn'), ('independent', 'gnn'),
                 ('gnn', 'repaired'), ('v13_repaired', 'repaired')]:
        info['gains'][f'{x}_minus_{y}'] = {k: paired(per_world[x][k]-per_world[y][k]) for k in ('path', 'post')}
    order = np.argsort(per_world['gnn']['path'], kind='stable')
    selected = order[[0, len(a)//2, -1]]
    info['examples'] = selected.tolist()
    if examples is not None:
        for j in selected:
            np.savez_compressed(examples/f'{split}-{j:03d}.npz', truth=s[j, ::4, :, :2], attrs=a[j],
                                events=np.r_[False, tags[j].reshape(-1, 4).any(1)],
                                limit=np.full(2, LIMIT), **{k: p[k][j, ::4, :, :2] for k in methods})
    if split in ('test', 'rapid') and (source/f'{split}_camera.npz').exists():
        sha = json.loads((source/'manifest.json').read_text())['files'][f'{split}.npz']['sha256']
        info['camera'] = atlas_trial(source/f'{split}_camera.npz', s, a, f, base, methods, sha)
    print(split, len(w), {k: round(v['path_mm'], 3) for k, v in info['methods'].items()}, flush=True)
    return info


def retrospective(source, base, methods):
    """Revisit the V13 diagnosis using exactly its geometry and velocity threshold."""
    report = {}
    for split in ('test', 'rapid', 'crowded'):
        s, a, f = read(source/f'{split}.npz')
        w, t = np.where(event_masks(s, a, f)['pair'])
        near, walls = proximity(s[w, t, :, :2].astype(float), a[w].astype(float), LIMIT)
        n = a.shape[1]
        i, j = np.triu_indices(n, 1)
        degree = near @ (np.eye(n)[i]+np.eye(n)[j])
        use = (degree.max(-1) >= 2) & ~walls.any(axis=(1, 2))
        w, t = w[use], t[use]
        entry = dict(ticks=len(w), methods={})
        for key, method in methods.items():
            one = rollout(s[w, t], a[w], f[w, t][:, None], base, coupled=method)[:, 1]
            d = np.linalg.norm(one[..., 2:]-s[w, t+1, :, 2:], axis=-1).max(1)
            entry['methods'][key] = dict(above_50=int((d > .05).sum()), mean_peak_mm_s=float(d.mean()*1000))
        report[split] = entry
    return report


def evaluate(root, source, out):
    base, methods = models(root)
    out.mkdir(parents=True, exist_ok=False)
    examples = out/'examples'
    examples.mkdir()
    for split in SPLITS:
        write_json(out/f'{split}.json', run(split, source, root, base, methods, examples))
    arm, record = arm_trial(source/'arm.npz', base, methods)
    write_json(out/'arm.json', arm)
    np.savez_compressed(examples/'Franka.npz', **record)
    write_json(out/'retrospective.json', retrospective(root.parent/'impact/data', base, methods))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'source', 'out'):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    evaluate(a.root, a.source, a.out)
