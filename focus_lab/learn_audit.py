"""V132. Recompute V130 fees and fixed-candidate choices on new physical starts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from descent_lab.learn_audit import same_action, summarize as previous_summary
from guard_lab import early
from guard_lab.score_protocol import fee
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn, robot
from .score_protocol import stats


def review(plan, anchor, parent, current):
    """Replay the ranking before descent. Keep all safety vetoes and risk prices."""
    h, d = plan['horizon'], plan['descent128']
    pool = h['finalists']
    ids = [i for i, f in enumerate(pool) if f['feasible']]
    if (not ids or len(pool) != len(d['rows']) or
            ids != [i for i, row in enumerate(d['rows']) if row is not None]):
        raise ValueError('Different physical mask')
    prior, live, old, critic, shifts = {}, {}, {}, {}, []
    for j, i in enumerate(ids):
        f, row = pool[i], d['rows'][i]
        a, b, c = ({k:float(p[k][j]) for k in early.OUTPUTS} for p in (anchor, parent, current))
        for key, pred in (('early124', a), ('learn128', c)):
            np.testing.assert_allclose([f[key][k] for k in pred], list(pred.values()),
                                       atol=1.e-8, rtol=0.)
        # Restore the previous advantage, retaining the V130 critic.
        no_actor = dict(c, advantage=b['advantage'])
        before, updated = learn.correction(1000.*fee(a), 1000.*fee(b),
                                           1000.*np.array([fee(c), fee(no_actor)]))
        previous = float(before*.001)
        total, critic_only = map(float, updated*.001)
        delta = total-previous
        np.testing.assert_allclose(
            [f['early124']['fee_m'], f['learn128']['fee_m'],
             f['learn130']['parent_fee_m'], f['learn130']['update_m']],
            [fee(a), total, previous, delta], rtol=0., atol=1.e-10)
        shifts.append(delta*1000.)
        base = prior[i] = h['tandem']['rows'][i]['total_m']
        cost = base+total+row['fee_m']
        np.testing.assert_allclose([f['cost_m'], row['total_m']], [cost, cost],
                                   atol=1.e-10, rtol=0.)
        if not row['blocked']:
            live[i] = row['total_m']
            old[i] = base+previous+row['fee_m']
            critic[i] = base+critic_only+row['fee_m']
    pick = min(live, key=live.get, default=None)
    if pick != d['proposed'] or min(prior, key=prior.get) != d['prior']:
        raise ValueError('Inconsistent proposal')
    issued = d['selected']
    if issued != h['selected'] or issued is not None and issued not in live:
        raise ValueError('Unverified command')

    def variant(costs):
        k = min(costs, key=costs.get, default=None)
        changed = pick is not None and not same_action(pool[k], pool[pick])
        return dict(index=k, command=changed, queue=k != pick)

    result = dict(proposed=pick, issued=issued, verified=len(ids), allowed=len(live),
                  without=variant(old), without_actor=variant(critic), shift_mm=shifts)
    if issued is not None:
        j = ids.index(issued)
        for key, predictions in (('before', parent), ('after', current)):
            result[key] = {k:float(predictions[k][j]) for k in early.OUTPUTS}
    return result


def trial(log, z, models):
    """Only issued actions have a measured peak, relative to the episode start."""
    for j, plan in enumerate(log['plans'][1:3], 1):
        if 'descent128' not in plan:
            if j < len(z['actions']):
                raise ValueError('Missing early review')
            continue
        pool = plan['horizon']['finalists']
        x = early.features([f for f in pool if f['feasible']], z['observed'][j],
                           z['observed'][0], z['goal'], 5-j, plan['estimated_friction'])
        row = review(plan, *(early.forward(net, x) for net in models))
        i = row['issued']
        if (i is not None) != (j < len(z['actions'])):
            raise ValueError('Missing physical evidence')
        if i is not None:
            np.testing.assert_array_equal(z['actions'][j], pool[i]['commands'][0])
            lo, hi = z['ticks'][j:j+2]
            xy = z['state'][lo:hi+1, 1:, :2].astype(float)
            row['peak_mm'] = float(1000.*np.linalg.norm(xy-z['state'][0, 1:, :2], axis=-1).max())
        yield dict(split=log['split'], case=log['case'], push=j+1, **row)


def summarize(rows):
    out = previous_summary(rows)
    if out is not None:
        # The old report used the cumulative 4 mm cap. Here each shift is relative to V126.
        out['at_bound'] = sum(abs(v) >= learn.LIMIT_MM-1.e-8 for r in rows for v in r['shift_mm'])
    return out


def audit(root=robot.ROOT, publish=False):
    dest = root/'effects.json'
    if publish and dest.exists():
        raise FileExistsError(dest)
    hashes = read(learn.DEST/'training.json')['hashes']
    checkpoints = dict(anchor=early.MODEL, parent=learn.prior.MODEL, weights=learn.MODEL)
    if any(digest(path) != hashes[k] for k, path in checkpoints.items()):
        raise ValueError('Changed policy')
    models = early.load()['full'], learn.load()['parent'], learn.load()['full']
    inputs, rows = {}, []
    modes, spec, _ = robot.protocol('paired')
    calls = {mode:[] for mode in modes}

    def track(file):
        inputs[file.relative_to(root).as_posix()] = digest(file)
        return file

    for s in robot.FAMILIES:
        folder = root/'paired'/s
        meta = read(track(folder/'manifest.json'))
        seed, count = spec[s][:2]
        if ((folder/'complete.txt').read_text().strip() != 'OK' or (folder/'failed.txt').exists()
                or (meta['block'], meta['split'], meta['seed']) != ('paired', s, seed)
                or not meta['shared_probe'] or tuple(meta['modes']) != modes
                or meta['early_sha256'] != hashes['anchor'] or meta['learned_sha256'] != hashes['parent']
                or meta['learn130_sha256'] != hashes['weights'] or meta['recordings'] != [
                    f'{m}-{i:03d}' for i in range(count) for m in modes]):
            raise ValueError('Incomplete or incompatible paired panel')
        for i in range(count):
            for mode in modes:
                stem = folder/f'{mode}-{i:03d}'
                log = read(track(stem.with_suffix('.json')))
                if (log['split'], log['case'], log['mode']) != (s, i, mode) or not log['shared_probe']:
                    raise ValueError('Incorrect paired trial')
                if len(log['plans']) > 1:
                    calls[mode].append(log['plans'][1]['planning_ms'])
                if mode == 'full':
                    with np.load(track(stem.with_suffix('.npz')), allow_pickle=False) as src:
                        z = {k:src[k] for k in ('observed', 'goal', 'actions', 'ticks', 'state')}
                    rows.extend(trial(log, z, models))
    result = dict(inputs=inputs, hashes=hashes, rows=rows, summary=summarize(rows),
                  second_ms={m:stats(values) for m, values in calls.items()},
                  by_push={str(j):summarize([r for r in rows if r['push'] == j]) for j in (2, 3)})
    if publish:
        save(dest, result)
    else:
        compare(result, read(dest), 'V130 effects')
    print(result['summary'], result['second_ms'])
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=lambda p:Path(p).resolve(), nargs='?', default=robot.ROOT)
    parser.add_argument('--publish', action='store_true')
    audit(**vars(parser.parse_args()))
