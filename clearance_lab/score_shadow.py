"""Compare V64's deployed and round-two candidate rankings in identical observed states."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import learn, robot
from .score_protocol import TEST, roster

VARIANTS = ('no_value', 'no_policy', 'no_reach', 'no_heads', 'candidate')


def costs(outputs, feasible, remaining):
    """Only the three learned terms. The neighbor opportunity charge stays fixed."""
    centered = outputs-outputs[feasible].mean(axis=0)
    v, a, p = centered.T
    value = -.30*(.014 if remaining <= 2 else .006)*v.clip(-.7, .7)
    policy = -.58*(.00115 if remaining <= 2 else .00065)*a.clip(-3., 3.)
    reach = -(.009 if remaining == 2 else .005 if remaining == 1 else .002)*p.clip(-.5, .5)
    return np.stack([value, policy, reach], axis=-1)


def choices(h, actual, candidate, remaining):
    pool, j = h['finalists'], h['selected']
    feasible = np.flatnonzero([r['feasible'] for r in pool])
    if not len(feasible) or j not in feasible:
        raise ValueError('Expected an executed command with a feasible winner')
    np.testing.assert_allclose(actual, [[r[k] for k in ('value', 'logit', 'reach')] for r in pool],
                               atol=1.e-8, rtol=0.)
    terms = costs(actual, feasible, remaining)
    np.testing.assert_allclose(terms[:, 1:], [[p['policy_cost_delta_m'], p['reach_cost_m']] for p in pool],
                               atol=1.e-10, rtol=0.)
    surcharge = np.array([r['budget_cost_m'] for r in pool])-terms[:, 0]
    for charge, row in zip(surcharge, pool):
        valid = [.0009, .0045] if row['body'] and remaining == 2 else [0.]
        if not np.isclose(charge, valid, rtol=0., atol=1.e-10).any():
            raise ValueError('Unexpected fourth-push opportunity cost')
    total = np.array([r['cost_m'] for r in pool])
    physical = total-terms.sum(axis=1)

    def pick(x):
        return int(feasible[np.argmin(x[feasible])])

    if pick(total) != j:
        raise ValueError('Recorded policy disagrees with the minimum feasible score')
    picks = dict(no_value=pick(total-terms[:, 0]), no_policy=pick(total-terms[:, 1]),
                 no_reach=pick(total-terms[:, 2]), no_heads=pick(physical),
                 candidate=pick(physical+costs(candidate, feasible, remaining).sum(axis=1)))
    changed = [k for k, i in picks.items() if pool[i]['commands'][0] != pool[j]['commands'][0]]
    return dict(selected=j, indices=picks, changed=changed,
                candidate_switch_body=pool[j]['body'] != pool[picks['candidate']]['body'],
                reach_deployed=float(actual[j, 2]), reach_candidate=float(candidate[j, 2]))


def trial(folder, case, nets):
    stem = folder/f'full-{case:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['case'], log['mode'], log['split']) != (case, 'full', folder.name):
        raise ValueError('Wrong trial')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        obs, actions, goal = z['observed'], z['actions'], z['goal']
    rows = []
    for k in range(1, len(actions)):
        h = log['plans'][k]['horizon']
        pool = h['finalists']
        values = [learn.infer(net, obs[k], obs[0], goal, 5-k, pool) for net in nets]
        row = choices(h, *values, 5-k)
        np.testing.assert_array_equal(pool[row['selected']]['commands'][0], actions[k])
        rows.append(dict(push=k+1, **row))
    return rows


def count(rows):
    return dict(executed=len(rows), changed={v: sum(v in row['changed'] for row in rows) for v in VARIANTS},
                candidate_switch_body=sum(r['candidate_switch_body'] for r in rows))


def group(root, block, nets, hashes):
    cases = []
    controls = read(root/'scores'/f'{block}.json')['full']
    for s, i in roster(block):
        folder = root/block/s
        for suffix in ('npz', 'json'):
            fn = folder/f'full-{i:03d}.{suffix}'
            if digest(fn) != hashes[fn.relative_to(root).as_posix()]:
                raise ValueError('A ranking input changed after scoring')
        cases.append(dict(split=s, case=i, decisions=trial(folder, i, nets)))
    rows = [d for r in cases for d in r['decisions']]
    by_push = {str(j): count([r for r in rows if r['push'] == j]) for j in range(2, 6)}
    for k, summary in by_push.items():
        measured = controls['reach'][k]
        if (summary['executed'] != measured['calibration']['n']
                or summary['changed']['no_reach'] != measured['changed']):
            raise ValueError('Command counts disagree with score tables')
    affected = {v: sum(any(v in r['changed'] for r in c['decisions']) for c in cases) for v in VARIANTS}
    return dict(total=count(rows), by_push=by_push, affected_layouts=affected, cases=cases)


def audit(root, publish=False):
    root = Path(root)
    folder = robot.MODEL.parent
    profile = read(folder/'training.json')
    files = [robot.MODEL, folder/'candidate.npz']
    hashes = {p.stem: digest(p) for p in files}
    if hashes != profile['hashes']:
        raise ValueError('Wrong deployed or candidate weights')
    nets = [learn.load(f) for f in files]
    sources = read(root/'scores/sources.json')
    payload = dict(hashes=hashes, rollback=profile['rollback'],
                   **{b: group(root, b, nets, sources) for b in TEST})
    path = root/'ranking.json'
    if publish:
        if path.exists():
            raise FileExistsError(path)
        save(path, payload)
    else:
        compare(payload, read(path), 'V64 fixed-pool comparison')
    for b in TEST:
        print(b, payload[b]['total'], payload[b]['affected_layouts'])
    return payload


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    audit(**vars(cli.parse_args()))
