"""Historical verified prefixes, measured V128 rewards and physical intervention pairs."""
from dataclasses import dataclass

import numpy as np

from descent_lab import learn as prior, learn_data as previous, robot as v128
from guard_lab import early
from guard_lab.early_data import arrays, example, labels, partition
from object_lab.observations import digest
from pose_lab.audit import read
from tandem_lab.learn_data import load


@dataclass
class Decision:
    layout: tuple
    push: int
    x: np.ndarray
    selected: int
    reward: float


def decision(log, z, item):
    """Group identical first actions. All outcomes belong only to the issued action."""
    j = item.push-1
    p = log['plans'][j]
    d, h = p['descent128'], p['horizon']
    if d['selected'] != h['selected'] or not d['checks'] or d['checks'][-1]['retreat']:
        raise ValueError('Missing accepted command')
    # Exclude withdrawn approaches. The camera changed the action support mid-decision.
    if d['selected'] != d['proposed'] or len(d['checks']) != 1:
        return None
    pool = h['finalists']
    ids = [d['selected']]
    seen = set()
    for i in [*ids, *range(len(pool))]:
        f, r = pool[i], d['rows'][i]
        if not f['feasible'] or not r or r['blocked']:
            if i == d['selected']:
                raise ValueError('Unverified policy action')
            continue
        key = (f['body'], tuple(f['commands'][0]))
        if key not in seen:
            seen.add(key)
            if i != d['selected']:
                ids.append(i)
    if len(ids) < 2:
        return None
    x = early.features([pool[k] for k in ids], z['observed'][j], z['observed'][0],
                       z['goal'], 5-j, p['estimated_friction'])
    np.testing.assert_allclose(x[0], item.x, rtol=0., atol=1.e-9)
    return Decision(item.layout, j+1, x, 0, float(item.y[2]))


def arrivals(inputs):
    root = v128.ROOT
    expected = read(root/'scores/sources.json')
    rows, decisions = [], []
    for family in v128.FAMILIES:
        for i in range(27):
            for mode in ('v124', 'full'):
                path = root/'paired'/family/f'{mode}-{i:03d}'
                log, z = load(path, inputs, root, expected)
                if (log['split'], log['case'], log['mode']) != (family, i, mode):
                    raise ValueError('Mislabeled arrival')
                for j, y in labels(z).items():
                    item = example(log, z, j, y, (root.name, family, i), 5, mode)
                    rows.append(item)
                    if mode == 'full' and partition(i) == 'fit':
                        d = decision(log, z, item)
                        if d is not None:
                            decisions.append(d)
    return rows, decisions


def history():
    old, prior_pairs, recent_pairs, inputs, roster = previous.history()
    ref = read(prior.DEST/'training.json')
    if (inputs != ref['inputs'] or ref['hashes']['weights'] != digest(prior.MODEL)
            or ref['branches']['audit'] != roster['audit']
            or (len(prior_pairs), len(recent_pairs)) != (40, 24)):
        raise ValueError('Older policy receipts have changed')
    latest, decisions = arrivals(inputs)
    return old+latest, prior_pairs+recent_pairs, decisions, inputs
