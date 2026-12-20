"""Rebuild V45 action features from measured starts and saved pre-contact forecasts."""
import numpy as np

from horizon_lab.robot import protocol as v40
from refine_lab.robot import protocol as v42
from sequence_lab.robot import protocol as v38, budget
from steer_lab.robot import protocol as v44
from steer_lab.viability_fit import partition as historical
from unified_lab.arm_score import _scan
from object_lab.observations import digest
from pose_lab.audit import read
from . import policy


PARTS = ('train', 'validation', 'test')
ROOT = policy.DEFAULT.parents[2]
STUDIES = [('sequence', v38, ('robot','confirm','extended')),
           ('horizon', v40, ('paired','holdout','reserve')),
           ('refine', v42, ('paired','ablate')), ('steer', v44, ('pilot',))]


def partition(study, block, i):
    if study == 'sequence':
        return 0
    if study == 'steer':
        return 2
    if block == 'ablate':
        return 1
    return historical(block, study, i)


def collect(root=ROOT):
    rows, records, sources, seen = [], [], {}, set()
    for study, protocol, blocks in STUDIES:
        for block in blocks:
            modes, _, schedule = protocol(block)
            limit = budget(block) if study == 'sequence' else 5
            for split in ('low','high'):
                src = root/study/block/split
                scan = src/'scan.npz'
                sources[scan.relative_to(root).as_posix()] = digest(scan)
                layout = _scan(scan, read(src/'manifest.json')['scan_sha256'])[2]
                for i, (initial, goal, _) in enumerate(schedule(split)):
                    key = tuple(np.round(np.r_[initial[:, :2].ravel(), goal], 7))
                    if key in seen:
                        raise ValueError('Repeated layout')
                    group = len(seen)
                    seen.add(key)
                    part = partition(study, block, i)
                    for mode in modes:
                        stem = src/f'{mode}-{i:03d}'
                        for ext in ('.npz', '.json'):
                            path = stem.with_suffix(ext)
                            sources[path.relative_to(root).as_posix()] = digest(path)
                        plans = read(stem.with_suffix('.json'))['plans']
                        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
                            np.testing.assert_allclose(z['initial'], initial, atol=1.e-7, rtol=0.)
                            np.testing.assert_allclose(z['goal'], goal, atol=1.e-7, rtol=0.)
                            state, t, poses = z['state'].astype(float), z['ticks'], z['observed']
                            commands = z['actions']
                        drift = np.linalg.norm(state[:, 1:, :2]-state[:1, 1:, :2], axis=-1).max(1)
                        peak = np.maximum.accumulate(drift)
                        axis = goal-state[0, 0, :2]
                        axis /= np.linalg.norm(axis)
                        diff = goal-state[-1, 0, :2]
                        ok = peak[-1] <= .020 and np.linalg.norm(diff) <= .010
                        short = diff@axis > .010
                        index = len(records)
                        records.append(dict(name=stem.relative_to(root).as_posix(), partition=PARTS[part],
                                            group=group, success=bool(ok), undershoot=bool(short)))
                        for k in range(1, len(commands)):
                            if peak[t[k]] > .020 or not np.isfinite(poses[k]).all():
                                continue
                            plan = plans[k]
                            np.testing.assert_allclose(commands[k], plan['commands'][0], atol=1.e-7, rtol=0.)
                            f = policy.features(poses[k], poses[0], goal, commands[k:k+1],
                                                np.array(plan['predicted'][:1]), layout, limit-k)[0]
                            rows.append(dict(part=part, group=group, episode=index, stroke=k,
                                             y=np.array([ok, short], float), x=f, state=poses[k],
                                             command=commands[k]))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}, dict(sources=sources, episodes=records)
