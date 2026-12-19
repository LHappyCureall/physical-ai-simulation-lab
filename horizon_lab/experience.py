"""V39 finite-horizon replay from paired V36 and V38 RGB-D executions."""
from pathlib import Path

import numpy as np

from coupled_lab import planner as beam
from fidelity_lab.native import Verifier
from object_lab.arm_score import _hand_impulses
from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab import contact, planner, residual
from reach_lab.robot import V33_WEIGHTS
from sequence_lab.actions import finish, obstacle
from .critic import features


ARCHIVE = Path(__file__).resolve().parents[1]/'reference'
BRANCHES, CHILDREN = 12, 6
SEED = 39006
GROUPS = ('train', 'validation', 'test')


def group(side, i):
    if side not in ('low', 'high') or i not in range(6):
        raise ValueError('Unknown cohort')
    if i < 4:
        return 'train'
    return 'validation' if i == (4 if side == 'low' else 5) else 'test'


def sources():
    files, records = {}, {}
    for family, blocks, manifest in [('reach', ('robot', 'confirm', 'lateral'), 'sources.json'),
                                     ('sequence', ('robot', 'confirm', 'extended'), 'scores/sources.json')]:
        root = ARCHIVE/family
        files[f'{family}/{manifest}'] = digest(root/manifest)
        hashes = read(root/manifest)
        for block in blocks:
            for split in ('low', 'high'):
                folder = root/block/split
                info = read(folder/'manifest.json')
                if (digest(V33_WEIGHTS) != info['v33_sha256']
                        or digest(residual.DEFAULT) != info['residual_sha256']):
                    raise ValueError('Unexpected contact model')
                names = ['manifest.json', 'scan.npz']
                for stem in info['recordings']:
                    mode, number = stem.split('-')
                    if mode == 'v34':
                        continue
                    key = f'{family}/{block}/{split}/{stem}'
                    records[key] = (group(split, int(number)), info['stroke_budget'])
                    names.extend([stem+'.npz', stem+'.json'])
                for name in names:
                    rel = f'{block}/{split}/{name}'
                    if digest(root/rel) != hashes[rel]:
                        raise ValueError(f'Changed source {rel}')
    return records, files


def labels(state, ticks, contact_trace, goal):
    """Evaluation-only PhysX traces. Include descent, push, lift and settling."""
    xy = state[..., :2].astype(float)
    extent = np.linalg.norm(xy[:, 1:]-xy[0, 1:], axis=-1).max(1)
    for lo, hi in zip(ticks[:-1], ticks[1:]):
        peak = extent[lo:hi+1].max()
        event = contact_trace[lo:hi].max() > 1.e-7
        yield np.linalg.norm(xy[hi, 0]-goal), peak, event, extent[:lo+1].max()


def reward(miss, peak, previous, terminal):
    breach = peak > .020
    success = terminal and miss <= .010 and not breach and previous <= .020
    if terminal:
        utility = (.60*success+.45*np.exp(-miss/.021)-.24*min(1., miss/.085)
                   -.34*(breach or previous > .020)-.12*min(peak/.025, 1.))
    else:
        utility = -.03-.08*min(1., miss/.1)-.22*breach-.05*min(peak/.025, 1.)
    return float(utility), bool(breach), bool(success)


class Builder:
    def __init__(self, engine):
        self.engine = engine
        self.weights = residual.load()
        self.rng = np.random.default_rng(SEED)
        self.solver = {}
        self.rows = []

    def add(self, x, split, case, remaining, values, terminal, synthetic=False):
        miss, peak, event, previous = values
        utility, breach, success = reward(miss, peak, previous, terminal)
        index = len(self.rows)
        y = [utility, breach, success, event, terminal, synthetic, GROUPS.index(split), case,
             remaining, miss, peak, previous]
        self.rows.append((x, y, []))
        return index

    def branches(self, case, layout, state, reset, goal, history, points, remaining,
                 previous, child=False):
        geom = contact.frame(state, layout)
        commands = finish(state, goal, geom)
        if remaining == 2:
            commands = np.vstack((commands, contact.proposals(state, goal, geom, 2),
                                  obstacle(state, geom, goal)[0]))
        if not len(commands):
            return []
        count = min(len(commands), CHILDREN if child else BRANCHES)
        commands = commands[self.rng.choice(len(commands), count, replace=False)]
        raw, totals = self.engine.predict(state, commands[:, None], layout, points)
        planner._sum(self.solver, totals)
        end = residual.correct(self.weights, state, reset, goal, commands[:, None], raw)[:, 0, 0]
        x = features(state, reset, goal, remaining, commands, end, history)
        ids = []
        for action, following, row in zip(commands, end, x):
            miss = np.linalg.norm(following[0, :2]-goal)
            # Counterfactual labels use endpoint approximations for value only.
            # No synthetic samples enter the measured event or peak-risk losses.
            drift = np.linalg.norm(following[1:, :2]-reset[1:, :2], axis=1).max()
            successors = []
            if remaining == 2 and miss > .0095:
                branch = history+[(state, action, following, 0.)]
                successors = self.branches(case, layout, following, reset, goal, branch, points, 1,
                                           max(previous, drift), child=True)
            index = self.add(row, 'train', case, remaining, (miss, drift, -1., previous),
                             not successors, synthetic=True)
            self.rows[index][2].extend(successors)
            ids.append(index)
        return ids

    def episode(self, key, split, budget, case):
        path = ARCHIVE/key
        plans = read(path.with_suffix('.json'))['plans']
        with np.load(path.parent/'scan.npz', allow_pickle=False) as scan:
            layout = tuple(scan[f'cells_{i}'] for i in range(3))
        with np.load(path.with_suffix('.npz'), allow_pickle=False) as z:
            images, goal, commands = z['observed'], z['goal'], z['actions']
            impulses = _hand_impulses(z['ticks'], z['paddle'])
            measured = list(labels(z['state'], z['ticks'], z['contact'], goal))
        if not 2 <= len(commands) <= budget or len(images) != len(commands)+1:
            raise ValueError('Unexpected trial length')
        history, last = [], None
        for k, command in enumerate(commands):
            if k:
                remaining = budget-k
                forecast = np.asarray(plans[k]['predicted'][0])
                np.testing.assert_allclose(plans[k]['commands'][0], command, atol=1.e-7)
                x = features(images[k], images[0], goal, remaining, command[None], forecast[None], history)
                index = self.add(x[0], split, case, remaining, measured[k], k == len(commands)-1)
                choices = [index]
                if split == 'train' and remaining <= 2:
                    pose_peak = np.linalg.norm(images[:k+1, 1:, :2]-images[0, 1:, :2], axis=-1).max()
                    points = beam._points(np.zeros((1, 3, 8)), np.array(plans[k]['hypotheses']))[:1]
                    choices.extend(self.branches(case, layout, images[k], images[0], goal, history,
                                                 points, remaining, pose_peak))
                if last is not None:
                    self.rows[last][2].extend(choices)
                last = index
            history.append((images[k], command, images[k+1], impulses[k]))

    def pack(self):
        x, y, branches = zip(*self.rows)
        successors = np.full((len(x), BRANCHES+1), -1, dtype=np.int64)
        for k, ids in enumerate(branches):
            successors[k, :len(ids)] = ids
        return dict(x=np.asarray(x, np.float32), y=np.asarray(y, np.float32), successors=successors)


def build():
    records, files = sources()
    engine = Verifier(V33_WEIGHTS, workers=3)
    builder = Builder(engine)
    try:
        for i, (key, (split, budget)) in enumerate(records.items()):
            builder.episode(key, split, budget, i)
            if i % 48 == 0:
                print(i, key, len(builder.rows), flush=True)
    finally:
        engine.close()
    return builder.pack(), dict(manifests=files, seed=SEED, solver=builder.solver,
                                episodes=[dict(case=i, source=p, split=a, budget=b)
                                          for i, (p, (a, b)) in enumerate(records.items())])
