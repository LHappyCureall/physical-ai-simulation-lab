"""Construct two-stage Dyna trees from the frozen 96 V34 trajectories.

Only the probe and already executed commands inform material inference.
Held-out layouts have no generated actions or hindsight labels.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

from coupled_lab import planner as beam
from fidelity_lab.native import Verifier
from fidelity_lab.robot import FINAL, MODES, MORE, V22_WEIGHTS
from spatial_lab.model import load
from .value import features, yaw


ARCHIVE = Path(__file__).resolve().parents[1]/'reference/fidelity'
SOURCES = 'd7e6bf4c602b1e9c0498c5b50c2525ea4a28d6e77d7b234d141b598f49ab4059'
ENCODER = 'ea49b1cc34a142a1ea85915f0a719c40fd7a7405b802c2e97b6b140d3ce5578a'
SEED = 36019
BRANCHES = 12
GAMMA = .96


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split(side, i):
    if side not in ('low', 'high') or i not in range(6):
        raise ValueError('Unknown layout')
    if i < 4:
        return 'train'
    return 'validation' if i == (4 if side == 'low' else 5) else 'test'


def records():
    for family, modes in [('robot', MODES), ('followup', MORE), ('refit', FINAL)]:
        for side in ('low', 'high'):
            for i in range(6):
                for mode in modes:
                    yield split(side, i), f'{family}/{side}/{mode}-{i:03d}.npz'


def sources():
    manifest = ARCHIVE/'sources.json'
    if digest(manifest) != SOURCES or digest(V22_WEIGHTS) != ENCODER:
        raise ValueError('Unexpected execution archive or property encoder')
    files = json.loads(manifest.read_text(encoding='utf8'))
    paths = {p for _, p in records()}
    paths.update({p.rsplit('/', 1)[0]+'/scan.npz' for p in paths})
    paths.add('model/weights.npz')
    for p in sorted(paths):
        if digest(ARCHIVE/p) != files[p]:
            raise ValueError(f'Changed training source {p}')
    return dict(manifest_sha256=SOURCES, encoder_sha256=ENCODER,
                verifier_sha256=files['model/weights.npz'], seed=SEED, branches=BRANCHES,
                gamma=GAMMA, partition={p: group for group, p in records()})


def logged(path):
    with np.load(ARCHIVE/path, allow_pickle=False) as z:
        steps = z['ticks']
        actions = z['actions']
        states = z['state'][steps, :, :7].astype(float)
        images, goal = z['observed'], z['goal']
        impulses = z['paddle']
        forces = [float(impulses[a:b].sum(dtype=float)) for a, b in zip(steps, steps[1:])]
    with np.load((ARCHIVE/path).parent/'scan.npz', allow_pickle=False) as scan:
        layout = tuple(scan[f'cells_{i}'] for i in range(3))
    if (len(steps) != 4 or actions.shape != (3, 5) or images.shape != (4, 3, 7)
            or states.shape != images.shape or not np.isfinite(images).all()):
        raise ValueError(f'Incomplete execution {path}')
    history = list(zip(images[:-1], actions, images[1:], forces))
    return layout, history, goal, states


def reward(end, reset, goal, remaining, previous):
    """Absorbing joint-success criterion with dense penalties, measured in SI."""
    displacement = np.linalg.norm(end[:, 1:, :2]-reset[1:, :2], axis=-1).max(1)
    miss = np.linalg.norm(end[:, 0, :2]-goal, axis=-1)
    breach = displacement > .020
    success = (~breach) & (~np.asarray(previous, bool)) & (miss <= .010)
    if remaining == 1:
        value = (.65*np.exp(-miss/.025)+.35*success-.35*np.minimum(miss/.080, 1.)
                 -.30*breach-.15*np.minimum(displacement/.030, 1.))
    else:
        value = -.08*np.minimum(miss/.100, 1.)-.25*breach
    return np.column_stack((value, breach, success & (remaining == 1))).astype('f')


def motions(s, layout, goal, h, rng):
    """Mixed forward, flank, transverse and reverse approaches with clear starts."""
    center = s[0, :2]
    target = (goal-center)/h
    azimuth = np.arctan2(target[1], target[0])
    angles = np.r_[azimuth + np.deg2rad([0., -12., 12., -32., 32., -55., 55.]),
                   np.deg2rad([-90., 90., 180.]), rng.uniform(-np.pi, np.pi, 90)]
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    side = direction[:, ::-1]*[-1., 1.]
    start = center-.098*direction+rng.uniform(-.018, .018, (len(angles), 1))*side
    extent = .048+.014*np.abs(direction[:, 1])
    travel = np.clip(direction@target+rng.uniform(-.015, .015, len(start)), .014, .091)
    terminal = (center+(travel-extent)[:, None]*direction
                +rng.uniform(-.014, .014, (len(angles), 1))*side)
    legal = ((start[:, 0] >= .30) & (start[:, 0] <= .643)
             & (terminal[:, 0] >= .30) & (terminal[:, 0] <= .643)
             & (np.abs(start[:, 1]) <= .115) & (np.abs(terminal[:, 1]) <= .115))
    for body, angle, cells in zip(s, yaw(s), layout):
        c, d = np.cos(angle), np.sin(angle)
        centers = body[:2]+cells@np.array([[c, d], [-d, c]])
        overlap = np.abs(start[:, None]-centers[None]) < [.032, .046]
        legal &= ~overlap.all(2).any(1)
    ids = np.flatnonzero(legal)[:BRANCHES]
    if not len(ids):
        raise ValueError('No clear start for augmentation')
    if len(ids) < BRANCHES:
        ids = rng.choice(ids, BRANCHES, replace=True)
    return np.column_stack((start[ids], terminal[ids], rng.uniform(.40, .47, len(ids))))


def episode(verifier, encoder, path, rng, train):
    layout, history, goal, labels = logged(path)
    origin = history[0][0]
    stats = dict(ticks=0, unconverged=0, side=0, reverse=0)

    def forecast(s, u, props):
        paths, info = verifier.predict(s, u[:, None], layout, props)
        for key in ('ticks', 'unconverged'):
            stats[key] += info[key]
        return paths[:, :, 0]

    def examples(s, h, u, predicted, outcomes, reset, broken, her=False):
        feat = features(s, origin, goal, h, u, predicted)
        score = reward(outcomes, reset, goal, h, broken)
        if her:
            # A relabelled goal only enters the terminal loss, never a backup.
            j = rng.integers(len(u))
            dest = outcomes[j, 0, :2]+rng.uniform(-.008, .008, 2)
            extra = features(s, origin, dest, 1, u[j:j+1], predicted[j:j+1])
            target = reward(outcomes[j:j+1], reset, dest, 1, broken)
            feat = np.concatenate((feat, extra))
            score = np.concatenate((score, target))
        return feat, score

    pts = [beam._points(*beam.update(history[:k], layout, encoder)) for k in (1, 2)]
    real = []
    for k in (1, 2):
        s, command = history[k][:2]
        pred = forecast(s, command[None], pts[k-1][:1])
        prior = np.linalg.norm(labels[1:k+1, 1:, :2]-labels[0, 1:, :2], axis=-1).max() > .020
        real.append(examples(s, 3-k, command[None], pred[:, 0], labels[k+1:k+2], labels[0], prior))
    if not train:
        return real, None, stats

    def imagined(s, h, props, broken):
        u = motions(s, layout, goal, h, rng)
        dx, dy = (u[:, 2:4]-u[:, :2]).T
        stats['side'] += int((abs(dy)>abs(dx)).sum())
        stats['reverse'] += int((dx<0).sum())
        out = forecast(s, u, props)
        return examples(s, h, u, out[:, 0], out[:, 1], origin, broken, her=h == 1), out[:, 1]

    # Sample a fixed hidden material for the branch. Q only sees the central
    # forecast. The imagined second stroke starts from the sampled endpoint.
    choose = lambda p: p[[0, rng.choice(len(p), p=beam.PROB)]]
    branch = choose(pts[0])
    parent, next_state = imagined(history[1][0], 2, branch, False)
    after = [imagined(s, 1, branch, row[1])[0] for s, row in zip(next_state, parent[1])]
    # Alternatives from the observed second decision. They supplement the
    # archival terminal action as possible continuations of its real parent.
    more, _ = imagined(history[2][0], 1, choose(pts[1]), real[0][1][0, 1])
    return real, (parent, after, more), stats


def build():
    meta = sources()
    rng = np.random.default_rng(SEED)
    encoder = load(V22_WEIGHTS)
    verifier = Verifier(ARCHIVE/'model/weights.npz', workers=6)
    groups = {'train': [], 'validation': [], 'test': []}
    trees, totals = [], {}
    try:
        for i, (group, path) in enumerate(records()):
            real, tree, stats = episode(verifier, encoder, path, rng, group == 'train')
            groups[group].append(real)
            if tree is not None:
                trees.append(tree)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0)+v
            if i % 16 == 15:
                print('Processed', i+1, 'V34 episodes', flush=True)
    finally:
        verifier.close()
    x, y = {}, {}
    for group, rows in groups.items():
        x[group] = np.array([[f[0] for f, _ in pair] for pair in rows])
        y[group] = np.array([[s[0] for _, s in pair] for pair in rows])
    for a, i in ((x, 0), (y, 1)):
        a['parent'] = np.stack([tree[0][i] for tree in trees])
        a['leaf'] = np.stack([[b[i] for b in tree[1]] for tree in trees])
        a['alternate'] = np.stack([tree[2][i] for tree in trees])
    data = {prefix+k: v for prefix, rows in [('x_', x), ('y_', y)] for k, v in rows.items()}
    meta.update(solver=totals, observed_decisions=192, imagined_decisions=len(trees)*BRANCHES*(BRANCHES+2),
                hindsight_terminals=len(trees)*(BRANCHES+1))
    return data, meta
