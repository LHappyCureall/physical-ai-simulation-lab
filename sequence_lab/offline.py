"""V37 offline search at both decisions of the 24 ordinary V36 Full episodes.

All alternatives are counterfactual model forecasts. A hit is a witness in
this finite search, never a successful robot trial or proof of feasibility.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc

from coupled_lab import planner as beam
from fidelity_lab.native import Verifier
from object_lab.arm_score import _hand_impulses
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from reach_lab import contact, planner, residual
from reach_lab.audit import outcome
from reach_lab.robot import V22_WEIGHTS, V33_WEIGHTS
from spatial_lab.model import load
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate


ROOT = Path(__file__).resolve().parents[1]/'reference/reach'
FINALISTS = 40
TARGET, LIMIT = .010, .020


def _samples(n):
    return qmc.Sobol(3, scramble=False).random_base2(n).T


def _rays(state, layout, goal, power, body=0, stage=False):
    """Low-discrepancy angles, contact offsets and travel. Reorder for access only."""
    order = [body]+[j for j in range(3) if j != body]
    geometry = contact.frame(state[order], [layout[j] for j in order])
    a, b, c = _samples(power)
    center = state[body, :2]
    vector = center-goal if body else goal-center
    heading = np.arctan2(vector[1], vector[0])
    if body:
        turn = (2*a-1)*np.pi
        length = .004+.017*c
    elif stage:
        turn = (2*a-1)*1.3
        length = np.linalg.norm(vector)*(.16+.76*c)*np.clip(np.cos(turn), .5, 1.)
    else:
        turn = (2*a-1)*1.15
        length = np.linalg.norm(vector)*np.cos(turn)+.045*c-.018
    commands, valid = contact.rays(geometry, center, heading+turn, .078*(b-.5), length)
    return commands[valid]


def _errors(paths, origin, goal):
    miss = np.linalg.norm(paths[:, :, -1, 0, :2]-goal, axis=-1)
    drift = np.linalg.norm(paths[:, :, :, 1:, :2]-origin[1:, :2], axis=-1).max((2, 3))
    return miss, drift


def _rank(paths, origin, goal):
    miss, drift = _errors(paths, origin, goal)
    return np.maximum(miss-TARGET, drift-LIMIT)


def _inspect(queues, paths, origin, goal, layout, body):
    """Worst-point forecast also requires a legal second contact in each world."""
    miss, drift = _errors(paths, origin, goal)
    valid = np.ones_like(miss, dtype=bool)
    if queues.shape[1] == 2:
        for i, m in np.ndindex(valid.shape):
            geom = contact.frame(paths[i, m, 0], layout)
            valid[i, m] = contact.screen(geom, queues[i, 1:])[0]
    margin = np.minimum(TARGET-miss, LIMIT-drift)
    hits = (margin >= 0.) & valid
    # Lexicographic preference for the number of passing points, then
    # nominal success and the worst slack across all five material points.
    j = np.lexsort((-margin.min(1), -hits[:, 0].astype(int), -hits.sum(1)))[0]
    return dict(reviewed=len(queues), nominal=int(hits[:, 0].sum()),
                all_five=int(hits.all(1).sum()), selected=dict(
                    first_body=int(body[j]), commands=queues[j].tolist(),
                    contact_clear=valid[j].tolist(), miss_mm=(1000*miss[j]).tolist(),
                    drift_mm=(1000*drift[j]).tolist(), passes=hits[j].tolist()))


def _sequences(observed, origin, layout, goal, predict):
    """Reserve beam slots both for steering the target and for moving a neighbor."""
    branches, labels = [], []
    for body, count, power in [(0, 18, 9), (1, 4, 7), (2, 4, 7)]:
        candidates = _rays(observed, layout, goal, power, body, stage=True)
        if not len(candidates):
            continue
        middle = predict(candidates[:, None])[:, 0, 0]
        depth = planner._goal_depth(middle, goal, layout)
        drift = np.linalg.norm(middle[:, 1:, :2]-origin[1:, :2], axis=2).max(1)
        rank = depth+3.*np.maximum(drift-.015, 0.)
        if body:
            rank += .2*abs(drift-.012)
        else:
            distance = np.linalg.norm(middle[:, 0, :2]-goal, axis=1)
            bend = planner._routes(middle, observed, goal)
            rank += .35*abs(distance-.41*np.linalg.norm(goal-observed[0, :2]))+.18*abs(bend-.013)
        for j in planner._diverse(candidates[:, None], rank, count, .17):
            children = _rays(middle[j], layout, goal, 7)
            if len(children):
                branches.append(np.stack((np.broadcast_to(candidates[j], children.shape), children), 1))
                labels.extend([body]*len(children))
    return np.concatenate(branches), np.array(labels)


def search(observed, origin, layout, goal, points, engine, weights, logged):
    """Compare the archived shortlist with a strict superset at the same observed state."""
    solver = {}

    def predict(queues, all_points=False):
        raw, stats = engine.predict(observed, queues, layout, points if all_points else points[:1])
        planner._sum(solver, stats)
        return residual.correct(weights, observed, origin, goal, queues, raw)

    old = np.asarray(logged['queues'])
    horizon = old.shape[1]
    if not contact.screen(contact.frame(observed, layout), old[:, 0]).all():
        raise ValueError('Invalid archived first approach')
    if horizon == 1:
        queues = _rays(observed, layout, goal, 12)[:, None]
        labels = np.zeros(len(queues), dtype=int)
    else:
        queues, labels = _sequences(observed, origin, layout, goal, predict)
    paths = predict(queues)
    score = _rank(paths, origin, goal)[:, 0]
    leaders = np.argsort(score, kind='stable')[:FINALISTS]
    # Always retain all original finalists. A central hit must survive screening.
    reviewed = np.concatenate((old, queues[leaders]))
    bodies = np.r_[np.zeros(len(old), dtype=int), labels[leaders]]
    forecasts = predict(reviewed, True)
    np.testing.assert_allclose(forecasts[:len(old)], logged['paths'], atol=1.e-6, rtol=1.e-5)
    np.testing.assert_allclose(forecasts[len(old):, :1], paths[leaders], atol=1.e-7, rtol=1.e-6)
    before = _inspect(old, forecasts[:len(old)], origin, goal, layout, bodies[:len(old)])
    after = _inspect(reviewed, forecasts, origin, goal, layout, bodies)
    if bool(after['nominal']) != (bool(before['nominal']) or bool((score <= 0).any())):
        raise ValueError('Lost a nominal witness in expanded review')
    return dict(original_screened=logged['screened'], original_hits=logged['nominal_hits'],
                original=before, expanded=after, added=len(queues), added_hits=int((score <= 0).sum()),
                obstacle_first=int((labels > 0).sum()),
                obstacle_first_hits=int(((labels > 0) & (score <= 0)).sum()),
                solver=solver)


def _run(src, index, K, T, layout, engine, encoder, weights):
    prefix = src/f'full-{index:03d}'
    plans = read(prefix.with_suffix('.json'))['plans']
    with np.load(prefix.with_suffix('.npz'), allow_pickle=False) as z:
        impulses = _hand_impulses(z['ticks'], z['paddle'])
        frames = [estimate(rgb, depth, K, T, layout, tabletop=True)
                  for rgb, depth in zip(z['rgb'][:3], z['depth'][:3])]
        np.testing.assert_allclose(frames, z['observed'][:3], atol=1.e-7)
        actions, goal = z['actions'], z['goal']
    history = []
    result = {}
    for k, key in enumerate(('post_probe', 'last'), 1):
        history.append((frames[k-1], actions[k-1], frames[k], impulses[k-1]))
        z, posterior = beam.update(history, layout, encoder)
        np.testing.assert_allclose(posterior, plans[k]['hypotheses'], atol=1.e-7)
        logged = plans[k]['reach']
        if len(logged['queues'][0]) != 3-k:
            raise ValueError('Expected two decisions of decreasing horizon')
        result[key] = search(frames[k], frames[0], layout, goal, beam._points(z, posterior),
                             engine, weights, logged)
    return result


def summarize(rows):
    def stats(group, key):
        trials = [r[key] for r in group]
        counts = {k: sum(t[k] for t in trials) for k in
                  ('original_screened', 'original_hits', 'added', 'added_hits',
                   'obstacle_first', 'obstacle_first_hits')}
        for stage in ('original', 'expanded'):
            counts[stage] = {k: sum(t[stage][k] > 0 for t in trials) for k in ('nominal', 'all_five')}
        return dict(layouts=len(trials), **counts)

    empty = [r for r in rows if r['outcome'] == 'no_reviewed_hit']
    totals = {}
    for row in rows:
        for key in ('post_probe', 'last'):
            planner._sum(totals, row[key]['solver'])
    return dict(outcomes=dict(Counter(r['outcome'] for r in rows)),
                solver=totals, all={k: stats(rows, k) for k in ('post_probe', 'last')},
                no_reviewed_hit={k: stats(empty, k) for k in ('post_probe', 'last')})


def evaluate():
    start = perf_counter()
    engine = Verifier(V33_WEIGHTS, workers=4)
    encoder, weights = load(V22_WEIGHTS), residual.load()
    sources = read(ROOT/'sources.json')
    proofs = {p.name: digest(p) for p in [ROOT/'sources.json', ROOT/'scores/robot.json',
                                          ROOT/'scores/confirm.json']}
    rows = []
    try:
        for study in ('robot', 'confirm'):
            cases = read(ROOT/f'scores/{study}.json')['cases']
            for split in ('low', 'high'):
                src = ROOT/study/split
                for path in [src/'manifest.json', src/'scan.npz', *src.glob('full-*')]:
                    if digest(path) != sources[path.relative_to(ROOT).as_posix()]:
                        raise ValueError(f'Changed input {path}')
                meta = read(src/'manifest.json')
                for name, path in [('v22', V22_WEIGHTS), ('v33', V33_WEIGHTS), ('residual', residual.DEFAULT)]:
                    if digest(path) != meta[name+'_sha256']:
                        raise ValueError('Changed model weights')
                K, T, layout = _scan(src/'scan.npz', meta['scan_sha256'])
                for i in range(6):
                    result = _run(src, i, K, T, layout, engine, encoder, weights)
                    # Read execution labels only after generating every forecast.
                    case, = [r for r in cases if r['split'] == split and r['source_case'] == i]
                    trial = case['full']
                    for k, key in enumerate(('post_probe', 'last'), 1):
                        if result[key]['original']['nominal'] != trial['sensors'][k]['reach']['feasible']:
                            raise ValueError('Archived forecast counts changed')
                    rows.append(dict(study=study, split=split, index=i, outcome=outcome(trial), **result))
                    print(study, split, i, outcome(trial), result['last']['added_hits'],
                          f'elapsed {perf_counter()-start:.1f}s', flush=True)
    finally:
        engine.close()
    return dict(sources=proofs, summary=summarize(rows), cases=rows)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    file = args.folder/'search.json'
    if args.publish:
        if file.exists():
            raise FileExistsError(file)
        save(file, evaluate())
    else:
        compare(evaluate(), read(file), 'offline')
        print('Verified offline search')
