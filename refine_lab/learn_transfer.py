"""Compare frozen V41 endpoint corrections on identical actions from V38."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from horizon_lab.robot import protocol as v40
from horizon_lab.score_metrics import measurements
from object_lab.observations import digest
from object_lab.score import save
from pose_lab.arm_score import HZ
from pose_lab.audit import compare, read
from sequence_lab.score import _check_log, _check_shortlist
from unified_lab.arm_score import _scan
from unified_lab.vision import estimate
from . import correct, learn
from .robot import BUDGET, protocol

BOOTSTRAP, SEED = 5000, 41104


def summarize(data, models):
    """Resample complete layouts, including every policy and stroke on a draw."""
    err = {k:learn.errors(data, model) for k,model in models.items()}
    out = learn.report(data, models)
    _, ids = np.unique(data['layout'], return_inverse=True)
    counts = np.bincount(ids)
    sample = np.random.default_rng(SEED).integers(len(counts), size=(BOOTSTRAP, len(counts)))
    out['comparisons'] = {}
    for base in ('raw', 'uniform'):
        result = {}
        for metric, reference in err[base].items():
            change = reference-err['weights'][metric]
            totals = np.bincount(ids, weights=change)
            action = totals[sample].sum(1)/counts[sample].sum(1)
            layout = (totals/counts)[sample].mean(1)
            result[metric] = dict(action_gain=float(change.mean()),
                ci95=np.percentile(action, [2.5, 97.5]).tolist(),
                equal_layout_gain=float(np.mean(totals/counts)),
                layout_ci95=np.percentile(layout, [2.5, 97.5]).tolist())
        out['comparisons'][base+'_vs_weights'] = result
    return out


def episode(src, index, split, scan, reset, goal):
    """Regenerate camera poses and align only the first command of each queue."""
    stem = src/f'v38-{index:03d}'
    log = read(stem.with_suffix('.json'))
    if (log['case'], log['mode'], log['split']) != (index, 'v38', split):
        raise ValueError('Wrong episode identity')
    K, T, geometry = scan
    rows = []
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        _check_log(z, log, BUDGET)
        if 'servo_ticks' in z and len(z['servo_ticks']):
            raise ValueError('V38 actions should have no visual servo updates')
        np.testing.assert_allclose(z['initial'], reset, rtol=0., atol=1.e-7)
        np.testing.assert_allclose(z['goal'], goal, rtol=0., atol=1.e-7)
        np.testing.assert_array_equal(z['K'], K)
        np.testing.assert_array_equal(z['T'], T)
        rgb, depth, obs = z['rgb'], z['depth'], z['observed']
        actions = z['actions']
        for k, cmd in enumerate(actions):
            pose = estimate(rgb[k], depth[k], K, T, geometry, tabletop=True)
            np.testing.assert_allclose(pose, obs[k], atol=1.e-6, rtol=0.)
            if k:
                plan = log['plans'][k]
                _check_shortlist(plan, 'sequence', pose, geometry)
                rows.append(dict(command=cmd, start=pose, origin=origin, goal=goal,
                                 prediction=np.asarray(plan['predicted'][0])))
            else:
                origin = pose
        outcome, strokes = measurements(z)
        end = z['state'][z['ticks'][2:], 0, :7]
    if len(strokes) != len(actions) or len(rows) != len(end):
        raise ValueError('Missing stroke in V38 episode')
    for k, row in enumerate(rows, 1):
        row.update(target=end[k-1], failed=not outcome['success'], stroke=k,
                   repeated=bool(strokes[k]['pair_contact'] and strokes[k-1]['pair_contact']))
    return rows


def fresh(root, hashes):
    known = {tuple(np.r_[s[:, :2].ravel(), goal]) for block in ('paired','holdout','reserve')
             for split in ('low','high') for s, goal, _ in v40(block)[2](split)}
    modes, splits, make = protocol('paired')
    rows, cases = [], []
    for split in ('low', 'high'):
        src = root/'paired'/split
        meta = read(src/'manifest.json')
        layouts = make(split)
        names = sorted(f'{m}-{i:03d}' for m in modes for i in range(len(layouts)))
        if (meta['block'] != 'paired' or meta['split'] != split or meta['seed'] != splits[split][0]
                or sorted(meta['recordings']) != names or meta['hz'] != HZ
                or meta['stroke_budget'] != BUDGET
                or meta['model_sha256'] != hashes['learning/weights.npz']
                or meta['uniform_sha256'] != hashes['learning/uniform.npz']):
            raise ValueError('Incomplete V42 cohort or wrong frozen checkpoints')
        scan = _scan(src/'scan.npz', meta['scan_sha256'])
        for file in [src/'manifest.json',src/'scan.npz',*sorted(src.glob('v38-*.*'))]:
            hashes[file.relative_to(root).as_posix()] = digest(file)
        for i, (reset, goal, _) in enumerate(layouts):
            key = tuple(np.r_[reset[:, :2].ravel(), goal])
            if key in known:
                raise ValueError('Duplicate or training layout')
            known.add(key)
            actions = episode(src, i, split, scan, reset, goal)
            rows.extend(dict(**row, layout=len(cases), part=2) for row in actions)
            cases.append(dict(case=i, split=split, actions=len(actions)))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}, cases


def audit(root, historical=False, publish=False):
    path = root/'learning'
    dest = path/('historical.json' if historical else 'transfer.json')
    if publish and dest.exists():
        raise FileExistsError(dest)
    files = {name:path/(name+'.npz') for name in ('uniform','weights')}
    models = dict(raw=None, **{k:correct.load(v) for k,v in files.items()})
    hashes = {v.relative_to(root).as_posix():digest(v) for v in files.values()}
    if historical:
        hashes['learning/replay.npz'] = digest(path/'replay.npz')
        with np.load(path/'replay.npz', allow_pickle=False) as archive:
            data = learn.take(dict(archive), 2)
        cases = None
    else:
        data, cases = fresh(root, hashes)
    summary = summarize(data, models)
    info = dict(bootstrap=BOOTSTRAP, seed=SEED, summary=summary, cases=cases, hashes=hashes)
    if publish:
        save(dest, info)
    else:
        compare(info, read(dest), 'paired prediction gains')
    return summary


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--historical', action='store_true', help='Use the old V40 reserve block')
    cli.add_argument('--publish', action='store_true')
    opts = cli.parse_args()
    print(audit(opts.root, opts.historical, opts.publish))
