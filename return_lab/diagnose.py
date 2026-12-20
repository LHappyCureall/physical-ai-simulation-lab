"""Separate slow early progress, solver stops and misses on the final approach."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read


def signed_shortfall(xy, goal):
    axis = goal-xy[0]
    return 1000.*((goal-xy)@axis)/np.linalg.norm(axis)


def classify(row):
    if row['success']:
        return 'pass'
    if row['peak_mm'] > 20.:
        return 'breach'
    if len(row['strokes']) < 5:
        if row['stop_reason'] == 'no verified trajectory within drift limit':
            return 'search_stop'
        return 'other_stop'
    last = row['last_chance']
    if last['best_reviewed_mm'] > 10.:
        return 'no_predicted_hit'
    if last['predicted_mm'] > 10.:
        return 'passed_over_hit'
    return 'miss_after_predicted_hit'


def trial(stem, row, mode, hashes):
    files = [stem.with_suffix(suffix) for suffix in ('.json','.npz')]
    for f in files:
        if digest(f) != hashes[f.relative_to(stem.parents[2]).as_posix()]:
            raise ValueError('Changed recording')
    log = read(files[0])
    plans = log['plans']
    with np.load(files[1], allow_pickle=False) as z:
        xy = z['state'][z['ticks'], 0, :2].astype(float)
        goal = z['goal'].astype(float)
    residual = signed_shortfall(xy, goal)
    np.testing.assert_allclose(max(0., residual[-1]), row['shortfall_mm'], atol=1.e-6)
    if mode == 'full':
        for p in plans[1:]:
            if 'horizon' in p:
                expected = float(np.clip((p['estimated_friction']-.28)/.15,0.,1.))
                # Online inference forms the ratio in float32 before JSON conversion.
                np.testing.assert_allclose(p['horizon']['adapt'], expected, rtol=0., atol=5.e-7)
    probe = plans[1] if len(plans) > 1 else {}
    return dict(category=classify(row), pushes=len(xy)-1,
                route=row['first_route'], friction=log['properties']['friction'][0],
                inferred=probe.get('estimated_friction'), gain=probe.get('horizon',{}).get('adapt'),
                axial_mm=residual.tolist(), short=bool(residual[-1] > 10.))


def mean(items):
    return float(np.mean(items)) if items else None


def describe(rows, mode):
    trials = [c[mode] for c in rows]
    active = [t for t in trials if t['inferred'] is not None]
    gains = [t['gain'] for t in active if t['gain'] is not None]
    return dict(n=len(trials), outcomes=dict(Counter(t['category'] for t in trials)),
                terminal_short=sum(t['short'] for t in trials),
                short_in_search_stops=sum(t['short'] and t['category']=='search_stop' for t in trials),
                mean_positive_shortfall_mm=[mean([max(t['axial_mm'][min(k,t['pushes'])],0.)
                                                 for t in trials]) for k in range(6)],
                friction_observations=len(active), mean_mu=mean([t['inferred'] for t in active]),
                mean_absolute_mu_error=mean([abs(t['inferred']-t['friction']) for t in active]),
                gain_count=len(gains), mean_gain=mean(gains), gain_above_half=sum(g>.5 for g in gains))


def diagnostic(root):
    report = read(root/'scores/paired.json')
    hashes = read(root/'scores/sources.json')
    cases = []
    for c in report['cases']:
        pair = dict(split=c['split'], case=c['case'])
        for mode in ('v46','full'):
            stem = root/'paired'/c['split']/f"{mode}-{c['case']:03d}"
            pair[mode] = trial(stem, c[mode], mode, hashes)
        cases.append(pair)
    lost = [c for c in cases if c['v46']['category']=='pass' and c['full']['category']!='pass']
    gained = [c for c in cases if c['full']['category']=='pass' and c['v46']['category']!='pass']
    change = report['paired']['v46_vs_full']
    if (len(lost),len(gained)) != (change['lost'],change['gained']):
        raise ValueError('Mismatched pair labels')
    cohorts = dict(all=cases, lost=lost, gained=gained,
                   low=[c for c in cases if c['split']=='low'], high=[c for c in cases if c['split']=='high'])
    data = {k:{m:describe(group,m) for m in ('v46','full')} for k, group in cohorts.items()}
    return dict(summary=data, cases=cases, paired_sha256=digest(root/'scores/paired.json'))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    dst = args.root/'scores/diagnostic.json'
    out = diagnostic(args.root)
    if args.publish:
        if dst.exists():
            raise FileExistsError(dst)
        save(dst, out)
    else:
        compare(out, read(dst), 'V48 diagnostic')
    print(out['summary']['all'])
