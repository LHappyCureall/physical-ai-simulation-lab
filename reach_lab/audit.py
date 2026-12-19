"""Verify fixed V35–36 training, controller decisions and independent outcomes."""
from argparse import ArgumentParser
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from object_lab.observations import digest
from object_lab.score import save
from pose_lab.audit import compare, read
from . import arm_score, learn, residual_audit
from .robot import protocol


STUDIES = {'robot': False, 'confirm': True, 'lateral': 'lateral'}
CHECKS = ('residual', 'learning', *STUDIES, 'summary')


def sources(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): digest(p)
            for folder in ('residual', 'learning', *STUDIES)
            for p in sorted((root/folder).rglob('*'))
            if p.is_file() and (p.suffix in ('.npz', '.json') or p.name == 'scan.png')}


def success(trial):
    return trial['final_mm'] <= 10. and trial['max_endpoint_mm'] <= 20.


def outcome(trial):
    """Use actual labels only to diagnose the completed evaluation."""
    if success(trial):
        return 'success'
    if trial['strokes'] != 3:
        return 'early_end'
    prior = trial['sensors'][:-1]
    if any(row['neighbor_endpoint_mm'] > 20. for row in prior):
        return 'prior_breach'
    final = trial['sensors'][-1]['reach']
    if final['chosen_hit']:
        return 'execution_miss'
    if final['feasible']:
        return 'ranking_miss'
    if final.get('nominal_hits', 0):
        return 'filtered_hit'
    return 'no_reviewed_hit'


def summarize(studies):
    """Pool only matching policies on unrotated layouts. Keep the stress study separate."""
    diagnostics = {}
    for key, study in studies.items():
        modes, splits, _ = protocol(STUDIES[key])
        cases = study['cases']
        if len(cases) != sum(splits[s][1] for s in ('low', 'high')):
            raise ValueError('Incomplete study')
        diagnostics[key] = {}
        for mode in modes:
            labels = [outcome(row[mode]) for row in cases]
            if labels.count('success') != study[mode]['within_10_mm_and_limit']:
                raise ValueError('Inconsistent task labels')
            diagnostics[key][mode] = dict(counts=dict(Counter(labels)), by_case=labels)
    cases = [row for cohort in ('robot', 'confirm') for row in studies[cohort]['cases']]
    pairs = Counter((success(r['v34']), success(r['full'])) for r in cases)
    gained, lost = pairs[False, True], pairs[True, False]
    n = gained+lost
    p = min(1., 2*sum(comb(n, k) for k in range(min(gained, lost)+1))/2**n)
    combined = dict(layouts=len(cases), gained=gained, lost=lost, both=pairs[True, True],
                    neither=pairs[False, False], exact_mcnemar_p=p)
    for m in ('v34', 'full'):
        rows = [r[m] for r in cases]
        combined[m] = dict(successes=sum(map(success, rows)),
                           mean_final_mm=float(np.mean([r['final_mm'] for r in rows])),
                           mean_drift_mm=float(np.mean([r['max_endpoint_mm'] for r in rows])),
                           breaches=sum(r['max_endpoint_mm'] > 20 for r in rows),
                           timing=arm_score._timing([s['planning_ms'] for r in rows
                                                     for s in r['sensors'] if 'reach' in s]))
    trials = [row[m] for k, study in studies.items() for row in study['cases']
              for m in protocol(STUDIES[k])[0]]
    calls = [s for trial in trials for s in trial['sensors'] if 'reach' in s]
    return dict(ordinary=combined, trials=len(trials),
                search=arm_score._timing([s['planning_ms'] for s in calls]),
                all_calls=arm_score._timing([t for r in trials for t in r['planning_ms']]),
                post_probe=arm_score._timing([t for r in trials for t in r['planning_ms'][1:]]),
                solver_ticks=sum(s['reach']['solver']['ticks'] for s in calls),
                unconverged=sum(s['reach']['solver']['unconverged'] for s in calls),
                outcomes=diagnostics,
                definition='Terminal central forecasts for the last action. Filtering uses single-point '
                           'nominal hits only for V35 and V36. Unexecuted alternatives have no labels.')


def audit(root, keys=CHECKS, gpu=False, full=False):
    root = Path(root)
    compare(sources(root), read(root/'sources.json'), 'inputs')
    for key in keys:
        if key == 'residual':
            residual_audit.audit(root/'residual', retrain=full)
        elif key == 'learning':
            learn.audit(root/'learning', full=full)
        elif key == 'summary':
            rows = {k: read(root/f'scores/{k}.json') for k in STUDIES}
            compare(summarize(rows), read(root/'scores/summary.json'), 'summary')
        elif key in STUDIES:
            results = arm_score.evaluate_both(root/key, root/'learning/weights.npz', gpu, STUDIES[key])
            compare(results, read(root/f'scores/{key}.json'), key)
        else:
            raise ValueError(key)
        print('Verified', key, flush=True)


def publish(root, gpu=False):
    root = Path(root)
    if (root/'sources.json').exists():
        raise FileExistsError('Refusing to replace a published manifest')
    before = sources(root)
    residual_audit.audit(root/'residual')
    learn.audit(root/'learning')
    studies = {}
    for key, condition in STUDIES.items():
        result = arm_score.evaluate_both(root/key, root/'learning/weights.npz', gpu, condition)
        studies[key] = result
        save(root/f'scores/{key}.json', result)
    save(root/'scores/summary.json', summarize(studies))
    if sources(root) != before:
        raise RuntimeError('Changed study inputs during scoring')
    save(root/'sources.json', before)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--keys', nargs='+', choices=CHECKS, default=CHECKS)
    cli.add_argument('--full', action='store_true', help='Regenerate experience and all four training runs')
    cli.add_argument('--gpu', action='store_true', help='Also regenerate CUDA proposals for the V34 baseline')
    cli.add_argument('--publish', action='store_true', help='Score new studies in an unpublished directory')
    args = cli.parse_args()
    if args.publish:
        publish(args.root, args.gpu)
    else:
        audit(args.root, args.keys, args.gpu, args.full)
