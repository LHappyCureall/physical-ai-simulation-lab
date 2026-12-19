"""Independent checks on measured peaks, splits and paired offline calibration."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from object_lab.score import save
from pose_lab.audit import compare, read
from . import critic, experience, learn
from .score_metrics import calibration, measurements


def interval(before, after, groups):
    """Change in mean loss. Resample whole layouts with all policies and strokes."""
    _, index = np.unique(groups, return_inverse=True)
    delta = np.asarray(before)-np.asarray(after)
    totals, counts = np.bincount(index, weights=delta), np.bincount(index)
    sample = np.random.default_rng(39097).integers(len(counts), size=(5000, len(counts)))
    distribution = totals[sample].sum(1)/counts[sample].sum(1)
    return dict(layouts=len(counts), reduction=float(delta.mean()),
                ci95=np.percentile(distribution, [2.5, 97.5]).tolist())


def inspect(folder):
    with np.load(folder/'replay.npz', allow_pickle=False) as z:
        data = dict(z)
    learn.validate(data)
    y = data['y']
    rows = read(folder/'replay.json')['episodes']
    splits, groups = {}, np.empty(len(y), int)
    measured = y[:, 5] == 0
    missed_peaks = np.zeros(len(y), bool)
    for case, record in enumerate(rows):
        key = record['source']
        study, block, side, name = key.split('/')
        i = int(name.split('-')[-1])
        layout = (study, block, side, i)
        group = experience.group(side, i)
        ids = y[:, 7] == case
        if (group != record['split'] or not ids.any()
                or np.any(y[ids, 6] != experience.GROUPS.index(group))):
            raise ValueError('Layout split mismatch')
        groups[ids] = splits.setdefault(layout, len(splits))
        with np.load(experience.ARCHIVE/(key+'.npz'), allow_pickle=False) as z:
            result, strokes = measurements(z)
        ids &= measured
        raw = y[ids]
        np.testing.assert_allclose(raw[:, 10]*1000, [s['peak_mm'] for s in strokes[1:]], atol=.0001)
        np.testing.assert_array_equal(raw[:, 3], [s['pair_contact'] for s in strokes[1:]])
        np.testing.assert_array_equal(raw[:, 1], [s['peak_mm'] > 20 for s in strokes[1:]])
        np.testing.assert_array_equal(raw[:, 2], [False]*(len(strokes)-2)+[result['success']])
        missed_peaks[ids] = [s['peak_mm'] > 20 >= max(s['endpoint_mm']) for s in strokes[1:]]
    if len(rows) != len(np.unique(y[:, 7])):
        raise ValueError('Unexpected case count')
    ledger = {}
    for j, split in enumerate(experience.GROUPS):
        mask = (y[:, 6] == j) & measured
        ledger[split] = dict(layouts=len(np.unique(groups[mask])), strokes=int(mask.sum()),
                             missed_by_endpoint=int(missed_peaks[mask].sum()),
                             artificial=int(((y[:, 6] == j) & ~measured).sum()))
    ids = (y[:, 6] == experience.GROUPS.index('test')) & measured
    x, test = data['x'][ids], y[ids]
    terminal = test[:, 4] == 1
    scores, brier, utility = {}, [], []
    for name in ('no_event', 'weights'):
        w = critic.load(folder/f'{name}.npz')
        q, risk, _ = critic.predict(w, x)
        _, prior_to_calibration, _ = critic.predict(w, x, calibrated=False)
        scores[name] = dict(raw=calibration(prior_to_calibration, test[:, 1]),
                            calibrated=calibration(risk, test[:, 1]))
        brier.append((test[:, 1]-risk)**2)
        utility.append(np.abs(test[terminal, 0]-q[terminal]))
    return dict(ledger=ledger, calibration=scores,
                risk=interval(*brier, groups[ids]), utility=interval(*utility, groups[ids][terminal]))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    file = args.folder/'paired.json'
    result = inspect(args.folder)
    if args.publish:
        if file.exists():
            raise FileExistsError(file)
        save(file, result)
    else:
        compare(result, read(file), 'paired')
    print(result['ledger'], result['risk'], result['utility'])
