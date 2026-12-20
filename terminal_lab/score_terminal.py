"""Separate entering the last push in a good state from recovering during it."""
import numpy as np

from passage_lab.score import _interval


def pending(row):
    state = row['after']['4']
    return state['executed'] and not state['passed'] and not state['breach']


def terminal(row):
    state = row['after']['4']
    possible = state['best_queue_mm']
    selected = state['selected_queue_mm']
    final = row['success']
    ready = state['passed']
    if final and not ready and not pending(row):
        raise ValueError('A breach or early stop cannot turn into a pass')
    return dict(through_four=ready, retained=ready and final, lost=ready and not final,
                recovered=not ready and final, pending=pending(row),
                possible=pending(row) and possible is not None and possible <= 10.,
                selected=pending(row) and selected is not None and selected <= 10.,
                fifth=len(row['strokes']) == 5,
                new_breach=not state['breach'] and row['peak_mm'] > 20.,
                short=pending(row) and state['short_over_10'],
                short_recovered=pending(row) and state['short_over_10'] and final)


def summary(rows):
    labels = [terminal(r) for r in rows]
    return dict(trials=len(rows), **{k: sum(int(x[k]) for x in labels) for k in labels[0]})


def comparison(cases, a, b, draws):
    """All-layout changes are additive. Common-pending results are descriptive."""
    left, right = [[terminal(c[m]) for c in cases] for m in (a, b)]
    changes = {}
    for key in ('through_four', 'recovered', 'lost', 'new_breach'):
        d = np.array([int(y[key])-int(x[key]) for x, y in zip(left, right)])
        changes[key] = dict(count=int(d.sum()), rate_difference=float(d.mean()),
                            ci95=_interval(d[draws].mean(1)))
    matched = [i for i, (x, y) in enumerate(zip(left, right)) if x['pending'] and y['pending']]
    subset = dict(layouts=len(matched))
    for mode, values in ((a, left), (b, right)):
        subset[mode] = {k: sum(int(values[i][k]) for i in matched)
                        for k in ('short', 'possible', 'selected', 'recovered', 'new_breach')}
    return dict(changes=changes, pending_both=subset)


def onset(rows, info, draws):
    """Event scores reflect classification costs. Estimate class recall by layout."""
    grouped = np.zeros((len(rows), 3, 3), dtype=int)
    for i, r in enumerate(rows):
        for s in r['searches']:
            if 'same_action' in s:
                item = s['same_action']
                y = min(2, s['target_onsets'])
                if y != min(2, item['event_count']):
                    raise ValueError('Inconsistent onset labels')
                grouped[i, y, np.argmax(item['event_p'])] += 1
    totals = grouped.sum(axis=0)
    np.testing.assert_array_equal(totals, info['confusion'])
    counts, correct = grouped.sum(axis=2), grouped.diagonal(axis1=1, axis2=2)
    n = counts[draws].sum(axis=1)
    hits = correct[draws].sum(axis=1)
    recall = np.divide(hits, n, out=np.full(n.shape, np.nan), where=n > 0)
    result = {}
    for i, label in enumerate(('none', 'one', 'multiple')):
        observed = int(totals[i].sum())
        predicted = int(totals[:, i].sum())
        tp = int(totals[i, i])
        result[label] = dict(observed=observed, predicted=predicted, correct=tp,
                             recall=tp/observed if observed else None,
                             precision=tp/predicted if predicted else None,
                             recall_ci95=_interval(recall[:, i]))
    return dict(classes=result, balanced_accuracy_ci95=_interval(recall.mean(axis=1)),
                majority_accuracy=float(totals.sum(1).max()/totals.sum()) if totals.any() else None)
