"""V60 search cost, fourth-push transitions and final longitudinal shortfall."""
import numpy as np

from passage_lab.score import _interval
from refine_lab.score import _mean
from refine_lab.score_metrics import timing
from terminal_lab.score_terminal import pending

DEADLINE = 100.


def deadline(info, times):
    if info['decisions'] != len(times):
        raise ValueError('Timing denominator mismatch')
    under = sum(t < DEADLINE for t in times)
    info.update(under_100_ms=under, at_least_100_ms=len(times)-under,
                p95_under_100_ms=info['p95_ms'] < DEADLINE if times else None)


def targets(full):
    return dict(success_rate=full['successes']/full['trials'],
                at_least_65_percent=100*full['successes'] >= 65*full['trials'],
                search_p95_under_100_ms=full['search']['p95_under_100_ms'])


def _cost(searches):
    times = [s['planning_ms'] for s in searches]
    info = timing(times)
    deadline(info, times)
    return dict(search=info, executed=sum(bool(s['queue_length']) for s in searches),
                proposed=sum(s['proposed'] for s in searches),
                verified=sum(s['verified'] for s in searches),
                rollout_ticks=sum(s['solver']['ticks'] for s in searches),
                mean_proposed=_mean(searches, 'proposed'), mean_verified=_mean(searches, 'verified'))


def timings(info, rows):
    searches = [s for r in rows for s in r['searches']]
    deadline(info['search'], [s['planning_ms'] for s in searches])
    deadline(info['all_calls'], [t for r in rows for t in r['planning_ms']])
    if 'post_probe' in info:
        deadline(info['post_probe'], [t for r in rows for t in r['planning_ms'][1:]])
    for stage, data in info.get('stages', {}).items():
        deadline(data['search'], [s['planning_ms'] for s in searches if s['stage'] == stage])
    info['work'] = dict(overall=_cost(searches),
                        by_push={str(k+1): _cost([s for s in searches if s['stroke'] == k])
                                 for k in range(1, 5)})


def trajectory(row):
    """Carry a stopped state forward. Track any breach separately from underpush."""
    third, fourth = row['after']['3'], row['after']['4']
    late = pending(row) and fourth['short_over_10']
    short = row['shortfall_mm'] > 10.
    executed = len(row['strokes']) == 5
    return dict(through_three=third['passed'],
                gained_four=not third['passed'] and fourth['passed'],
                lost_four=third['passed'] and not fourth['passed'],
                short_final=short, short_final_without_breach=short and row['peak_mm'] <= 20.,
                pending_and_short=late, short_received_fifth=late and executed,
                still_short=late and short, short_recovered=late and row['success'],
                new_short=not fourth['short_over_10'] and short,
                fourth_breach=not third['breach'] and fourth['breach'])


def progress(info, rows):
    labels = [trajectory(row) for row in rows]
    counts = {k: sum(int(r[k]) for r in labels) for k in labels[0]}
    if (counts['through_three']+counts['gained_four']-counts['lost_four'] != info['terminal']['through_four']
            or counts['short_final'] != info['short_over_10_mm']
            or counts['pending_and_short'] != info['terminal']['short']
            or counts['short_recovered'] != info['terminal']['short_recovered']):
        raise ValueError('Inconsistent fourth- or fifth-push labels')
    info['progress'] = counts


def paired(cases, a, b, draws):
    def effect(x):
        return dict(difference=float(x.mean()), ci95=_interval(x[draws].mean(axis=1)))

    def measures(r):
        after = r['after']
        three, four = (int(after[k]['passed']) for k in ('3', '4'))
        return dict(through_three=three, fourth_net=four-three, fifth_net=int(r['success'])-four,
                    short_without_breach=int(trajectory(r)['short_final_without_breach']),
                    proposed_per_layout=sum(s['proposed'] for s in r['searches']),
                    rollout_ticks_per_layout=sum(s['solver']['ticks'] for s in r['searches']))
    values = [(measures(c[a]), measures(c[b])) for c in cases]
    result = {k: effect(np.array([right[k]-left[k] for left, right in values]))
              for k in values[0][0]}
    common = [c for c in cases if all(pending(c[m]) and c[m]['after']['4']['short_over_10']
                                      for m in (a, b))]
    both = result['pending_and_short_both'] = dict(layouts=len(common))
    for m in (a, b):
        both[m] = dict(recovered=sum(c[m]['success'] for c in common),
                       still_short=sum(c[m]['shortfall_mm'] > 10. for c in common),
                       received_fifth=sum(len(c[m]['strokes']) == 5 for c in common))
    return result
