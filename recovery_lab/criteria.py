"""V88 promotion conditions frozen before calibration and independent tests."""

def gate(baseline, trial):
    if baseline['layouts']!=12 or trial['layouts']!=12:
        raise ValueError('Require 12 full qualification pairs')
    return dict(qualification=trial['successes']>=max(6,baseline['successes']+2),
                drift=trial['breaches']<=baseline['breaches'],
                budget=trial['p95_ms']<100.)


def select(gates, baseline, trial, upper, windows, retained):
    if baseline['layouts']!=108 or trial['layouts']!=108:
        raise ValueError('Require the full independent cohort')
    tests = dict(gates, retained=retained, placements=trial['successes']>=max(54,baseline['successes']+1),
                 independent_drift=trial['breaches']<=baseline['breaches'],
                 independent_budget=trial['p95_ms']<100.,
                 stable_orientation=windows>=30 and 0.<=upper<10.)
    return dict(checks=tests, default='full' if all(tests.values()) else 'v46')
