"""Independent V148 promotion thresholds; incomplete trajectories cannot satisfy the rotation gate."""
from brake_lab.criteria import review as baseline_rules


def review(gate,paired,cold_exact,windows,upper,twins):
    def arms(study):
        return dict(v140=study['v144'],full=study['full'])
    out = baseline_rules(arms(gate),arms(paired),cold_exact==12 and twins==12,windows,upper)
    out['checks']['exact_tapes'] = cold_exact==12
    out['checks']['closed_loop_repeat'] = twins==12
    return out
