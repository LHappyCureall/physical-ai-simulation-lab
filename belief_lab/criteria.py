"""Independent V152 promotion thresholds; incomplete trajectories cannot satisfy the rotation gate."""
from brake_lab.criteria import review as baseline_rules


def review(gate,paired,exact_pairs,windows,upper,twins):
    def arms(study):
        return dict(v140=study['v148'],full=study['full'])
    out = baseline_rules(arms(gate),arms(paired),exact_pairs==24 and twins==12,windows,upper)
    out['checks']['exact_pairs'] = exact_pairs==24
    out['checks']['closed_loop_repeat'] = twins==12
    return out
