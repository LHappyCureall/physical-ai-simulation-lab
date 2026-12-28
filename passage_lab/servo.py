"""Adapt image cadence to the NEXT contact, independently of later queue stages."""
import numpy as np

from refine_lab import servo as old


class Feedback:
    @staticmethod
    def schedule(cmd):
        return old.schedule(cmd)

    @staticmethod
    def feedback(pose, start, reset, goal, cmd, predicted, tick, previous):
        # Keep the transverse servo. Avoid braking early when an already
        # shifted neighbor is at rest and the target still needs to advance.
        u = cmd[2:4]-cmd[:2]
        u /= max(np.linalg.norm(u), 1.e-8)
        q = old.feedback(pose, start, reset, goal, cmd, predicted, tick, previous)
        visible = np.isfinite(pose[1:]).all(1)
        drift = np.linalg.norm(pose[1:, :2]-reset[1:, :2], axis=1)
        prior = np.linalg.norm(start[1:, :2]-reset[1:, :2], axis=1)
        if visible.any() and np.all(drift[visible] < np.maximum(.016, prior[visible]+.0006)):
            if np.isfinite(pose[0]).all() and np.linalg.norm(pose[0, :2]-goal) > .010:
                q += u*max(0., (previous-q)@u)
        return q*min(1., .010/max(np.linalg.norm(q), 1.e-9))


class Sparse(Feedback):
    @staticmethod
    def schedule(cmd):
        return old.schedule(cmd)[::2]


def select(mode, index, plan):
    if not old.enabled(mode, index, plan):
        return None
    h = plan['horizon']
    leader = h['finalists'][h['selected']]
    first = np.asarray(leader['raw_peaks_mm'])[:, 0].max()
    # The V104 "fixed" arm holds search effort constant, not camera cadence.
    fixed_rate = mode == 'fixed' and h.get('vector', {}).get('mode') != 'fixed'
    # V112 also checks this command, including singleton and recovery decisions.
    warning = h.get('warning', {})
    fast = (warning.get('radius_deg', 0.) >= 20. or warning.get('tail_prob', 0.) >= .15
            or h.get('rescue', {}).get('success', False))
    if (fixed_rate or fast or h.get('vector', {}).get('cautious', False)
            or h['stage'] == 'finish' or first >= 11. or plan['sigma_mm'] >= 4.):
        return Feedback
    return Sparse
