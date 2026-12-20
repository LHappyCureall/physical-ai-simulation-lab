"""Reduce image rate on predicted quiet approaches, retaining full-rate braking."""
from refine_lab import servo


class Sparse:
    feedback = staticmethod(servo.feedback)

    @staticmethod
    def schedule(cmd):
        return servo.schedule(cmd)[::2]


def select(mode, index, plan):
    if not servo.enabled(mode, index, plan):
        return None
    if mode in ('fixed', 'v42'):
        return servo
    h = plan['horizon']
    # The decision is made using only the predicted trajectory and its
    # material spread, before acquiring any within-push frames.
    if h['stage'] == 'finish' or h['peak_mm'] >= 13. or plan['sigma_mm'] >= 3.:
        return servo
    return Sparse
