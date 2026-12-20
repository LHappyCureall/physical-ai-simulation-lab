"""Causal visual correction of a planned push. All coordinates are in metres."""
import numpy as np

HZ = 240
PERIOD = 16
FIRST = 48
LIMIT = .010


def enabled(mode, index, plan):
    return bool(index and mode not in ('blind', 'v38') and plan['commands']
                and plan['horizon']['body'] == 0)


def schedule(cmd):
    return range(FIRST, int(np.floor(cmd[4]*HZ)), PERIOD)


def feedback(pose, start, reset, goal, cmd, predicted, tick, previous):
    """Shift the remaining path smoothly. Missing silhouettes never use a simulated pose."""
    delta = cmd[2:4]-cmd[:2]
    length = np.linalg.norm(delta)
    along = delta/max(length, 1.e-9)
    across = np.array([-along[1], along[0]])
    tau = np.clip(tick/(HZ*cmd[4]), 0., 1.)
    # The first part of each command closes the gap to the contact face.
    progress = .5-.5*np.cos(np.pi*tau)
    travel = max(0., (1.-progress)*length)
    dy = np.zeros(2)
    if np.isfinite(pose[0]).all():
        now = pose[0, :2]
        forecast = predicted[0, :2]-start[0, :2]
        moved = now-start[0, :2]
        # Estimate where we are on the forecast from the measured longitudinal
        # advance. Arm lag makes the command clock a poor pose predictor.
        ratio = np.clip((along@moved)/max(.008, along@forecast), 0., 1.)
        lateral = across@(ratio*forecast-moved)
        if ratio > .18 and np.linalg.norm(moved) < length+.020:
            dy += across*np.clip(.52*lateral, -.0035, .0035)
        if np.linalg.norm(goal-now) < .008:
            dy -= along*min(.009, travel+.001)
    visible = np.isfinite(pose[1:]).all(1)
    if visible.any():
        drift = np.linalg.norm((pose[1:, :2]-reset[1:, :2])[visible], axis=1).max()
        if drift > .016:
            braking = np.clip(1.5*(drift-.016)+.001, 0., min(.009, travel+.002))
            dy -= along*max(0., braking+dy@along)
    # Do not accelerate back into a piece after a late braking decision.
    dy -= along*max(0., float((dy-previous)@along))
    if not np.isfinite(pose[0]).all():
        dy += across*(previous@across)
    dy *= min(1., LIMIT/max(1.e-9, np.linalg.norm(dy)))
    return dy


def ramp(current, desired, left):
    """Rate-limit the visual command even if registration changes abruptly."""
    change = desired-current
    distance = np.linalg.norm(change)
    return current+change*min(1./max(1, min(left, 8)), .00085/max(distance, 1.e-9))
