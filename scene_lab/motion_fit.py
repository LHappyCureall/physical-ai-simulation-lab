"""Infer a planar guide from two tracked points on a moving panel.

The ordered markers span 70% of the width and sit 12 mm in front of the
panel centre. The estimator sees XY measurements in metres, including a
closed first frame. It has no joint, motor, camera or object metadata.
"""
import numpy as np


_MIN_TRAVEL = .010       # largest endpoint displacement, metres
_SLIDE_ANGLE = .035      # radians
_HINGE_ANGLE = .070      # leave a gap for ambiguous, weak rotations
_MAX_ERROR = .004        # metres per marker, RMS across the retained frames


def _solve(pair):
    """Fit one complete track. Complex numbers represent world X + iY."""
    middle = pair.mean(axis=1)
    half = (pair[:, 1] - pair[:, 0]) / 2
    heading = half / np.abs(half)
    angles = np.angle(heading * heading[0].conjugate())
    peak = np.argmax(np.abs(angles))
    angle = angles[peak]
    if np.max(np.abs(pair - pair[0])) < _MIN_TRAVEL:
        return None

    offsets = np.array([-1., 1.])
    if abs(angle) <= _SLIDE_ANGLE:
        # Orthogonal line fit. Choose the axis sign by excursion from rest.
        xy = np.column_stack((middle.real, middle.imag))
        delta = xy - xy.mean(axis=0)
        axis = np.linalg.svd(delta, full_matrices=False)[2][0]
        travel = (xy - xy[0]) @ axis
        extreme = travel[np.argmax(np.abs(travel))]
        if abs(extreme) < _MIN_TRAVEL:
            return None
        if extreme < 0:
            axis = -axis
        guide = middle.mean() + (delta @ axis) * complex(*axis)
        prediction = guide[:, None] + half.mean() * offsets
        joint = dict(kind="slide", axis=axis.tolist(), reason="linear motion")
    elif abs(angle) >= _HINGE_ANGLE:
        # middle[t] = pivot + heading[t] * arm. Both pivot and arm
        # are unknown 2-D vectors. Centering eliminates the intercept.
        u = heading - heading.mean()
        arm = np.vdot(u, middle - middle.mean()) / np.vdot(u, u).real
        pivot = middle.mean() - heading.mean() * arm
        prediction = pivot + heading[:, None] * (arm + np.abs(half).mean() * offsets)
        joint = dict(kind="hinge", pivot=[float(pivot.real), float(pivot.imag)],
                     turn=int(np.sign(angle)), reason="rotation about a common pivot")
    else:
        return None

    rms = np.sqrt(np.mean(np.abs(prediction - pair)**2))
    return (float(rms), joint) if rms <= _MAX_ERROR else None


def fit(points):
    """Return a JSON-safe estimate from (time, left/right, x/y) in metres.

    Axis points along the observed slide. Turn is +1 for counterclockwise
    motion and -1 for clockwise. An unobservable joint has kind "unknown".
    Rest geometry is always computed from frame zero alone when available.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 3 or points.shape[1:] != (2, 2):
        raise ValueError("Expected (T, 2, 2) marker positions in metres")
    result = dict(kind="unknown", pivot=None, axis=None, turn=0, center=None,
                  yaw=0., width=0., reason="missing or degenerate rest pair")
    finite = np.isfinite(points).all(axis=(1, 2))
    if not len(points) or not finite[0]:
        return result
    xy = points[finite]
    pair = xy[:, :, 0] + 1j * xy[:, :, 1]
    span = pair[:, 1] - pair[:, 0]
    if abs(span[0]) < .010:
        return result
    center = pair[0].mean() + .012j * span[0] / abs(span[0])
    result.update(center=[float(center.real), float(center.imag)],
                  yaw=float(np.angle(span[0])), width=float(abs(span[0]) / .70))
    # The short pull rotates less than a quarter turn. Exclude reversed
    # marker identities as well as collapsed pairs before fitting a pivot.
    pair = pair[(np.abs(span) >= .010) & ((span * span[0].conjugate()).real > 0)]
    if len(pair) < 2 or np.max(np.abs(pair - pair[0])) < _MIN_TRAVEL:
        return dict(result, reason="insufficient motion")
    solution = _solve(pair)
    if solution is None and len(pair) >= 4:
        # One bad detection is recoverable with three agreeing frames.
        # Never discard the closed observation or replace it with a moving one.
        candidates = (_solve(np.delete(pair, i, axis=0)) for i in range(1, len(pair)))
        solution = min((s for s in candidates if s is not None),
                       key=lambda s: s[0], default=None)
    if solution is None:
        return dict(result, reason="ambiguous or inconsistent motion")
    return dict(result, **solution[1])
