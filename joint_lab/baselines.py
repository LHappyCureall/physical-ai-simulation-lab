"""V12 open-loop comparisons using the V11 inverse model or known parameters."""
from math import cos, sin
import numpy as np
from scipy.optimize import least_squares

from scene_lab.motion_predict import estimate
from scene_lab.motion_protocol import TAG_OFFSET, TAG_X, THICKNESS, force
from .protocol import HORIZON, HZ, PREFIX, STRIDE


def _estimate(points, actions, with_drag):
    points = np.asarray(points, dtype=float)
    actions = np.asarray(actions, dtype=float)
    if points.ndim != 4 or points.shape[1:] != (PREFIX+1, 2, 2):
        raise ValueError("Expected probe points [world, 5, tag, XY]")
    if (actions.ndim != 4 or actions.shape[0] != len(points)
            or actions.shape[2:] != (PREFIX+HORIZON, 2)
            or not np.allclose(actions[:, :, :PREFIX], force(0, True)[:2], atol=1e-6, rtol=0)):
        raise ValueError("V11 assumes the standard 200 ms probe in every branch")
    models = []
    for obs in points:
        fit = estimate(obs)["identified"]
        model = fit["model"]
        if with_drag and not fit["fallback"] and not fit["mass_prior"]:
            model = _fit_drag(model, obs)
        models.append(model)
    return known(models, actions)


def v11(points, actions):
    """Fit V11 once per world from five observations and assume zero damping."""
    return _estimate(points, actions, with_drag=False)


def inverse_drag(points, actions):
    """Fit mass and drag jointly with V11 geometry, sharing the result across plans.

    Missing or inconclusive probes retain V11's fallback. No state labels enter
    either fit. The applied probe must be the calibrated 200 ms V11 pulse.
    """
    return _estimate(points, actions, with_drag=True)


def _fit_drag(model, points):
    """Bounded least squares with equal weight for each valid marker coordinate."""
    valid = np.isfinite(points).all(axis=(1, 2))
    xy = points[..., 0] + 1j*points[..., 1]
    f = complex(*force(0, True)[:2])
    hinge = model["kind"] == "hinge"
    if hinge:
        pivot = complex(*model["pivot"])
        arm = complex(*model["center"]) - pivot
        inertia = (model["width"]**2+THICKNESS**2)/12 + abs(arm)**2
    else:
        axis = complex(*model["axis"])
        along = (axis.conjugate()*f).real

    def residual(params):
        mass, drag = map(float, params)
        decay = 1. - drag/HZ
        q = speed = 0.
        phase = 1.
        states = [q]
        # The 24-tick probe stays clear of either stop in the apparatus.
        for _ in range(PREFIX):
            for _ in range(STRIDE):
                effort = ((arm*phase).conjugate()*f).imag/inertia if hinge else along
                speed = (speed + effort/(mass*HZ))*decay
                q += speed/HZ
                if hinge:
                    phase = complex(cos(q), sin(q))
            states.append(q)
        q = np.asarray(states)[:, None]
        if hinge:
            predicted = pivot + np.exp(1j*q)*(xy[0]-pivot)
        else:
            predicted = xy[0] + q*axis
        error = (predicted-xy)[valid]
        return np.stack([error.real, error.imag], axis=-1).ravel()

    result = least_squares(residual, [model["mass"], 0.], bounds=([.35, 0.], [2.5, 5.]),
                           gtol=1e-12, max_nfev=40)
    if not result.success:
        return model
    return dict(model, mass=float(result.x[0]), drag=float(result.x[1]))


def known(specs, actions):
    """Simulate from rest including the probe, returning only the 40 future samples.

    Supplying the generator's true parameters is a privileged diagnostic. The
    semi-implicit solver uses linear drag on the generalized velocity and
    ideal inelastic travel limits, approximating the PhysX constraint solver.
    """
    actions = np.asarray(actions, dtype=float)
    n = len(specs)
    if (actions.ndim != 4 or actions.shape[0] != n or actions.shape[2:] != (PREFIX+HORIZON, 2)
            or min(actions.shape) < 1 or not np.isfinite(actions).all()):
        raise ValueError("Expected finite forces [world, branch, 44, XY]")
    if any(s["kind"] not in ("slide", "hinge") for s in specs):
        raise ValueError("Unsupported guide")

    # A planar vector x + iy rotates by multiplication with a unit complex number.
    center = np.array([complex(*s["center"]) for s in specs])[:, None]
    hinge = np.array([s["kind"] == "hinge" for s in specs])[:, None]
    axis = np.array([complex(*s["axis"]) if s["kind"] == "slide" else 0j for s in specs])[:, None]
    pivot = np.array([complex(*s["pivot"]) if s["kind"] == "hinge"
                      else complex(*s["center"]) for s in specs])[:, None]
    arm = center - pivot
    width = np.array([s["width"] for s in specs])[:, None]
    yaw = np.array([s["yaw"] for s in specs])[:, None]
    mass = np.array([s["mass"] for s in specs])[:, None]
    drag = np.array([s.get("drag", 0.) for s in specs])[:, None]
    if not np.all(mass > 0) or not np.all(width > 0) or not np.all((drag >= 0) & (drag < HZ)):
        raise ValueError("Invalid panel or damping")
    tags = np.array([-TAG_X, TAG_X])*width + 1j*TAG_OFFSET
    relative = arm + tags*np.exp(1j*yaw)
    inertia = mass*np.where(hinge, (width**2+THICKNESS**2)/12 + np.abs(arm)**2, 1.)
    limit = np.where(hinge, np.deg2rad(115.), .41)
    factor = 1.-drag/HZ

    q = np.zeros(actions.shape[:2])
    speed = np.zeros_like(q)
    phase = np.ones_like(q, dtype=complex)
    xy = np.empty((*q.shape, HORIZON, 2), dtype=complex)
    for frame in range(PREFIX+HORIZON):
        f = actions[:, :, frame, 0] + 1j*actions[:, :, frame, 1]
        along = (axis.conj()*f).real
        for _ in range(STRIDE):
            torque = ((arm*phase).conj()*f).imag
            # The force increment also undergoes damping this tick.
            speed = factor*(speed + (along+torque)/(inertia*HZ))
            q += speed/HZ
            speed[np.abs(q) >= limit] = 0.
            np.clip(q, -limit, limit, out=q)
            phase = np.exp(1j*(q*hinge))
        if frame >= PREFIX:
            xy[:, :, frame-PREFIX] = (pivot+q*axis)[..., None] + phase[..., None]*relative[:, None]
    return np.stack((xy.real, xy.imag), axis=-1)
