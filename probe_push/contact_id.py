"""Infer mass and sliding friction from Franka contact and calibrated X measurements.

The slider starts at rest on a flat surface. For each simulation step, the
observed paddle impulse J is integrated as

    v[k+1] = max(0, v[k] + J[k] / m - mu * g * dt)
    x[k+1] = x[k] + v[k+1] * dt

The projection handles sticking, separation and repeated impacts. It assumes
forward motion with negligible rotation and that the measured normal impulse
accounts for the horizontal input. Unmeasured impulse, contact torque, camera
latency and varying friction can all bias these effective parameters.
"""
import numpy as np
from scipy.optimize import least_squares

from .control import G


MASS = (.06, .65)
FRICTION = (.025, .60)
NOISE_M = .00075


def _displacement(cumulative, time, inv_mass, mu, dt):
    # Subtracting the running minimum of the unrestricted velocity gives
    # the exact projected recurrence, including arbitrarily long rests.
    free = inv_mass * cumulative - mu * G * time
    velocity = free - np.minimum.accumulate(free, axis=-1)
    return dt * np.cumsum(velocity, axis=-1)


def _initial(cumulative, time, frame, x, dt):
    # For fixed m*mu the shape is known up to a scale 1/m and an offset.
    # Scan shapes before local refinement to avoid flat, all-stuck regions.
    product = np.geomspace(MASS[0]*FRICTION[0], MASS[1]*FRICTION[1], 121)
    shapes = _displacement(cumulative, time, 1., product[:, None], dt)[:, frame]
    centered = shapes - shapes.mean(axis=1, keepdims=True)
    norm = np.sum(centered**2, axis=1)
    slope = np.sum(centered * (x - x.mean()), axis=1) / np.maximum(norm, 1e-24)
    a = np.clip(slope, np.maximum(1/MASS[1], FRICTION[0]/product),
                np.minimum(1/MASS[0], FRICTION[1]/product))
    diff = x - a[:, None]*shapes
    offset = np.median(diff, axis=1)
    loss = np.hypot(diff - offset[:, None], NOISE_M).sum(axis=1)
    if not np.any(norm > 1e-24):
        raise ValueError("Contact too weak or no visible motion during the probe")
    i = np.argmin(np.where(norm > 1e-24, loss, np.inf))
    return [np.clip(1/a[i], *MASS), np.clip(product[i]*a[i], *FRICTION), offset[i]]


def estimate(times, x, impulses, hz=240):
    """Fit a variable-duration probe. Return JSON-compatible SI estimates.

    times and x are synchronized camera timestamps (s) and absolute X (m).
    Use NaN for a dropped frame. Times must refer to physics step boundaries,
    with t=0 immediately before the first logged step. impulses[k] is the
    nonnegative X contact impulse (N s) from k/hz to (k+1)/hz, including
    zero entries during approach and coast. There is no impulse at t=0 itself.

    A rank failure raises ValueError. A finite fit can still be poorly
    conditioned, so inspect the condition number, residual and bound flag.
    """
    t, x, j = (np.asarray(a, dtype=float) for a in (times, x, impulses))
    if (t.ndim != 1 or x.shape != t.shape or j.ndim != 1 or not j.size
            or not np.isscalar(hz) or not np.isfinite(hz) or hz <= 0):
        raise ValueError("Expected one position per time, 1D impulses and a positive rate")
    if not np.isfinite(j).all() or (j < 0).any() or not j.sum() > 0:
        raise ValueError("Need finite, nonnegative impulses and at least one contact")
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any() or np.isinf(x).any():
        raise ValueError("Need increasing finite times and finite positions or NaN")
    steps = t * hz
    if ((steps < -1e-4).any() or (steps > j.size + 1e-4).any()
            or not np.allclose(steps, np.rint(steps), atol=1e-4, rtol=0)):
        raise ValueError("Camera times must be on the logged physics time grid")
    visible = np.isfinite(x)
    frame = np.rint(steps[visible]).astype(int)
    observed = x[visible]
    if len(frame) < 4 or np.ptp(observed) < 1e-6 or (np.diff(frame) < 1).any():
        raise ValueError("Need four distinct visible frames and measurable motion")

    dt = 1 / hz
    time = np.arange(j.size + 1) * dt
    cumulative = np.r_[0., np.cumsum(j)]

    def residual(params):
        mass, mu, offset = params
        travel = _displacement(cumulative, time, 1 / mass, mu, dt)
        return travel[frame] + offset - observed

    start = _initial(cumulative, time, frame, observed, dt)
    fit = least_squares(residual, start, loss="soft_l1", f_scale=NOISE_M,
                        bounds=([MASS[0], FRICTION[0], -np.inf],
                                [MASS[1], FRICTION[1], np.inf]),
                        x_scale="jac", gtol=1e-12, xtol=1e-11, ftol=1e-11)
    if not fit.success:
        raise ValueError("Inverse dynamics solver did not converge")
    mass, mu, offset = fit.x
    # Project away unknown X origin and scale sensitivities for fractional
    # perturbations to each parameter. Rest-only views cannot separate them.
    free = cumulative / mass - mu * G * time
    minimum = np.minimum.accumulate(free)
    anchor = np.maximum.accumulate(np.where(free == minimum, np.arange(len(time)), 0))
    derivatives = np.column_stack((-cumulative / mass, -mu * G * time))
    jac = dt * np.cumsum(derivatives - derivatives[anchor], axis=0)[frame]
    singular = np.linalg.svd(jac - jac.mean(axis=0), compute_uv=False)
    if singular[1] <= max(1e-10, singular[0] * 1e-7):
        raise ValueError("Visible trajectory cannot distinguish mass from friction")
    return dict(mass_kg=float(mass), mu=float(mu), offset_m=float(offset),
                impulse_Ns=float(j.sum()), contact_steps=int(np.count_nonzero(j)),
                visible_frames=len(frame), rmse_mm=float(np.sqrt(np.mean(fit.fun**2))*1000),
                fitted_travel_mm=float(dt * (free - minimum).sum()*1000),
                condition=float(singular[0]/singular[1]),
                at_bound=bool(np.any(fit.active_mask[:2])))
