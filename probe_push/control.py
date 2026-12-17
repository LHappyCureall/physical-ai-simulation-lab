"""Fixed probe and shared finite-duration inverse dynamics in SI units."""
import numpy as np

G = 9.81
PULSE = 0.05
PROBE = 5.
TARGETS = np.array([.18, .35, .55])
NOISE = .0005
HZ = 240
METHODS = ("blind", "mlp", "fit", "oracle")


def plan(params, goals):
    """One force pulse, without any access to the world beyond the estimates."""
    m, mu = np.asarray(params).T
    b = mu * G
    return np.clip(.5 * m * (b + np.sqrt(b * b + 8 * b * goals / PULSE**2)), 0, 20)


def _design(hz, last):
    k = np.minimum(np.arange(1, 19) * (hz // 60), np.asarray(last)[..., None])
    q = np.minimum(k, hz // 20)
    return np.stack((q * (2*k - q + 1), -k * (k + 1)), -1) / (2 * hz**2)


def identify(x, hz=HZ):
    """Piecewise LS with box constraints and a search over discrete stop times.

    Solve a linear problem for each hypothesized last moving step. Project
    the candidate accelerations to the physical bounds and rescore using
    the implied actual stopping step. Include all four box faces.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 18 or not np.isfinite(x).all() or hz not in (120, 240, 480):
        raise ValueError("Expected 18 finite positions per trace and a supported rate")
    designs = _design(hz, np.arange(hz // 20, 18 * (hz // 60) + 1))
    bounds = np.array([[PROBE / .65, PROBE / .08], [.03 * G, .80 * G]])
    candidates = [np.einsum("kij,nj->nki", np.linalg.pinv(designs), x)]
    for fixed in (0, 1):
        free = 1 - fixed
        v, w = designs[:, :, free], designs[:, :, fixed]
        for edge in bounds[fixed]:
            c = np.empty_like(candidates[0])
            c[:, :, fixed] = edge
            c[:, :, free] = (x @ v.T - edge * (w * v).sum(1)) / (v * v).sum(1)
            candidates.append(c)
    # At the joins of adjacent segments a/b = k / steps_in_pulse.
    # Include the optimal feasible point on each such ray as well.
    ratio = np.arange(hz // 20, 18 * (hz // 60) + 1) / (hz // 20)
    lo = np.maximum(bounds[1, 0], bounds[0, 0] / ratio)
    hi = np.minimum(bounds[1, 1], bounds[0, 1] / ratio)
    mask = (lo <= hi) & (ratio > 1)
    line = designs[mask, :, 0] * ratio[mask, None] + designs[mask, :, 1]
    scale = np.clip((x @ line.T) / (line**2).sum(1), lo[mask], hi[mask])
    candidates.append(np.stack((scale * ratio[mask], scale), axis=-1))
    candidates = np.clip(np.concatenate(candidates, axis=1), *bounds.T)
    a, b = np.moveaxis(candidates, -1, 0)
    last = np.floor((hz // 20) * a / b)
    residuals = (_design(hz, last) * candidates[:, :, None, :]).sum(-1) - x[:, None, :]
    best = np.argmin((residuals**2).sum(2), axis=1)
    a, b = candidates[np.arange(len(x)), best].T
    return np.column_stack((PROBE / a, b / G))


def observe(trace, noise, hz=HZ):
    idx = np.arange(1, 19) * (hz // 60)
    x = trace["xyz"][:, :, 0].astype(float)
    return x[:, idx] - x[:, 0:1] + noise


def score(trace, goals, hz=HZ):
    xyz, v = trace["xyz"], trace["velocity"]
    expected = (len(goals), 3 * hz + 1, 3)
    if xyz.shape != expected or v.shape != expected or not (np.isfinite(xyz).all() and np.isfinite(v).all()):
        raise ValueError("Incomplete or invalid simulator output")
    x = xyz[:, -1, 0] - xyz[:, 0, 0]
    speed = np.linalg.norm(v[:, -1-hz//10:], axis=2).max(1)
    error = np.abs(x - goals)
    return dict(distance=x, speed=speed, error=error, hit=(error <= .020) & (speed <= .010),
                peak_z=np.abs(xyz[:, :, 2] - .010).max(1), drift_y=np.abs(xyz[:, :, 1]).max(1))
