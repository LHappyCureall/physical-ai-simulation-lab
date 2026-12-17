"""RGB-D observation + pair impulse in, scalar stroke command out. No Kit imports."""
from pathlib import Path
import numpy as np

from .contact_id import estimate

CALIBRATION = Path(__file__).resolve().parents[1] / "reference/franka/calibration.csv"
HZ = 240
GOAL = .140
X_TOL = .012
Y_TOL = .010
PROBE = .54
BUDGET = 2


def _features(x, y, mass, mu):
    u = (mu - .21) / .1
    return np.array([1., (x-.525)/.06, y/.066, (mass-.25)/.1, u, u*u])


class Response:
    """Fit mu * travel per speed knot. Regularize all but the intercept."""

    def __init__(self, csv=CALIBRATION):
        data = np.loadtxt(csv, delimiter=",", skiprows=1)
        if data.shape != (168, 10) or not np.isfinite(data).all():
            raise ValueError("Invalid stroke calibration")
        self.prior = np.median(data[:, 2:4], axis=0)
        self.knots = np.unique(data[:, 4])
        self.weights = []
        for speed in self.knots:
            rows = data[data[:, 4] == speed]
            a = np.stack([_features(*r[:4]) for r in rows])
            b = rows[:, 3] * rows[:, 5]
            reg = np.diag([0., 3., 3., 3., 3., 3.])
            self.weights.append(np.linalg.solve(a.T @ a + reg, a.T @ b))
        self.weights = np.array(self.weights)
        # Only use the rising and early plateau region of the joint-limited drive.
        self.speeds = HZ * np.pi * .078 / (2 * np.arange(73, 34, -1))

    def choose(self, detection, target, params, remaining):
        if remaining < 1 or detection is None:
            return None
        gap = target - detection["x"]
        if gap <= X_TOL:
            return None
        mass, mu = np.clip(params, [.145, .115], [.36, .315])
        features = _features(detection["x"], detection["y"], mass, mu)
        dx = np.interp(self.speeds, self.knots, self.weights @ features / mu)
        # Prefer one push. Split a long move to leave a reachable correction.
        aim = gap/2 if remaining > 1 and gap > dx.max()+.004 else gap
        i = np.argmin(abs(dx-aim))
        if abs(dx[i] - gap) >= gap:
            return None
        return float(self.speeds[i])


def identify(vision, forces):
    fit = estimate(vision[:, 0], vision[:, 1], np.maximum(forces[:, 0], 0.)/HZ, HZ)
    if fit["at_bound"] or fit["rmse_mm"] > 2. or fit["condition"] > 100.:
        raise ValueError("Unreliable probe fit")
    return fit


def cases(job):
    """Development conditions and a disjoint, stratified set of paired trials."""
    if job == "demo":
        return [(.465, .018, .25, .20)]
    if job == "pilot":
        return [(.455, -.032, .19, .128), (.465, .018, .25, .20), (.47, .049, .32, .285)]
    if job not in ("test", "confirm"):
        raise ValueError(job)
    rng = np.random.default_rng(20261218 if job == "confirm" else 20261217)
    return [(*rng.uniform([.435, -.055], [.48, .055]), rng.uniform(m, m+.085),
             rng.uniform(mu, mu+.045)) for mu in (.12, .18, .245)
            for m in (.155, .25) for _ in range(2)]


def score(start, end, final_velocities, impulses, reason):
    error = 1000 * (np.asarray(end)[:2] - np.asarray(start)[:2] - [GOAL, 0.])
    vmax = float(np.max(np.linalg.norm(final_velocities[-24:, :3], axis=1)))
    passed = (not reason and len(impulses) >= 2 and min(impulses) > .001
              and abs(error[0]) <= 1000*X_TOL and abs(error[1]) <= 1000*Y_TOL
              and vmax < .01)
    return dict(error_mm=error.tolist(), rest_mps=vmax, success=bool(passed))
