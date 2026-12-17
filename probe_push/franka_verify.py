"""Offline paired Franka audit using saved detections and forces.

The policy is rebuilt independently of the simulator. The contact estimator
is refit, then checked by direct integration. Images are not required or
reprocessed. These checks establish consistency, not provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .contact_id import estimate


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(actual, expected, key, tol=1e-9):
    _require(np.shape(actual) == np.shape(expected) and
             np.allclose(actual, expected, atol=tol, rtol=0), f"Inconsistent {key}")


def _plan(root):
    plan = json.loads((root / "plan.json").read_text())
    _require((plan["hz"], plan["goal_m"], plan["probe"], plan["budget"]) == (240, .14, .54, 2),
             "Unexpected task or action budget")
    pilot = [[.455, -.032, .19, .128], [.465, .018, .25, .20], [.47, .049, .32, .285]]
    job = plan["job"]
    _require(job in ("pilot", "test", "confirm"), "Expected a paired pilot or test")
    cases = np.asarray(plan["cases"])
    if job in ("test", "confirm"):
        seed = 20261218 if job == "confirm" else 20261217
        lo = [[.435, -.055, m, f] for f in (.12, .18, .245) for m in (.155, .25) for _ in range(2)]
        expected = np.array(lo) + np.random.default_rng(seed).random((12, 4))*[.045, .11, .085, .045]
        _check(cases, expected, "held-out cases")
    else:
        _check(cases, pilot, "pilot cases")

    csv = root / "calibration.csv"
    if not csv.exists() and job == "pilot":
        csv = Path(__file__).resolve().parents[1] / "reference/franka/calibration.csv"
    digest = hashlib.sha256(csv.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    _require(digest == plan["calibration"], "Calibration SHA-256 mismatch")
    data = np.loadtxt(csv, delimiter=",", skiprows=1)
    _require(data.shape == (168, 10) and np.isfinite(data).all(), "Invalid calibration")
    sweep = np.random.default_rng(713).uniform([.465,-.066,.145,.115], [.585,.066,.36,.315], (24, 4))
    _check(data[:, :4], np.repeat(sweep, 7, axis=0), "calibration conditions")
    _check(data[:, 4], np.tile([.4,.5,.62,.74,.86,1.,1.15], 24), "speed knots")
    materials = np.vstack((cases, sweep))[:, 2:]
    _require(len(np.unique(materials, axis=0)) == len(materials), "Repeated material")
    return job, cases, data


def _controller(data):
    """Rebuild response curves by augmented least squares on calibration only."""
    def features(x, y, m, mu):
        u = (mu - .21) * 10
        return np.array([1., (x-.525)/.06, y/.066, (m-.25)*10, u, u*u])

    prior = np.median(data[:, 2:4], axis=0)
    knots = data[:7, 4]
    a = np.array([features(*row[:4]) for row in data[::7]])
    b = (data[:, 3]*data[:, 5]).reshape(24, 7)
    w = np.linalg.lstsq(np.vstack((a, np.sqrt(3)*np.eye(6)[1:])),
                         np.vstack((b, np.zeros((5, 7)))), rcond=None)[0]
    speeds = 240 * np.pi * .039 / np.arange(73, 34, -1)

    def choose(xy, target, fit, remaining):
        gap = target - xy[0]
        if remaining == 0 or gap <= .012:
            return None
        belief = prior if fit is None else (fit["mass_kg"], fit["mu"])
        m, mu = np.clip(belief, [.145, .115], [.36, .315])
        travel = np.interp(speeds, knots, features(*xy, m, mu) @ w / mu)
        aim = gap / 2 if remaining == 2 and gap > travel.max() + .004 else gap
        i = np.argmin(abs(travel - aim))
        return speeds[i] if abs(travel[i] - gap) < gap else None

    return choose


def _refit(vision, force, recorded):
    impulse = force[:, 0].clip(min=0) / 240
    try:
        fit = estimate(vision[:, 0], vision[:, 1], impulse)
    except ValueError as exc:
        return None, str(exc)
    if fit["at_bound"] or fit["rmse_mm"] > 2. or fit["condition"] > 100.:
        return None, "Unreliable probe fit"
    _require(recorded is not None and recorded.keys() == fit.keys(), "Missing fit fields")
    for k, v in fit.items():
        if k in ("at_bound", "visible_frames", "contact_steps"):
            _require(recorded[k] == v, f"Wrong fit {k}")
        else:
            _check(recorded[k], v, f"fit {k}", 1e-6 + 1e-4*abs(v))
    # Rebuild the displacement with the scalar recurrence, including sticking.
    x = [recorded["offset_m"]]
    v = 0.
    for j in impulse.astype(float):
        v = max(0., v + j / recorded["mass_kg"] - recorded["mu"] * 9.81 / 240)
        x.append(x[-1] + v/240)
    residual = np.asarray(x)[np.rint(vision[:, 0]*240).astype(int)] - vision[:, 1]
    _check(recorded["rmse_mm"], 1000*np.sqrt(np.nanmean(residual**2)), "fit RMS", 2e-5)
    _check(recorded["fitted_travel_mm"], 1000*(x[-1]-x[0]), "fit travel", 2e-5)
    return fit, ""


def _stroke(path, speed, probe, detection, previous, stats):
    with np.load(path, allow_pickle=False) as d:
        s, f, vis, approach = d["state"], d["forces"], d["vision"], d["approach"]
        _check(d["speed"], speed, "stroke speed")
    n = round(240*np.pi*.039/speed) + round(.58*240)
    frames = np.r_[np.arange(0, n, 4 if probe else 24), n]
    _require(s.shape == (n+1, 25) and f.shape == (n, 3) and approach.shape == (132, 3)
             and vis.shape == (len(frames), 5), "Truncated stroke")
    _require(all(np.isfinite(a).all() for a in (s, f, approach)), "Nonfinite dynamics")
    _check(vis[:, 0], frames/240, "image timestamps")
    _check(s[0, :2], previous, "slider continuity", .0001)
    _check(s[[0, -1], 13:16], [[detection[0]-dx, detection[1], .111] for dx in (.110, .032)],
           "paddle endpoints", .003)
    _check(np.linalg.norm(s[:, 3:7], axis=1), np.ones(n+1), "slider orientation", 1e-5)
    visible = np.isfinite(vis[:, 1:]).all(1)
    _require(np.isnan(vis[~visible, 1:]).all() and ((vis[visible, 4] > 0) &
             (vis[visible, 4] <= 1)).all(), "Invalid detection")
    stats["frames"] += len(frames)
    errors = 1000*(vis[visible, 1:3] - s[frames[visible], :2])
    stats["tracking"].extend((dx, dy, probe, k == n) for (dx, dy), k in zip(errors, frames[visible]))
    # An X impulse must occur with the paddle near the rear face of the box.
    contact = f[:, 0] > .001
    relative = s[1:, :3][contact] - s[1:, 13:16][contact]
    _require(np.all(abs(relative - [.062, 0, 0]) <= [.003, .066, .017]), "Force without contact")
    _require(f[:, 0].min() >= -1e-5 and abs(approach).max() < 1e-4, "Unexpected contact force")
    stats["peaks"].append(float(np.linalg.norm(f.astype(float), axis=1).max()))
    stats["approach"].append(float(np.linalg.norm(approach.astype(float), axis=1).max()))
    return s, f, vis


def _episode(path, policy, params, choose, stats):
    r = json.loads((path / "result.json").read_text())
    _require(r["policy"] == policy, "Wrong policy")
    _check(r["params"], params, "case")
    start = np.array(r["initial"])
    _check(start, params[:2], "reset position", 1e-5)
    previous, rest = start, 0.
    origin = r["origin"]
    fit, reason = None, ""
    speeds, impulses = [], []
    if origin is None:
        _require(r["target"] is None, "Target without a detection")
        reason = "lost slider"
    else:
        xy = np.array([origin["x"], origin["y"]])
        target = xy[0] + .14
        _check(target, r["target"], "perceived target")
        speed = .54
        for i in range(3):
            s, f, vis = _stroke(path/f"stroke{i}/trace.npz", speed, i == 0, xy, previous, stats)
            speeds.append(speed)
            impulses.append(float(f[:, 0].clip(min=0).astype(float).sum() / 240))
            previous = s[-1, :2]
            rest = float(np.linalg.norm(s[-24:, 7:10], axis=1).max())
            if impulses[-1] <= .001:
                reason = "missed contact"
                break
            if i == 0 and policy == "adaptive":
                fit, reason = _refit(vis, f, r["fit"])
                if fit is None:
                    stats["rejected"] += 1
                    break
            xy = vis[-1, 1:3]
            if not np.isfinite(xy).all():
                reason = "lost slider"
                break
            speed = choose(xy, target, fit, 2-i)
            if speed is None:
                break

    _require({p.name for p in path.glob("stroke*")} == {f"stroke{i}" for i in range(len(speeds))},
             "Unexpected stroke count")
    _check(r["actions"], speeds, "actions")
    _check(r["impulses"], impulses, "impulses", 1e-7)
    _check(r["end"], previous, "end position")
    _check(r["rest_mps"], rest, "rest speed")
    error = 1000*(previous - start - [.14, 0.])
    _check(r["error_mm"], error, "endpoint error")
    success = bool(not reason and len(impulses) >= 2 and min(impulses) > .001 and
                   abs(error[0]) <= 12 and abs(error[1]) <= 10 and rest < .01)
    _require(r["success"] is success and reason == r["reason"], "Wrong outcome")
    _require((r["fit"] is None) == (fit is None), "Inconsistent fit")
    if fit:
        # Ground truth is used only after action replay for reporting.
        logged = r["fit"]
        stats["fits"].append([100*abs(logged["mass_kg"]/params[2] - 1),
                              100*abs(logged["mu"]/params[3] - 1), logged["rmse_mm"]])
    stats["impulses"].extend(impulses)
    return success, abs(error[0]), np.linalg.norm(error), rest, len(speeds)


def verify(root):
    root = Path(root)
    job, cases, data = _plan(root)
    policies = ("prior", "adaptive")
    expected = {f"{i:02d}_{key}" for i in range(len(cases)) for key in policies}
    _require({p.parent.name for p in root.glob("*/result.json")} == expected, "Incomplete pairing")
    choose = _controller(data)
    stats = dict(frames=0, tracking=[], fits=[], rejected=0, impulses=[], peaks=[], approach=[])
    result = dict(job=job, pairs=len(cases), episodes=len(expected), calibration_rows=len(data))
    hits = {}
    for key in policies:
        rows = []
        for i, params in enumerate(cases):
            path = root/f"{i:02d}_{key}"
            try:
                rows.append(_episode(path, key, params, choose, stats))
            except (ValueError, KeyError, FileNotFoundError) as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
        passed, x, xy, rest, count = np.asarray(rows).T
        hits[key] = passed.astype(bool)
        result[key] = dict(successes=int(passed.sum()), x_mae_mm=float(x.mean()), xy_mae_mm=float(xy.mean()),
                           max_rest_mps=float(rest.max()), strokes=int(count.sum()), mean_strokes=float(count.mean()))
    a, p = hits["adaptive"], hits["prior"]
    result["paired"] = dict(adaptive_only=int(sum(a & ~p)), prior_only=int(sum(p & ~a)),
                            both=int(sum(a & p)), neither=int(sum(~a & ~p)))
    fits, tracking, impulses = stats["fits"], stats["tracking"], stats["impulses"]
    fit_means = np.mean(fits, axis=0).tolist() if fits else [None]*3
    result["fit"] = dict(count=len(fits), rejected=stats["rejected"],
                         mass_mape_pct=fit_means[0], mu_mape_pct=fit_means[1],
                         rmse_mm=fit_means[2])
    # Only the last camera reading in each stroke is used for replanning.
    x, y, probe, endpoint = np.array(tracking).reshape(-1, 4).T
    x, xy = np.abs(x), np.hypot(x, y)
    probe_x, push_x, end_x = x[probe == 1], x[probe == 0], x[endpoint == 1]
    result["vision"] = dict(frames=stats["frames"], visible=len(tracking),
                            x_mae_mm=float(x.mean()) if tracking else None,
                            x_max_mm=float(x.max()) if tracking else None,
                            probe_x_mae_mm=float(probe_x.mean()) if probe_x.size else None,
                            push_x_mae_mm=float(push_x.mean()) if push_x.size else None,
                            endpoint_x_mae_mm=float(end_x.mean()) if end_x.size else None,
                            endpoint_x_max_mm=float(end_x.max()) if end_x.size else None,
                            xy_mae_mm=float(xy.mean()) if tracking else None,
                            xy_max_mm=float(xy.max()) if tracking else None,
                            xy_p95_mm=float(np.percentile(xy, 95)) if tracking else None)
    result["contact"] = dict(strokes=len(impulses), contacts=sum(j > .001 for j in impulses),
                             min_impulse_Ns=min(impulses, default=None), max_force_N=max(stats["peaks"], default=None),
                             max_approach_N=max(stats["approach"], default=None))
    return result


def _compare(expected, actual):
    if isinstance(expected, dict):
        _require(expected.keys() == actual.keys(), "Summary keys changed")
        for k, v in expected.items():
            _compare(v, actual[k])
    elif isinstance(expected, float):
        _check(expected, actual, "summary metric", 1e-7)
    else:
        _require(expected == actual, f"Summary mismatch: {expected} != {actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true", help="Save the verified aggregate to summary.json")
    args = parser.parse_args()
    summary = verify(args.root)
    file = args.root / "summary.json"
    text = json.dumps(summary, indent=2, allow_nan=False)
    if args.write:
        file.write_text(text + "\n", encoding="utf8")
    elif file.exists():
        _compare(summary, json.loads(file.read_text()))
    print(text)
