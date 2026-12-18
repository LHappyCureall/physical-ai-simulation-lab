"""Measure open-loop forecast error and the value of choosing between eight plans."""
import numpy as np
from scene_lab.motion_protocol import label

METHODS = ("v11", "inverse", "gru", "uniform", "likelihood", "learned")


def distance(a, b):
    return np.linalg.norm(a.astype(np.float64)-b, axis=-1).mean(axis=-1)*1000


def terminal(paths, goal):
    return distance(paths[:, :, -1], goal[:, None])


def choose(paths, goal):
    """Tie-break by candidate order. The goal is withheld until predictions are final."""
    return terminal(paths, goal).argmin(axis=-1)


def stats(pred, truth, goal):
    if (pred.shape != truth.shape or truth.shape[1:] != (8, 40, 2, 2)
            or goal.shape != (len(pred), 2, 2) or not np.isfinite(pred).all()
            or not np.isfinite(goal).all() or not np.isfinite(truth).all()):
        raise ValueError("Incomplete or invalid trajectories")
    error = distance(pred, truth)
    cost = terminal(truth, goal)
    idx = choose(pred, goal)
    miss = cost[np.arange(len(pred)), idx]
    gap = miss-cost.min(1)
    mean = error.mean(axis=(1, 2))
    record = dict(ade_mm=float(mean.mean()), final_mm=float(error[:, :, -1].mean()),
                  horizon_mm=error.mean((0, 1)).tolist(), plan_miss_mm=float(miss.mean()),
                  regret_mm=float(gap.mean()), within_5mm_of_best=int((gap <= 5.).sum()),
                  exact_choice=int((idx == cost.argmin(axis=1)).sum()))
    return record, mean, gap, idx


def bootstrap(diff, groups):
    # Matched triples are resampled as whole units, not 40 frames x 8 actions.
    means = np.array([diff[groups == k].mean() for k in np.unique(groups)])
    trials = np.random.default_rng(12199).choice(means, (10000, len(means))).mean(1)
    return dict(gain_mm=float(diff.mean()), ci95_mm=np.quantile(trials, [.025, .975]).tolist(),
                improved_worlds=int((diff > 0).sum()))


def report(split, specs, truth, goal, predictions):
    if set(predictions) != set(METHODS) or len(truth) != len(specs):
        raise ValueError("Incomplete roster")
    cost = terminal(truth, goal)
    groups = np.array([r["group"] for r in specs])
    result = dict(split=split, worlds=len(specs), groups=len(set(groups.tolist())),
                  candidates=len(truth)*8, oracle_mm=float(cost.min(1).mean()),
                  random_mm=float(cost.mean()), methods={})
    per_world = [dict(id=f"{i:03}", group=s["group"], mechanism=label(s),
                      best=int(cost[i].argmin()), cost_mm=cost[i].tolist())
                 for i, s in enumerate(specs)]
    errors, gaps = {}, {}
    for k in METHODS:
        rec, errors[k], gaps[k], choices = stats(predictions[k], truth, goal)
        result["methods"][k] = rec
        for i, row in enumerate(per_world):
            row[k] = dict(ade_mm=float(errors[k][i]), regret_mm=float(gaps[k][i]),
                          choice=int(choices[i]))
    result["paired_vs_learned"] = {
        k: dict(ade=bootstrap(errors[k]-errors["learned"], groups),
                regret=bootstrap(gaps[k]-gaps["learned"], groups)) for k in METHODS[:-1]}
    result["mismatched_action_mm"] = float(distance(
        np.roll(predictions["learned"], 1, axis=1), truth).mean())
    result["panels"] = per_world
    return result
