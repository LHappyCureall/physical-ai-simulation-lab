"""Offline audit of four-body forecasts, with one statistical unit per world.

Array index t is an absolute frame. Contact interval t-1 ends at frame t.
The corrected trajectory must contain the forecast before each camera update.
Archive checks establish internal consistency, not model or sensor provenance.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .spec import FPS, FRAMES, LIMIT, MATERIALS, SHAPES


METHODS = ("prior", "open_loop", "corrected")
HORIZONS = (15, 30, 60, 120)
HISTORY = 4
TICKS = np.r_[0, 1, 2, 3, np.arange(6, FRAMES+1, 3)]
THRESHOLD = .001
WINDOW = FPS // 2
DRAWS, SEED = 5000, 20261218


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _validate(data):
    state = data["state"]
    _require(state.ndim == 4 and len(state) > 0, "Expected at least one world")
    b, n = len(state), len(SHAPES)
    for key in ("state", *METHODS, "attrs", "contact", "vision"):
        a = data[key]
        shape = {"attrs": (b, n, 6), "contact": (b, FRAMES, n, n),
                 "vision": (b, FRAMES+1, n, 4)}.get(key, (b, FRAMES+1, n, 6))
        _require(a.shape == shape and a.dtype.kind == "f", f"Bad {key} shape or dtype")
        if key != "vision":
            _require(np.isfinite(a).all(), f"Nonfinite {key}")
    _require((abs(state[..., :2]) <= LIMIT + 1e-5).all(), "Ground truth outside arena")
    attrs = data["attrs"]
    _require(np.allclose(attrs[:, :, :3], SHAPES, atol=1e-7, rtol=0), "Wrong shape order")
    matched = np.isclose(attrs[:, :, None, 3:], MATERIALS, atol=1e-7, rtol=0).all(-1)
    _require(matched.any(-1).all(), "Unknown material")
    c = data["contact"]
    _require((c >= 0).all() and not np.diagonal(c, axis1=2, axis2=3).any()
             and np.array_equal(c, c.swapaxes(2, 3)), "Invalid pair impulse matrix")
    # The first possible correction uses frame 6, after its forecast was saved.
    _require(np.allclose(data["corrected"][:, 4:7], data["open_loop"][:, 4:7],
                         atol=1e-5, rtol=1e-6), "Forecast changed before first allowed update")


def event_masks(contact):
    """Return undirected onsets, cumulative two-event and ordered-chain masks.

    Only a fresh crossing above threshold counts. A contact continuing from
    the history is not a new event. Simultaneous onsets can meet the count
    criterion but cannot establish temporal order within a chain.
    """
    i, j = np.triu_indices(contact.shape[-1], 1)
    active = contact[:, :, i, j] > THRESHOLD
    b, steps, pairs = active.shape
    starts = np.zeros((b, steps+1, pairs), bool)
    starts[:, 1:] = active
    starts[:, 2:] &= ~active[:, :-1]
    starts[:, :HISTORY] = False
    two = np.cumsum(starts.sum(axis=2), axis=1) >= 2
    shared = ((i[:, None] == i) | (i[:, None] == j) | (j[:, None] == i) | (j[:, None] == j))
    np.fill_diagonal(shared, False)
    last = np.full((b, pairs), -WINDOW-1, int)
    chain = np.zeros_like(two)
    for t in range(HISTORY, steps+1):
        # Query prior frames before inserting any onset from this frame.
        recent_neighbor = (last >= t-WINDOW) @ shared
        chain[:, t] = (starts[:, t] & recent_neighbor).any(axis=1)
        last[starts[:, t]] = t
    return starts, two, np.logical_or.accumulate(chain, axis=1)


def _vision(vision, truth):
    obs = vision[:, TICKS]
    q = obs[..., 3]
    visible = np.isfinite(obs).all(-1) & (q > 0) & (q <= 1)
    missing = np.isnan(obs[..., :3]).all(-1) & (np.isnan(q) | (q == 0))
    _require((visible | missing).all(), "Partial or malformed RGB-D detection")
    delta = obs[..., :2][visible].astype(float) - truth[:, TICKS, :, :2][visible]
    error = 1000*np.linalg.norm(delta, axis=-1)
    return dict(requested=int(visible.size), visible=len(error), coverage=float(visible.mean()),
                mae_mm=float(error.mean()) if len(error) else None,
                p95_mm=float(np.percentile(error, 95)) if len(error) else None)


def _paired(difference):
    """Percentile bootstrap over paired per-world differences in millimetres."""
    n = len(difference)
    interval = None
    if n > 1:
        rng = np.random.default_rng(SEED)
        idx = rng.integers(n, size=(DRAWS, n))
        interval = np.percentile(difference[idx].mean(axis=1), [2.5, 97.5]).tolist()
    return dict(worlds=n, delta_mm=float(difference.mean()) if n else None, ci95_mm=interval)


def _peak(state):
    return float(np.linalg.norm(state[:, HISTORY:, :, 2:4].astype(float), axis=-1).max())


def score(data):
    """Recompute point estimates and paired intervals from an in-memory archive."""
    _validate(data)
    truth = data["state"]
    starts, two, chain = event_masks(data["contact"])
    masks = {"after_two": two, "after_chain": chain}
    events = dict(threshold_Ns=THRESHOLD, chain_window_frames=WINDOW, onsets=int(starts.sum()))
    for key, mask in masks.items():
        events[key] = dict(worlds=int(mask.any(1).sum()), frames=int(mask.sum()),
                           object_frames=int(mask.sum())*len(SHAPES), error_sum_mm={})
    summary = dict(worlds=len(truth), scored_frames_per_world=FRAMES+1-HISTORY,
                   truth_max_speed_mps=_peak(truth), vision=_vision(data["vision"], truth),
                   events=events, bootstrap=dict(draws=DRAWS, seed=SEED, unit="world"))
    samples = {}
    for name in METHODS:
        forecast = data[name]
        mm = 1000*np.linalg.norm(forecast[..., :2].astype(float) - truth[..., :2], axis=-1)
        by_frame = mm.mean(axis=2)
        values = {"ade_mm": by_frame[:, HISTORY:].mean(axis=1)}
        for h in HORIZONS:
            values[f"fde_{h}_mm"] = by_frame[:, h]
        for key, mask in masks.items():
            count = mask.sum(axis=1)
            # Equal weight per qualifying world even if the first chain is late.
            keep = count > 0
            values[f"{key}_mm"] = (by_frame*mask).sum(axis=1)[keep] / count[keep]
            events[key]["error_sum_mm"][name] = float(mm[mask].sum())
        samples[name] = values
        metrics = {k: float(v.mean()) if len(v) else None for k, v in values.items()}
        summary[name] = dict(max_speed_mps=_peak(forecast), **metrics)
    paired = {}
    for new, old in (("open_loop", "prior"), ("corrected", "open_loop")):
        paired[f"{new}_minus_{old}"] = {
            k: _paired(samples[new][k] - samples[old][k]) for k in samples[new]
        }
    summary["paired"] = paired
    return summary


def measures(record,extras):
    truth=record["state"][:,HISTORY:,:,:2].astype(float)
    chain=event_masks(record["contact"])[2][:,HISTORY:]
    keep=chain.any(1)
    result={}
    for key in ("prior","open_loop","median","free_flight","corrected","blind","uniform","half_second"):
        xy=extras[key] if key in ("median","free_flight") else record[key][:,HISTORY:,:,:2]
        if xy.shape!=truth.shape or not np.isfinite(xy).all():
            raise ValueError("Missing predictions")
        err=np.linalg.norm(xy-truth,axis=-1).mean(2)*1000
        result[key]=dict(ade_mm=err.mean(1),after_chain_mm=(err[keep]*chain[keep]).sum(1)/chain[keep].sum(1),
                         final_mm=err[:,-1])
    means={k:{m:float(v.mean()) if len(v) else None for m,v in vals.items()} for k,vals in result.items()}
    paired={}
    for new,old in [("median","prior"),("median","open_loop"),("corrected","free_flight"),
                    ("corrected","half_second"),("blind","uniform")]:
        paired[f"{new}_minus_{old}"]={m:_paired(result[new][m]-result[old][m]) for m in result[new]}
    return dict(worlds=len(truth),chain_worlds=int(keep.sum()),means=means,paired=paired)


def verify(root):
    with np.load(Path(root) / "predictions.npz", allow_pickle=False) as archive:
        keys = ("state", "attrs", "contact", "vision", *METHODS)
        _require(set(keys) <= set(archive.files), "Incomplete predictions archive")
        return score({key: archive[key] for key in keys})


def _compare(actual, saved, path="summary"):
    _require(type(actual) is type(saved), f"Wrong type at {path}")
    if isinstance(actual, dict):
        _require(actual.keys() == saved.keys(), f"Wrong keys at {path}")
        for key, value in actual.items():
            _compare(value, saved[key], f"{path}.{key}")
    elif isinstance(actual, list):
        _require(len(actual) == len(saved), f"Wrong length at {path}")
        for i, (a, b) in enumerate(zip(actual, saved)):
            _compare(a, b, f"{path}[{i}]")
    elif isinstance(actual, float):
        _require(np.isclose(actual, saved, atol=1e-7, rtol=1e-9), f"Metric mismatch at {path}")
    else:
        _require(actual == saved, f"Mismatch at {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true", help="Save summary.json instead of comparing")
    args = parser.parse_args(argv)
    summary = verify(args.root)
    text = json.dumps(summary, indent=2, allow_nan=False)
    path = args.root / "summary.json"
    if args.write:
        path.write_text(text + "\n", encoding="utf8")
    else:
        _compare(summary, json.loads(path.read_text(encoding="utf8")))
    print(text)


if __name__ == "__main__":
    main()
