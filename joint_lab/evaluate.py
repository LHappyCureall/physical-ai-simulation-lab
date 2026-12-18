"""Run the frozen V12 comparison. Model inputs are assembled before goals are read."""
import argparse
import json
from pathlib import Path
import numpy as np
from .protocol import sample
from .forecast import forecast
from .score import report, METHODS
from .data import sensor, load

SPLITS = ("test", "shift", "camera")


def observed(root, split):
    x, actions = load(root/"evaluation", split)
    probe = sensor(x, split, root.parent/"motion"/"test"/"tracks.npz")
    if split == "camera":
        gap = np.linalg.norm(probe-x[:, 0, :5], axis=-1)
        print(f"V11 probe to simulated prefix: mean {gap.mean()*1000:.3f} mm")
        if gap.mean() > .002:
            raise ValueError("Check correspondence between camera and generator")
    return probe, actions[:, :8].copy()


def compute(root, split, predictions):
    specs, actions = sample(split)
    x, applied = load(root/"evaluation", split)
    np.testing.assert_array_equal(applied, actions)
    truth, goal = x[:, :8, 5:], x[:, 8, -1]
    result = report(split, specs, truth, goal, predictions)
    return result, truth, goal


def evaluate(root, split):
    directory = root/split
    if directory.exists():
        raise FileExistsError(directory)
    probe, plans = observed(root, split)
    predictions, weights = forecast(root/"models", probe, plans)
    summary, truth, goal = compute(root, split, predictions)
    directory.mkdir()
    np.savez_compressed(directory/"predictions.npz", weights=weights, **predictions)
    (directory/"scores.json").write_text(json.dumps(summary, indent=1, allow_nan=False)+"\n",
                                        newline="\n")
    if split == "camera":
        labels = [s["mechanism"] for s in summary["panels"]]
        np.savez_compressed(root/"viewer.npz", labels=labels, goal=goal, probe=probe,
                            actions=plans[:, :, 4:], truth=truth, learned=predictions["learned"],
                            v11=predictions["v11"])
    print(split, "oracle, random, permuted ADE", summary["oracle_mm"], summary["random_mm"],
          summary["mismatched_action_mm"])
    for k in METHODS:
        s = summary["methods"][k]
        print(k, "ADE, final, miss, regret, near-best",
              *(round(s[name], 3) for name in ("ade_mm", "final_mm", "plan_miss_mm",
                                                "regret_mm", "within_5mm_of_best")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for split in SPLITS:
        evaluate(args.root, split)
