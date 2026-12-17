"""Offline score and archive checks. No trained model or simulator needed."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from world_lab import audit
from world_lab.physx import sample


def fixture(n=4):
    # Hold the reference fixed to isolate the scorer from any dynamics model.
    initial, attrs, action = sample(2026121820 + n, 64, n)
    state = np.repeat(initial[:, None], 181, axis=1).astype(float)
    return dict(state=state, attrs=attrs, action=action,
                predicted=state.copy(), baseline=state.copy())


class WorldAuditTests(unittest.TestCase):
    def test_time_indices_and_all_worlds(self):
        data = fixture()
        state, pred = data["state"], data["predicted"]
        # The first four viewer worlds are perfect. A single object in each
        # remaining world accumulates 5 mm per frame. Ignore velocity errors.
        pred[4:, :, 0, :2] += np.arange(181)[:, None] * [.003, .004]
        pred[:, 1:, :, 2:] += 10
        metrics = audit._metrics(state, pred, data["attrs"][..., 1])
        step = 5 * 60 / (64 * 4)
        for h in (1, 15, 30, 90, 180):
            self.assertAlmostEqual(metrics[f"fde_{h}_mm"], step * h)
        self.assertAlmostEqual(metrics["ade_mm"], step * 90.5)

    def test_penetrations_are_reported_without_filtering(self):
        data = fixture()
        pred = data["predicted"]
        pred[3, 42, :2, :2] = [.7, .1]
        audit._validate(data, 4)
        radii = data["attrs"][:, :, 1].astype(float)
        scores = audit._metrics(data["state"], pred, radii)
        self.assertAlmostEqual(scores["pair_overlap_mm"], 1000 * radii[3, :2].sum())
        self.assertAlmostEqual(scores["wall_intrusion_mm"], 1000 * (.1 + radii[3, :2].max()))
        self.assertGreater(scores["ade_mm"], 0)
        self.assertEqual(scores["fde_180_mm"], 0)

    def test_truncated_or_corrupt_replays(self):
        data = fixture()
        with self.assertRaisesRegex(ValueError, "at least 64"):
            audit._validate({k: v[:4] for k, v in data.items()}, 4)
        with self.assertRaisesRegex(ValueError, "baseline shape"):
            audit._validate(dict(data, baseline=data["baseline"][:, :-1]), 4)
        with self.assertRaisesRegex(ValueError, "radius"):
            bad = data["attrs"].copy()
            bad[-1, -1, 1] = .2
            audit._validate(dict(data, attrs=bad), 4)
        with self.assertRaisesRegex(ValueError, "one impulse"):
            bad = data["action"].copy()
            bad[-1, 150] = 0
            audit._validate(dict(data, action=bad), 4)
        with self.assertRaisesRegex(ValueError, "held-out action"):
            audit._validate(dict(data, action=-data["action"]), 4)
        with self.assertRaisesRegex(ValueError, "start"):
            data["baseline"][0, 0, 0, 2] += .1
            audit._validate(data, 4)
        with self.assertRaisesRegex(ValueError, "predicted values"):
            data["predicted"][-1, -1, -1, 0] = np.nan
            audit._validate(data, 4)

    def test_write_and_compare_all_counts(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            for n in (4, 6, 8):
                data = fixture(n)
                data["baseline"][:, 1:, :, 0] += .01
                np.savez(root / f"replay_{n}.npz", **data)
            audit.main([temp, "--write"])
            audit.main([temp])
            path = root / "summary.json"
            summary = json.loads(path.read_text(encoding="utf8"))
            self.assertEqual(set(summary), {"4", "6", "8"})
            for row in summary.values():
                self.assertAlmostEqual(row["baseline"]["ade_mm"], 10)
                self.assertEqual(row["model"]["ade_mm"], 0)
            summary["6"]["model"]["fde_90_mm"] = 1.
            path.write_text(json.dumps(summary), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "6.model.fde_90_mm"):
                audit.main([temp])
