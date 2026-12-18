"""Check that reference splits, missing geometry and physical failure cases stay visible."""
import unittest
from pathlib import Path
import numpy as np
from scene_lab import mesh_probe
from scene_lab.audit import equal
from scene_lab.evaluate import match, objects
from scene_lab.protocol import NOVEL, SHAPE, layout, STEPS
from scene_lab.results import results


class SceneTests(unittest.TestCase):
    def test_empty_submission_has_no_candidates(self):
        self.assertEqual(objects(np.zeros(SHAPE, bool)), [])
        self.assertEqual(match(layout("dev", 0), []), [None]*6)
        self.assertFalse(set(NOVEL["dev"]) & set(NOVEL["test"]))

    def test_drop_cannot_pass_on_safety_floor_or_rim(self):
        spec = layout("dev", 1)[2]
        p = np.zeros((STEPS+1, 7))
        p[:, :2] = spec["xy"]
        p[:, 6] = 1.
        z0 = spec["size"][2] + .225
        for z, passed in [(.028, False), (.044, True), (spec["size"][2]+.028, False)]:
            p[:, 2] = np.maximum(z, z0 - 4.905*(np.arange(STEPS+1)/120)**2)
            self.assertEqual(mesh_probe.score(spec, p)["passed"], passed)
        p[:, 2] = .044
        self.assertFalse(mesh_probe.score(spec, p)["passed"])

    def test_replay_development_traces(self):
        root = Path(__file__).resolve().parents[1]/"reference"/"scene"/"dev"
        actual = results(root, "dev")
        self.assertEqual(actual["fixtures"]["summary"]["paired_success"], 16)
        self.assertEqual(actual["mesh_drop"]["summary"]["passed"]["truth"], 4)

    def test_mutated_report_fails(self):
        with self.assertRaises(ValueError):
            equal({"pass": False}, {"pass": 0})
        with self.assertRaises(AssertionError):
            equal({"score": .5}, {"score": .55})
