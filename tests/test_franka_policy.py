"""Offline checks for policy boundaries and a small subset of real RTX frames."""
from pathlib import Path
import unittest

import numpy as np

from probe_push.franka_policy import Response, cases, score, GOAL
from probe_push.vision import locate

ROOT = Path(__file__).resolve().parents[1] / "reference/franka"


class FrankaPolicyTests(unittest.TestCase):
    def test_materials_held_out(self):
        cal = np.loadtxt(ROOT/"calibration.csv", delimiter=",", skiprows=1)
        materials = set(map(tuple, cal[:, 2:4]))
        self.assertEqual(len(materials), 24)
        for _, _, m, mu in cases("test") + cases("pilot") + cases("confirm"):
            self.assertNotIn((m,mu), materials)
            materials.add((m,mu))
        self.assertEqual(len(materials), 51)

    def test_stop_and_replan(self):
        model = Response()
        det = dict(x=.52, y=0.)
        for gap in (-.06, .005, .011):
            self.assertIsNone(model.choose(det, det["x"]+gap, model.prior, 1))
        self.assertIsNone(model.choose(None, .61, model.prior, 2))
        self.assertIsNone(model.choose(det, .61, model.prior, 0))
        self.assertLess(model.choose(det,.615,model.prior,2),
                        model.choose(det,.615,model.prior,1))
        self.assertLess(model.choose(det,.579,(.23,.13),1),
                        model.choose(det,.579,(.23,.27),1))

    def test_contact_and_rest_required(self):
        v = np.zeros((50, 3))
        def passed(x=GOAL, y=0., js=(.08,.1), reason=""):
            return score([0.,0.], [x,y], v, js, reason)["success"]
        self.assertTrue(passed())
        self.assertFalse(passed(js=[.08]))
        self.assertFalse(passed(js=[.08, .0001]))
        self.assertFalse(passed(reason="lost slider"))
        self.assertFalse(passed(y=.0101))
        self.assertFalse(passed(x=GOAL-.0121))
        v[-25,2] = .1
        self.assertTrue(passed())
        v[-24,2] = .01
        self.assertFalse(passed())

    def test_sampled_rtx_images_reproduce_detections(self):
        frames = sorted(ROOT.glob("*_adaptive/stroke0/frame_*.npz"))
        self.assertGreaterEqual(len(frames), 3)
        for file in frames:
            with self.subTest(frame=file), np.load(file, allow_pickle=False) as d:
                det = locate(d["rgb"], d["depth"], d["K"], d["T"])
                step = int(file.stem.split("_")[-1])
                with np.load(file.with_name("trace.npz"), allow_pickle=False) as tr:
                    vision = tr["vision"]
                row, = vision[np.rint(vision[:,0]*240) == step]
                if det is None:
                    self.assertTrue(np.isnan(row[1:]).all())
                else:
                    values = [det[k] for k in ("x","y","z","quality")]
                    np.testing.assert_allclose(values, row[1:], rtol=0, atol=1e-6)
