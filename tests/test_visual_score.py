"""Analytic checks on the event clock and world-weighted forecasting scores."""
import unittest

import numpy as np

from visual_lab.score import METHODS, TICKS, event_masks, score
from visual_lab.spec import MATERIALS, SHAPES


def archive(n):
    attrs = np.hstack((SHAPES, MATERIALS[[0, 1, 2, 0]]))
    vision = np.full((n, 121, 4, 4), np.nan)
    vision[:, TICKS] = [0., 0., 0., 1.]
    data = dict(attrs=np.tile(attrs, (n, 1, 1)), vision=vision, contact=np.zeros((n, 120, 4, 4)))
    for key in ("state", *METHODS):
        data[key] = np.zeros((n, 121, 4, 6))
    return data


def impact(c, world, frame, i, j, impulse=.002):
    c[world, frame-1, i, j] = c[world, frame-1, j, i] = impulse


class VisualScoreTests(unittest.TestCase):
    def test_history_continuation_and_recontact(self):
        c = archive(1)["contact"]
        for t in (3, 4, 5, 7, 8, 10):
            impact(c, 0, t, 2, 0)
        impact(c, 0, 9, 2, 0, .001)  # strict threshold
        starts, two, chain = event_masks(c)
        np.testing.assert_array_equal(np.where(starts)[1], [7, 10])
        np.testing.assert_array_equal(np.where(two)[1], np.arange(10, 121))
        self.assertFalse(chain.any())

    def test_shared_body_requires_different_pairs_in_order(self):
        c = archive(5)["contact"]
        for i in range(5):
            impact(c, i, 4, 0, 1)
        impact(c, 0, 4, 1, 3)    # simultaneous
        impact(c, 1, 5, 2, 3)    # disjoint
        impact(c, 2, 19, 2, 1)   # at 0.5 s
        impact(c, 3, 20, 2, 1)   # too late
        impact(c, 4, 5, 2, 3)
        impact(c, 4, 6, 0, 3)    # bridge
        _, two, chain = event_masks(c)
        np.testing.assert_array_equal(two.argmax(1), [4, 5, 19, 20, 5])
        np.testing.assert_array_equal(chain.any(1), [False, False, True, False, True])
        np.testing.assert_array_equal(chain.argmax(1), [0, 0, 19, 0, 6])

    def test_world_weighted_event_errors_and_paired_units(self):
        data = archive(3)
        for world, t in enumerate((5, 120)):
            impact(data["contact"], world, t-1, 0, 1)
            impact(data["contact"], world, t, 1, 2)
        data["prior"][0, :, :, 0] = .010
        data["prior"][1, :, :, 1] = .030
        data["prior"][2, :, :, 0] = .050  # never qualifies
        result = score(data)
        self.assertAlmostEqual(result["prior"]["ade_mm"], 30.)
        self.assertAlmostEqual(result["prior"]["after_chain_mm"], 20.)
        subset = result["events"]["after_chain"]
        self.assertEqual((subset["worlds"], subset["frames"], subset["object_frames"]), (2, 117, 468))
        self.assertAlmostEqual(subset["error_sum_mm"]["prior"], 4*(116*10 + 30))
        delta = result["paired"]["open_loop_minus_prior"]["after_chain_mm"]
        self.assertEqual(delta["worlds"], 2)
        self.assertAlmostEqual(delta["delta_mm"], -20.)
        np.testing.assert_allclose(delta["ci95_mm"], [-30., -10.])

    def test_history_exclusion_requested_vision_only_and_single_world(self):
        data = archive(1)
        data["prior"][:, :4] = 17.
        data["prior"][:, 15, :, :2] = [.003, .004]
        data["vision"][0, 4] = [.005, .012, 0., 1.]  # off schedule
        data["vision"][0, 6, 0] = [np.nan, np.nan, np.nan, 0.]
        result = score(data)
        self.assertAlmostEqual(result["prior"]["ade_mm"], 5/117)
        self.assertAlmostEqual(result["prior"]["fde_15_mm"], 5.)
        self.assertEqual(result["prior"]["max_speed_mps"], 0.)
        self.assertIsNone(result["prior"]["after_two_mm"])
        self.assertIsNone(result["paired"]["open_loop_minus_prior"]["ade_mm"]["ci95_mm"])
        self.assertEqual(result["vision"]["requested"], 43*4)
        self.assertEqual(result["vision"]["visible"], 43*4-1)
        self.assertEqual(result["vision"]["mae_mm"], 0.)

    def test_pre_update_forecast_and_contact_integrity(self):
        data = archive(1)
        data["corrected"][:, 7:, :, 0] = .010
        self.assertAlmostEqual(score(data)["corrected"]["ade_mm"], 10*114/117)
        data["corrected"][:, 6, :, 0] = .010
        with self.assertRaisesRegex(ValueError, "first allowed update"):
            score(data)
        data["corrected"][:, 6] = 0.
        data["contact"][0, 1, 0, 2] = .05
        with self.assertRaisesRegex(ValueError, "impulse"):
            score(data)
