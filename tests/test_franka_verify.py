"""Corruption and rejection cases for the offline contact-trace audit."""
from io import BytesIO
import unittest

import numpy as np

from probe_push.franka_verify import _refit, _stroke


class FrankaAuditTests(unittest.TestCase):
    def test_missing_detection_is_distinct_from_bad_timestamp(self):
        # A stationary miss. Only the first and last frames are visible.
        frames = np.r_[np.arange(0, 193, 4), 193]
        vision = np.full((len(frames), 5), np.nan)
        vision[:, 0] = frames/240
        vision[[0, -1], 1:] = [.45, 0., .12, 1.]
        state = np.zeros((194, 25))
        state[:, [0, 2, 6, 15]] = [.45, .11, 1., .111]
        state[:, 13] = np.linspace(.34, .418, len(state))
        forces = np.zeros((193, 3))
        stats = dict(frames=0, tracking=[], peaks=[], approach=[])

        def replay():
            buf = BytesIO()
            np.savez(buf, state=state, forces=forces, vision=vision, approach=np.zeros((132, 3)),
                     speed=.54)
            buf.seek(0)
            _stroke(buf, .54, True, [.45, 0.], [.45, 0.], stats)

        replay()
        self.assertEqual(stats["frames"], len(frames))
        self.assertEqual(len(stats["tracking"]), 2)
        forces[1, 0] = 2.
        with self.assertRaisesRegex(ValueError, "Force without contact"):
            replay()
        forces[1, 0] = 0.
        vision[3, 0] += 1/240
        with self.assertRaisesRegex(ValueError, "timestamps"):
            replay()

    def test_unreliable_probe_is_a_recorded_failure(self):
        force = np.zeros((193, 3))
        force[34, 0] = 24.
        frames = np.r_[np.arange(0, 193, 4), 193]
        vision = np.zeros((len(frames), 5))
        vision[:, 0] = frames/240
        # Alternating image errors cannot be explained by sliding dynamics.
        vision[:, 1] = .45 + np.minimum(np.maximum(frames-34, 0), 35)*.001
        vision[::2, 1] += .009
        self.assertEqual(_refit(vision, force, None), (None, "Unreliable probe fit"))
