"""Probe projection, first-event indexing and pair accounting on synthetic inputs."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from budget_lab import probe_audit as probe


def synthetic():
    phase = np.array([0, 1, 1, 2, 3, 4, 5])
    q = np.tile(np.array([0., -.5, 0., -2.25, 0., 1.75, np.pi/4, .04, .04]), (8, 1))
    tcp, _ = probe.tool_frame(q)
    state = np.zeros((8, 3, 13))
    state[..., 6] = 1.
    state[:, 0, :3] = tcp+[.024, 0., -.024]
    impulse = np.zeros((len(phase), 3))
    impulse[2:5, 0] = [.5, .4, .1]
    impulse[3, 1] = .7
    command = np.r_[tcp[0, :2]-[.005, 0.], tcp[0, :2]+[.04, 0.], .40]
    return dict(hz=240, phase=phase, state=state, q=q, tcp=tcp, actions=command[None],
                paddle=impulse, ticks=np.array([0, len(phase)]))


class ProbeAudit(unittest.TestCase):
    def test_forward_kinematics(self):
        q = np.zeros((2, 9))
        q[1, 0] = np.pi/2.
        centers, rotation = probe.tool_frame(q)
        np.testing.assert_allclose(centers, [[.088, 0., .771], [0., .088, .771]], atol=1.e-12)
        np.testing.assert_allclose(rotation[:, :, 2], [[0., 0., -1.]]*2, atol=1.e-12)
        np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1.e-12)

    def test_axis_aligned_and_rotated_footprints(self):
        pose = np.zeros((3, 7))
        pose[:, 0] = [.026, .024, .026]
        pose[:, 2] = .116
        pose[:, 3:] = Rotation.from_euler('z', [0., 0., 45.], degrees=True).as_quat()
        tip = np.tile([0., 0., .14], (3, 1))
        orientation = np.tile(np.eye(3), (3, 1, 1))
        xy, dz = probe.gaps(pose, np.zeros((1, 2)), tip, orientation)
        np.testing.assert_allclose(xy, [1., -1., 14.-13.*np.sqrt(2.)], atol=1.e-10)
        np.testing.assert_allclose(dz, 1., atol=1.e-10)
        # Tool between separated tiles. Their convex hull would cover it.
        pose[:, 0] = 0.
        gap = probe.gaps(pose[:1], [[-.030, 0.], [.030, 0.]], tip[:1], orientation[:1])[0]
        self.assertAlmostEqual(gap[0], 5.)

    def test_tilt_adds_vertical_generator_to_projected_tool(self):
        pose = np.array([[.026, 0., .116, 0., 0., 0., 1.]])
        tip = np.array([[0., 0., .14]])
        flip = Rotation.from_euler('y', [90.], degrees=True).as_matrix()
        xy, dz = probe.gaps(pose, [[0., 0.]], tip, flip)
        self.assertAlmostEqual(xy[0], 6.)
        self.assertAlmostEqual(dz[0], -4.)

    def test_impulse_timing_and_pre_step_boundary(self):
        z = synthetic()
        z['tcp'][3:, 0] += .1
        row = probe.diagnostic(z, [[0., 0.]])
        self.assertEqual(row['first_tick'], 2)
        self.assertEqual(row['pre_step'], 2)
        self.assertEqual(row['first_phase'], 'descend')
        self.assertAlmostEqual(row['min_near_gap_mm'], -1.)
        self.assertAlmostEqual(row['nominal_gap_mm'], 4.)
        self.assertAlmostEqual(row['impulse_ns'], 1.)
        self.assertAlmostEqual(row['hand_ns'], 1.7)
        self.assertTrue(row['flags']['all_three'])
        self.assertFalse(row['flags']['nominal_overlap'])
        z['tcp'][2, 1] += .00026
        with self.assertRaises(ValueError):
            probe.diagnostic(z, [[0., 0.]])

    def test_no_contact_is_retained_and_distinct_from_geometric_overlap(self):
        z = synthetic()
        z['paddle'][:] = 0.
        z['state'][:, 0, :3] += [.02, 0., 0.]
        row = probe.diagnostic(z, [[0., 0.]])
        self.assertIsNone(row['first_tick'])
        self.assertEqual(row['pre_step'], 3)
        self.assertFalse(row['flags']['descent_contact'])
        self.assertFalse(row['flags']['projected'])
        self.assertTrue(row['flags']['short_motion'])
        other = probe.diagnostic(synthetic(), [[0., 0.]])
        result = probe.summary([dict(scene='low', case=2, v46=other, full=row,
                                     command_delta_mm=1., duration_delta_ms=0.)])
        self.assertEqual(result['either']['all_three'], ['low/002'])
        self.assertEqual(result['both']['all_three'], 0)
        self.assertEqual(result['both']['short_motion'], 1)
        self.assertEqual(result['pooled']['trials'], 2)


if __name__ == '__main__':
    unittest.main()
