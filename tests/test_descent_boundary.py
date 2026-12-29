from unittest import TestCase
import numpy as np
from descent_lab import boundary, robot


class TestSensitivity(TestCase):
    def test_historical_crossing(self):
        _, _, start = boundary.source()
        folder = robot.v124.ROOT / 'paired/high'
        with np.load(folder/'scan.npz') as scan, np.load(folder/'full-001.npz') as z:
            layout = [scan[f'cells_{k}'] for k in range(3)]
            obs = z['observed'][3]
        a = boundary.gaps(obs, layout, start)
        self.assertGreater(a['vertical_mm'], 2.9)
        self.assertLess(a['swept_mm'], -2.4)
        b = boundary.gaps(obs, layout, start + [.010, 0.])
        self.assertGreater(b['swept_mm'], 2.)

    def test_descent_impulse_and_phases(self):
        state = np.zeros((253, 3, 13))
        state[:, :, 6] = 1.
        state[-1, 2, 0] = .021
        z = dict(hz=240, actions=np.empty(0), state=state, paddle=np.zeros((252, 3)),
                 phase=np.repeat([0, 1], [156, 96]))
        z['paddle'][155, 2] = .1
        self.assertFalse(boundary.measure(z, state[0])['contact'])
        z['paddle'][156, 2] = .2
        result = boundary.measure(z, state[0])
        self.assertEqual(result['tick'], 1)
        self.assertAlmostEqual(result['drift_mm'], 21.)
        z['phase'][-1] = 2
        with self.assertRaises(ValueError):
            boundary.measure(z, state[0])
