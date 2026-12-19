"""Independent SO(3) checks for the exploratory expert agreement bound."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from horizon_lab.long_gate import gate


def turns(deg):
    return Rotation.from_euler('z', np.asarray(deg)[:, None], degrees=True).as_quat()


class AgreementLimit(unittest.TestCase):
    def test_exact_agreement_and_antipodes(self):
        q = turns([0., 30., -120.])
        proposed = turns([80., 180., -105.])
        result, clipped = gate(q, -q, -q, proposed)
        np.testing.assert_array_equal(clipped, True)
        np.testing.assert_allclose(np.abs((q*result).sum(-1)), 1., atol=1.e-12)

    def test_analytic_half_arc_and_preservation(self):
        # Endpoints at ±30° around zero, then a wrap at ±180°.
        left = turns([-30., -30., -30., 170.])
        right = turns([30., 30., 30., -170.])
        middle = turns([0., 0., 0., 180.])
        proposed = turns([-50., 15., 80., -145.])
        answer, clipped = gate(left, right, middle, proposed)
        expected = turns([-30., 15., 30., -170.])
        np.testing.assert_array_equal(clipped, [True, False, True, True])
        np.testing.assert_allclose(np.abs((answer*expected).sum(-1)), 1., atol=1.e-12)
        np.testing.assert_array_equal(answer[1], proposed[1])

    def test_noncommuting_turn_and_prefix(self):
        rng = np.random.default_rng(410)
        anchor = Rotation.random(15, random_state=rng)
        a = (anchor*Rotation.from_rotvec([.20, 0., 0.])).as_quat()
        b = (anchor*Rotation.from_rotvec([-.20, 0., 0.])).as_quat()
        proposed = (anchor*Rotation.from_rotvec([0., -.54, .72])).as_quat()
        out, _ = gate(a, b, anchor.as_quat(), proposed)
        vector = (anchor.inv()*Rotation.from_quat(out)).as_rotvec()
        np.testing.assert_allclose(vector, np.tile([0., -.12, .16], (15, 1)), atol=1.e-12)
        prefix, _ = gate(a[:5], b[:5], anchor.as_quat()[:5], proposed[:5])
        np.testing.assert_allclose(out[:5], prefix, atol=1.e-12)

    def test_reject_mismatched_streams(self):
        q = turns([10., 0.])
        with self.assertRaises(ValueError):
            gate(q, q[:1], q, q)


if __name__ == '__main__':
    unittest.main()
