"""V140 phase film must not show measured peaks from the future."""
import unittest
import numpy as np
from tools.phase_video import measured,poster


class PhaseFilm(unittest.TestCase):
    def test_retreat_and_shared_boundary(self):
        z = dict(phase=np.array([0,1,3,4,0,1,2,2,2,3,3,4,5]),state=np.zeros((14,3,13)))
        z['state'][[3,6,9,10,12],1,0] = [.002,.004,.009,.015,.023]
        self.assertEqual(measured(z,0,4),[2.,None,None,None])
        self.assertEqual(measured(z,0,8),[4.,4.,None,None])
        np.testing.assert_allclose(measured(z,0,10)[:3],[4.,9.,15.])
        np.testing.assert_allclose(measured(z,0,13),[4.,9.,15.,23.])

    def test_poster_from_a_real_lift_after_shared_probe(self):
        z = dict(phase=np.tile(np.array([0,1,2,2,3,3,4]),3),state=np.zeros((22,3,13)),
                 studio_ticks=np.arange(0,22,2),ticks=np.array([0,7,14,21]))
        z['state'][[4,11,18],1,0] = [.022,.015,.009]
        self.assertEqual(z['studio_ticks'][poster(z)],12)
