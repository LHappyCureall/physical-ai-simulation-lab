"""V132. Film timing, side requests and local-frame setpoint directions."""
from unittest import TestCase

import numpy as np

from tools.focus_video import correction, latest, poster


def sample():
    actions = np.array([[0., 0., .1, 0., .1], [0., 0., 0., .1, .1], [0., 0., -.1, 0., .1]])
    phase = np.full(144, 2)
    phase[66:70] = 3
    phase[70:80] = 4
    return dict(ticks=np.array([0, 40, 80, 144]), actions=actions, phase=phase,
                studio_ticks=np.arange(0, 145, 16), aux_ticks=np.array([46, 60, 102]),
                pre_ticks=np.array([42, 82]), servo_ticks=np.array([46, 60, 102]),
                servo_delta=np.array([[-.003, .002], [.004, 0.], [.002, -.005]]))


class TestStudioFilm(TestCase):
    def test_never_use_a_future_or_old_stroke_command(self):
        z = sample()
        self.assertIsNone(correction(z, 45))
        np.testing.assert_allclose(correction(z, 46), [2., 3.])
        np.testing.assert_allclose(correction(z, 59), [2., 3.])
        np.testing.assert_allclose(correction(z, 68), [0., -4.])
        self.assertIsNone(correction(z, 70))
        self.assertIsNone(correction(z, 81))
        np.testing.assert_allclose(correction(z, 102), [-2., 5.])
        self.assertIsNone(correction(z, 144))

    def test_poster_favors_a_recent_recovery(self):
        z = sample()
        events = {t:dict(gained=int(t == 60)) for t in z['aux_ticks']}
        selected = poster(z, events)
        self.assertEqual(z['studio_ticks'][selected], 64)
        self.assertEqual(latest(z['aux_ticks'], 59), 0)
        self.assertEqual(latest(z['aux_ticks'], 60), 1)

    def test_no_side_view_available(self):
        z = sample()
        z['aux_ticks'] = np.array([], dtype=int)
        self.assertEqual(latest(z['aux_ticks'], 110), -1)
        self.assertEqual(z['studio_ticks'][poster(z, {})], 48)
        z['pre_ticks'] = np.array([], dtype=int)
        self.assertEqual(poster(z, {}), len(z['studio_ticks'])//2)
