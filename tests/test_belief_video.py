"""V152 story selection, measured rotations, timing and release protections."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from tools import belief_video as film


def sample(push=2, forward=0., left=0., shift=.1, turn=0., gain=.1):
    return dict(tick=500*push, push=push, peak_turn_deg=turn, joint_forward_mm=forward,
                joint_left_mm=left, joint_gain_mm=gain, vision_shift_mm=shift,
                vision_sigma_mm=.2, vision_missing=0, predicted_gap_mm=12., predicted_side_mm=-8.)


def example(case, before, after, *events):
    def outcome(error, drift):
        return dict(final_mm=error, peak_mm=drift, success=error <= 10 and drift <= 20)
    return dict(case=case, split='west', events=list(events), v148=outcome(*before), full=outcome(*after),
                fallback=dict(tick=120, push=1, peak_turn_deg=3.))


class Film(unittest.TestCase):
    def test_simultaneous_request_and_turn_take_priority(self):
        a = example(1, (15, 5), (9, 5), sample(forward=4., shift=.8, gain=5.), sample(4, 2., .75))
        b = example(2, (7, 19), (8, 25), sample(left=-1.5, shift=.2, turn=52.))
        selected = film.select([a, b])
        self.assertEqual(selected['joint']['selection'], 'both_axes')
        self.assertEqual(selected['joint']['push'], 4)
        self.assertEqual(selected['vision']['selection'], 'shift_after_turn')
        self.assertEqual(selected['vision']['case'], 2)
        self.assertEqual(selected['gain']['outcome_change'], 'gain')
        self.assertEqual(selected['loss']['outcome_change'], 'loss')
        self.assertEqual(selected['loss']['full']['peak_mm'], 25.)

    def test_no_flip_is_labeled_and_ranked_by_both_thresholds(self):
        a = example(1, (15, 25), (12, 12), sample(left=-.75))
        b = example(2, (11, 20), (8, 40), sample(forward=1.))
        selected = film.select([a, b])
        self.assertEqual(selected['joint']['selection'], 'single_axis')
        self.assertEqual(selected['vision']['selection'], 'largest_shift')
        self.assertEqual(selected['gain']['case'], 1)
        self.assertEqual(selected['loss']['case'], 2)
        for kind in ('gain', 'loss'):
            self.assertEqual(selected[kind]['outcome_change'], 'unchanged')
            self.assertEqual(selected[kind]['selection'], 'margin_comparison')
            self.assertIn('No paired '+kind, selected[kind]['title'])

    def test_controller_stopped_after_probe(self):
        stop = example(1, (3, 19), (30, 5))
        run = example(2, (17, 5), (6, 5), sample(forward=1., left=-.75))
        selected = film.select([stop, run])
        self.assertEqual(selected['loss']['push'], 1)
        self.assertEqual(selected['loss']['tick'], 120)
        self.assertNotIn('vision_shift_mm', selected['loss'])

    def test_refuse_unmeasured_interventions(self):
        for event in (sample(forward=1., shift=0.), sample()):
            with self.assertRaises(ValueError):
                film.select([example(1, (8, 12), (20, 11), event)])

    def test_unsigned_geodesic_resets_each_push_and_keeps_peaks(self):
        state = np.zeros((7, 3, 13))
        state[:, :, 6] = 1.
        state[1, :, 6] = -1.
        state[2, 2, 3:7] = (0., np.sin(np.pi/6), 0., np.cos(np.pi/6))
        state[5, 0, 3:7] = (1., 0., 0., 0.)
        z = dict(state=state, ticks=np.array([0, 4, 6]))
        np.testing.assert_allclose(film.turns(z), [0, 0, 60, 60, 0, 180, 180], atol=1.e-5)
        state[4, 0, 3:7] = 0.
        with self.assertRaises(ValueError):
            film.turns(z)

    def test_future_exposure_is_not_visible_in_chart(self):
        z = dict(actions=np.array([[0., 0., .07, 0., .5]]), ticks=np.array([0, 230]),
                 phase=np.repeat((1, 2, 3), (70, 120, 40)))
        event = dict(sample(forward=3.), tick=50, global_tick=120)
        def draw(now, include):
            image = Image.new('RGB', film.SIZE)
            film.traces(film.ImageDraw.Draw(image), dict(z=z, rows=[[event] if include else []]), now)
            return image.tobytes()
        self.assertTrue(draw(119, True) == draw(119, False))
        self.assertFalse(draw(120, True) == draw(120, False))

    def test_no_partial_copy_if_a_release_asset_already_exists(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'v152-studio.png').write_bytes(b'previous')
            with self.assertRaises(FileExistsError):
                film.publish(folder, folder, folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual((folder/'v152-studio.png').read_bytes(), b'previous')
