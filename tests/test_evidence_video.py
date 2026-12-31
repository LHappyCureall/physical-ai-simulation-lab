"""Selection quality, measured control and recording integrity for V164."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from tools import evidence_video as film


def sample(push=2, forward=0., left=0., shift=.1, peak=0., gain=.1, extra=False):
    return dict(tick=500*push, push=push, peak_turn_deg=peak, joint_forward_mm=forward,
                joint_left_mm=left, joint_gain_mm=gain, vision_shift_mm=shift,
                refresh_requested=extra, extra_frame=extra, refresh_score=.89 if extra else .1,
                vision_sigma_mm=.2, vision_missing=0, predicted_gap_mm=12., predicted_side_mm=-8.)


def trial(case, before, after, *events, split='west'):
    def result(error, drift):
        return dict(final_mm=error, peak_mm=drift, success=error <= 10 and drift <= 20)
    return dict(case=case, split=split, events=list(events), v148=result(*before), full=result(*after),
                fallback=dict(tick=120, push=1, peak_turn_deg=3.))


class Video(unittest.TestCase):
    def test_executed_change_precedes_visual_only_intervention(self):
        a = trial(1, (8, 15), (11, 19), sample(3, 2., 1., .5, 50., .3), split='high')
        b = trial(2, (12, 9), (7, 18), sample(2, 4.), sample(3))
        b['decision3'] = dict(replaced=False, separation_mm=75.)
        self.assertEqual(film.select([a, b])['joint']['case'], 1)
        b['decision3']['replaced'] = True
        entry = film.select([a, b])['joint']
        self.assertEqual(entry['selection'], 'issued_replacement')
        self.assertEqual((entry['case'], entry['push']), (2, 3))

    def test_identical_paths_with_different_durations_render(self):
        image = Image.new('RGB', film.SIZE)
        a = dict(action=[0., 0., .1, 0., .5], prior=0., updated=.001, contact_risk=.3)
        b = dict(action=[0., 0., .1, 0., .6], prior=.001, updated=0., contact_risk=None)
        film.preference(ImageDraw.Draw(image), dict(before=a, after=b))
        self.assertIsNotNone(image.getbbox())

    def test_added_exposure_has_priority_over_larger_nominal_update(self):
        ordinary = dict(sample(3, shift=1.3, peak=79.), refresh_requested=True)
        a = trial(0, (20, 5), (7, 4), ordinary, split='high')
        b = trial(1, (10, 18), (8, 24), sample(4, shift=.14, peak=17., extra=True))
        c = trial(2, (10, 18), (8, 24), sample(5, shift=0., peak=80., extra=True))
        shot = film.select([a, b, c])['vision']
        self.assertEqual((shot['selection'], shot['case']), ('extra_shift', 1))
        self.assertTrue(shot['extra_frame'])
        self.assertEqual(film.select([a, c])['vision']['selection'], 'extra_no_shift')
        self.assertIn('No extra RGB-D frame', film.select([a])['vision']['title'])

    def test_only_effective_damping_switch_displaces_a_two_axis_clip(self):
        ordinary = sample(3, 2., 1.)
        switched = dict(sample(4), previous_expert='joint', expert='damped')
        a = trial(0, (7, 6), (9, 9), ordinary, switched)
        self.assertEqual(film.select([a])['joint']['selection'], 'both_axes')
        switched['joint_left_mm'] = .12
        self.assertEqual(film.select([a])['joint']['selection'], 'damped_switch')

    def test_high_friction_second_and_third_push_over_large_corrections(self):
        a = trial(0, (20, 5), (7, 4), sample(3, 2., 1., .5, 50., .3), split='high')
        b = trial(1, (10, 18), (8, 24), sample(4, 4., 1., .8, 60., .9))
        shots = film.select([a, b])
        self.assertEqual(shots['joint']['push'], 3)
        self.assertEqual(shots['joint']['selection'], 'both_axes')
        self.assertEqual(shots['vision']['split'], 'high')
        self.assertEqual(shots['vision']['selection'], 'shift_after_turn')
        self.assertEqual(shots['gain']['case'], 0)
        self.assertEqual(shots['loss']['case'], 1)

    def test_one_axis_does_not_outrank_simultaneous_change(self):
        a = trial(4, (10, 5), (8, 4), sample(2, 4., 0., .6, 29., .9), split='high')
        b = trial(5, (10, 15), (8, 12), sample(5, 1., .75, .2, 35., .1))
        shots = film.select([a, b])
        self.assertEqual(shots['joint']['case'], 5)
        self.assertEqual(shots['vision']['case'], 5)
        self.assertEqual(shots['joint']['selection'], 'both_axes')

    def test_negative_control_and_margin_only_titles(self):
        a = trial(1, (7, 8), (8, 20), sample())
        b = trial(2, (12, 15), (13, 19), sample(3))
        shots = film.select([a, b])
        self.assertEqual(shots['joint']['selection'], 'unchanged_request')
        self.assertIn('No third-push swap', shots['joint']['title'])
        self.assertEqual(shots['loss']['case'], 2)
        self.assertFalse(shots['loss']['full']['success'])
        self.assertEqual(shots['gain']['case'], 1)
        for key in ('gain', 'loss'):
            self.assertIn('No paired '+key, shots[key]['title'])
            self.assertEqual(shots[key]['outcome_change'], 'unchanged')
        shots = film.select([trial(3, (11, 12), (6, 4), sample(shift=0.))])
        self.assertEqual(shots['vision']['selection'], 'no_shift')
        with self.assertRaises(ValueError):
            film.select([trial(1, (8, 12), (20, 11))])

    def test_first_push_stop_and_worst_limit(self):
        stop = trial(7, (6, 19), (9, 50))
        run = trial(8, (4, 18), (12, 21), sample(forward=1.))
        choice = film.select([run, stop])['loss']
        self.assertEqual(choice['case'], 7)
        self.assertEqual(choice['push'], 1)
        self.assertEqual(choice['tick'], 120)
        self.assertNotIn('vision_shift_mm', choice)
        self.assertEqual(choice['outcome_change'], 'loss')

    def test_no_future_control_is_visible(self):
        z = dict(actions=np.array([[0., 0., .07, 0., .5]]), ticks=np.array([0, 230]),
                 phase=np.repeat((1, 2, 3), (70, 120, 40)))
        event = dict(sample(forward=3., extra=True), tick=50, global_tick=120, expert='joint')
        log = dict(plans=[dict(descent128=dict(rows=[dict(refresh_score=.89)], selected=0))])
        def draw(now, include):
            image = Image.new('RGB', film.SIZE)
            film.traces(ImageDraw.Draw(image), dict(z=z, log=log, rows=[[event] if include else []]), now)
            return image.tobytes()
        self.assertTrue(draw(119, True) == draw(119, False))
        self.assertFalse(draw(120, True) == draw(120, False))

    def test_existing_v164_site_file_is_protected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            asset = folder/'v164-studio.png'
            asset.write_bytes(b'previous')
            with self.assertRaises(FileExistsError):
                film.publish(folder, folder, folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual(asset.read_bytes(), b'previous')
