"""Selection quality, measured control and recording integrity for V168."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from tools import carry_video as film


def sample(push=2, forward=0., left=0., shift=.1, peak=0., gain=.1, extra=False, rebuilt=0, travel=0.):
    return dict(tick=500*push, push=push, peak_turn_deg=peak, axes_forward_mm=forward, rebuilt=rebuilt, rebuild_mm=travel,
                axes_left_mm=left, axes_gain_mm=gain, vision_shift_mm=shift,
                shadow_brake=False, shadow_stop=False, shadow_drift_mm=0.,
                refresh_requested=extra, extra_frame=extra, refresh_score=.89 if extra else .1,
                vision_sigma_mm=.2, vision_missing=0, predicted_gap_mm=12., predicted_side_mm=-8.)


def trial(case, before, after, *events, split='west'):
    def result(error, drift):
        return dict(final_mm=error, peak_mm=drift, success=error <= 10 and drift <= 20)
    return dict(case=case, split=split, events=list(events), v148=result(*before), full=result(*after),
                fallback=dict(tick=120, push=1, peak_turn_deg=3.))


class Video(unittest.TestCase):
    def test_joint_requests_precede_inherited_or_single_axis_changes(self):
        a = trial(1, (8, 15), (11, 19), sample(3, 2., 1., .5, 50., .3), split='high')
        b = trial(2, (12, 9), (7, 18), sample(2, 4.), sample(3))
        c = trial(3, (15, 15), (7, 2), dict(sample(), joint_left_mm=3., joint_forward_mm=4.))
        entry = film.select([a, b, c])['joint']
        self.assertEqual(entry['selection'], 'both_axes')
        self.assertEqual((entry['case'], entry['push']), (1, 3))
        self.assertEqual(film.select([b,c])['joint']['selection'], 'single_axis')
        self.assertEqual(film.select([c])['joint']['selection'], 'no_increment')

    def test_reconstructed_pose_precedes_extra_exposure(self):
        a = trial(0, (20, 5), (7, 4), sample(3, shift=1.3, peak=79., extra=True), split='high')
        b = trial(1, (10, 18), (8, 24), sample(4, shift=.14, peak=17., rebuilt=1, travel=2.))
        c = trial(2, (10, 18), (8, 24), sample(5, shift=0., peak=80., extra=True, rebuilt=2, travel=.6))
        shot = film.select([a, b])['vision']
        self.assertEqual((shot['selection'], shot['case']), ('reconstruction', 1))
        self.assertFalse(shot['extra_frame'])
        self.assertEqual(film.select([a, b, c])['vision']['case'], 2)
        self.assertEqual(film.select([a])['vision']['selection'], 'no_reconstruction')

    def test_guard_requires_a_measured_trigger(self):
        a = trial(0,(9,12),(10,14),sample(extra=True, rebuilt=2, peak=100., travel=14.))
        event = dict(sample(rebuilt=1), shadow_brake=True, shadow_stop=True, shadow_drift_mm=18.)
        b = trial(1,(8,14),(8,12),event)
        self.assertEqual(film.select([a,b])['vision']['selection'],'drift_guard')
        event['shadow_brake'] = False
        self.assertEqual(film.select([a,b])['vision']['selection'],'reconstruction')

    def test_paired_outcomes_are_preserved(self):
        a = trial(0, (20, 5), (7, 4), sample(3, 2., 1., .5, 50., .3), split='high')
        b = trial(1, (10, 18), (8, 24), sample(4, 4., .6, .8, 60., .9, rebuilt=2, travel=.1))
        shots = film.select([a, b])
        self.assertEqual(shots['joint']['case'], 0)
        self.assertEqual(shots['vision']['case'], 1)
        self.assertEqual(shots['gain']['case'], 0)
        self.assertEqual(shots['loss']['case'], 1)
        c = trial(2, (17, 5), (7, 4), sample(3))
        d = trial(3, (9, 10), (31, 14), sample(4))
        shots = film.select([a,b,c,d])
        self.assertEqual({s['case'] for s in shots.values()}, {0,1,2,3})

    def test_direction_is_signed_and_handles_zero(self):
        def draw(fw,left):
            image = Image.new('RGB',film.SIZE)
            film.vector(ImageDraw.Draw(image),sample(forward=fw,left=left))
            return image
        self.assertEqual(draw(0,1).getpixel((1600,895)), (255,230,118))
        self.assertEqual(draw(1,0).getpixel((1660,835)), (255,230,118))
        self.assertNotEqual(draw(0,0).getpixel((1600,895)), (255,230,118))
        self.assertNotEqual(draw(0,-1).getpixel((1600,895)), (255,230,118))

    def test_negative_control_and_margin_only_titles(self):
        a = trial(1, (7, 8), (8, 20), sample())
        b = trial(2, (12, 15), (13, 19), sample(3))
        shots = film.select([a, b])
        self.assertEqual(shots['joint']['selection'], 'no_increment')
        self.assertIn('No additional compensation', shots['joint']['title'])
        self.assertEqual(shots['loss']['case'], 2)
        self.assertFalse(shots['loss']['full']['success'])
        self.assertEqual(shots['gain']['case'], 1)
        for key in ('gain', 'loss'):
            self.assertIn('No paired '+key, shots[key]['title'])
            self.assertEqual(shots[key]['outcome_change'], 'unchanged')
        shots = film.select([trial(3, (11, 12), (6, 4), sample(shift=0.))])
        self.assertEqual(shots['vision']['selection'], 'no_reconstruction')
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
        log = dict(plans=[dict(descent128=dict(rows=[dict(refresh_score=.89, memory_risk=.8, memory_shift_deg=2.)], selected=0))])
        def draw(now, include, vision=False):
            image = Image.new('RGB', film.SIZE)
            film.traces(ImageDraw.Draw(image), dict(z=z, log=log, rows=[[event] if include else []]), now, vision)
            return image.tobytes()
        self.assertTrue(draw(119, True, True) == draw(119, False, True))
        self.assertTrue(draw(119, True) == draw(119, False))
        self.assertFalse(draw(120, True) == draw(120, False))

    def test_existing_v168_site_file_is_protected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            asset = folder/'v168-studio.png'
            asset.write_bytes(b'previous')
            with self.assertRaises(FileExistsError):
                film.publish(folder, folder, folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual(asset.read_bytes(), b'previous')
