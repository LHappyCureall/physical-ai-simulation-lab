"""V172 film checks using short in-memory 240 Hz traces, without Isaac Sim."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pulse_lab.stop import reconstruct
from tools import pulse_video as film


MIDPOINTS = [56, 72, 88, 104, 120]
EARLY = [40, 56, 72, 88, 104]


def sample_trace(slots=EARLY, latch=64, alarm=64):
    """An independently specified camera grid. Only the command envelope is replayed."""
    cmd = np.array([0., 0., .07, 0., .4])
    phase = np.tile(np.repeat([1, 2, 3, 4], [20, 96, 38, 86]), 2)
    starts = [0, 240, 480]
    start = starts[1]+20
    local = sorted(list(range(48, 134, 16))+slots)
    ticks = np.asarray(local)+start
    state = np.zeros((481, 3, 13))
    state[:, :, 6] = 1.
    state[start:, 1, 1] = np.linspace(0., .044, len(state)-start)
    state[:, 2, 0] = .3
    z = dict(actions=np.array([cmd, cmd]), ticks=np.array(starts), phase=phase, state=state,
             paddle=np.zeros((480, 3)), servo_ticks=ticks, servo_delta=np.zeros((len(ticks), 2)),
             goal=np.array([.05, 0.]), hz=240)
    z['paddle'][start+39, 0] = .001
    if latch:
        z['brake_path'] = np.asarray(reconstruct(cmd, start, {}, start+latch))
    events = [dict(tick=i, extra_frame=i in slots, refresh_requested=bool(slots),
                   retimed=i in slots and i not in MIDPOINTS, trim_mm=0., latched=i >= 48,
                   stop_latched=latch is not None and i >= latch, stop_alarm=i == alarm,
                   stop_body=1, stop_peak_mm=21. if i == alarm else 14., stop_rate_mm_tick=.5,
                   stop_distance_mm=14., vision_shift_mm=.1) for i in local]
    row = dict(refresh_requested=bool(slots))
    plan = dict(descent128=dict(rows=[row], selected=0), horizon=dict(body=1),
                estimated_friction=.3, estimated_mass=.1)
    log = dict(plans=[{}, plan], events=[[], events])
    model = dict(x=np.zeros((1, 7)), neighbors=1, activity=np.zeros((1, 180)))
    model['activity'][0, slots] = 1.
    return z, log, model


def observed(*args, **kwargs):
    z, log, model = sample_trace(*args, **kwargs)
    return film.observations(z, log, np.full(400, 3.), model)


def trial(case, before=(8., 8.), after=(9., 10.), **options):
    def result(error, drift):
        return dict(final_mm=error, peak_mm=drift, success=error <= 10. and drift <= 20.)
    return dict(split='high', case=case, v148=result(*before), full=result(*after), **observed(**options))


class Selection(unittest.TestCase):
    def test_first_latch_is_the_pause_not_the_earlier_inherited_alarm(self):
        row = trial(0)
        films = film.select([row])
        e = films['brake']
        self.assertEqual((e['push'], e['tick'], e['local_tick']), (2, 324, 64))
        self.assertEqual(e['selection'], 'first_latch')
        self.assertGreater(e['peak_setpoint_cut_mm'], 1.)
        self.assertAlmostEqual(e['full_drift_mm'], 12.8)
        self.assertEqual(e['v148_drift_mm'], 3.)
        self.assertIn('First brake latch at +64', film.caption('brake', e))
        seq, poster = film.timeline(480, e['tick'])
        self.assertEqual(seq[poster], 324)
        self.assertEqual(seq.count(324), 45)
        json.dumps(films, allow_nan=False)

    def test_strongest_first_latch_precedes_outcomes(self):
        a = trial(2, (19, 16), (9, 14), latch=80, alarm=80)
        b = trial(3, (8, 8), (18, 15))
        shots = film.select([a, b])
        self.assertEqual(shots['brake']['case'], 3)
        self.assertEqual(shots['clock']['case'], 2)

    def test_alarm_alone_is_not_a_latch(self):
        e = film.select([trial(1, latch=None)])['brake']
        self.assertEqual(e['selection'], 'no_latch')
        self.assertTrue(e['stop_alarm'])
        self.assertNotIn('peak_setpoint_cut_mm', e)
        self.assertIn('No brake latch', e['title'])

    def test_second_push_early_frame_is_exact(self):
        e = film.select([trial(1)])['clock']
        self.assertEqual((e['tick'], e['local_tick'], e['push']), (300, 40, 2))
        s = e['schedule']
        self.assertEqual(e['selection'], 'early_frame')
        self.assertEqual((s['midpoint'], s['assigned']), (MIDPOINTS, EARLY))
        # Impulse during step 39 enters the pose at tick 40.
        self.assertEqual((s['first_contact_tick'], s['actual_wait_ticks'], s['midpoint_wait_ticks']), (40, 0, 8))
        self.assertEqual(s['first_frame_lead_ticks'], 8)
        self.assertIn('33.3 ms earlier', film.caption('clock', e))

    def test_move_after_first_frame_is_not_labeled_early(self):
        e = film.select([trial(1, slots=[52, 56, 72, 88, 104])])['clock']
        self.assertEqual(e['selection'], 'retimed')
        self.assertIn('unchanged', film.caption('clock', e))
        self.assertEqual(e['schedule']['first_frame_lead_ticks'], 0)
        for grid in (MIDPOINTS, []):
            e = film.select([trial(1, slots=grid)])['clock']
            self.assertEqual(e['selection'], 'no_retiming')
            self.assertFalse(e['retimed'])

    def test_outcome_flips_and_negative_controls(self):
        a = trial(1, (15., 12.), (10., 20.))
        b = trial(2, (10., 20.), (8., 20.01))
        r = film.select([trial(3), trial(4), a, b])
        self.assertEqual(list(r), ['brake', 'clock', 'gain', 'loss'])
        self.assertEqual(len({q['case'] for q in r.values()}), 4)
        self.assertEqual((r['gain']['case'], r['gain']['metric']), (1, 'goal'))
        self.assertEqual((r['loss']['case'], r['loss']['metric']), (2, 'drift'))
        controls = film.select([trial(5), trial(6, (12., 10.), (13., 16.))])
        for key in ('gain', 'loss'):
            self.assertEqual(controls[key]['selection'], 'margin_comparison')
            self.assertEqual(controls[key]['outcome_change'], 'unchanged')
            self.assertIn('No paired '+key, controls[key]['title'])

    def test_all_stop_after_probe(self):
        row = trial(3)
        row.update(events=[], schedule=None, fallback=dict(push=1, tick=20, local_tick=0, peak_turn_deg=0.))
        films = film.select([row])
        for key in ('brake', 'clock'):
            self.assertEqual(films[key]['selection'], 'no_samples')
            self.assertIn('No matching exposure', film.caption(key, films[key]))
            self.assertEqual(films[key]['tick'], 20)
        with self.assertRaises(ValueError):
            film.select([])


class Integrity(unittest.TestCase):
    def test_brake_path_damage_is_rejected(self):
        z, log, model = sample_trace()
        z['brake_path'][1, 1] += .002
        with self.assertRaises(AssertionError):
            film.observations(z, log, np.zeros(400), model)
        z, log, model = sample_trace()
        del z['brake_path']
        with self.assertRaises(ValueError):
            film.observations(z, log, np.zeros(400), model)

    def test_recorded_exposure_must_match_camera_and_model(self):
        for field in ('retimed', 'refresh_requested', 'stop_peak_mm', 'extra_frame', 'tick'):
            with self.subTest(field=field):
                z, log, model = sample_trace()
                log['events'][1][0][field] = {'stop_peak_mm':float('nan'), 'tick':42}.get(field, False)
                with self.assertRaises(ValueError):
                    film.observations(z, log, np.zeros(400), model)
        z, log, model = sample_trace()
        model['activity'][0, 40] = 0.
        model['activity'][0, 120] = 1.
        with self.assertRaises(ValueError):
            film.observations(z, log, np.zeros(400), model)

    def test_no_impulse_does_not_create_a_zero_wait(self):
        z, log, model = sample_trace()
        z['paddle'][:] = 0.
        s = film.exposure_clock(z, log, 1, log['events'][1], model)
        for key in ('first_contact_tick', 'actual_wait_ticks', 'midpoint_wait_ticks'):
            self.assertIsNone(s[key])

    def test_panels_hide_future_measurements(self):
        z, log, _ = sample_trace()
        shots = film.select([trial(0)])
        item = dict(z=z, drift=film.displacement(z))
        def draw(t):
            canvas = Image.new('RGB', film.SIZE)
            film.motion(ImageDraw.Draw(canvas), [item, item], t, 'brake', shots['brake'])
            return canvas.crop((50, 706, 1870, 1013)).tobytes()
        before = draw(323)
        item['drift'][324:] = 95.
        self.assertTrue(before == draw(323))
        self.assertFalse(before == draw(324))

        def timing(t, s):
            canvas = Image.new('RGB', film.SIZE)
            film.camera_clock(ImageDraw.Draw(canvas), s, t)
            return canvas.crop((50, 706, 1870, 1013)).tobytes()
        actual = shots['clock']['schedule']
        later = dict(actual, first_contact_tick=58)
        self.assertTrue(timing(299, actual) == timing(299, later))
        self.assertFalse(timing(300, actual) == timing(300, later))

    def test_site_file_is_protected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            asset = folder/'v172-brake.png'
            asset.write_bytes(b'previous')
            with self.assertRaises(FileExistsError):
                film.publish(folder, folder, folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual(asset.read_bytes(), b'previous')
