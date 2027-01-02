"""In-memory V176 film checks, including rejection, silent fallback and held poses."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from pulse_lab.stop import reconstruct
from tools import regain_video as film


def trace(top='match', side='other', *, impulse=True, dispatched=True):
    cmd = np.array([0., 0., .07, 0., .4])
    other = [0., .01, .07, 0., .4]
    phase = np.tile(np.repeat([1, 2, 3, 4], [20, 96, 38, 86]), 3)
    n = 3 if dispatched else 2
    if not dispatched:
        phase = phase[:500]
    state = np.zeros((len(phase)+1, 3, 13))
    state[:, :, 6] = 1.
    state[400:, 0, 1] = -.009
    state[600:, 0, 1] = -.002
    group = [dict(tick=t, trim_mm=0., latched=t>=64, stop_latched=t>=64,
                  stop_alarm=t==64, runout173=None) for t in (48,64,80)]
    if top != 'none':
        group[-1]['runout173'] = dict(supported=True, request=True, gap_mm=24., amount_mm=18.)
    def proposal(key):
        if key in ('none', 'request'):
            return []
        return [cmd.tolist() if key == 'match' else other]
    info = dict(topup=dict(commands=proposal(top)), side=proposal(side),
                added=proposal(top)+proposal(side))
    events = [[], group]+([[]] if dispatched else [])
    plans = [dict(commands=[cmd.tolist()]) for _ in range(2)]
    plans.append(dict(commands=[cmd.tolist()] if dispatched else [], regain=info))
    z = dict(actions=np.stack([cmd]*n), ticks=np.arange(n+1)*240, phase=phase, state=state,
             paddle=np.zeros((len(phase), 3)), servo_ticks=np.array([308,324,340]),
             servo_delta=np.zeros((3, 2)), brake_path=np.asarray(reconstruct(cmd, 260, {}, 324)),
             goal=np.array([.05,0.]), hz=240)
    if impulse and dispatched:
        z['paddle'][539,0] = .001
    return z, dict(plans=plans, events=events)


def trial(case, before=(8., 10.), after=(9., 11.), **options):
    def result(error, drift):
        return dict(final_mm=error, peak_mm=drift, success=error <= 10. and drift <= 20.)
    return dict(split='low', case=case, v148=result(*after), v172=result(*before),
                full=result(*after), **film.observations(*trace(**options)))


class Selection(unittest.TestCase):
    def test_new_command_and_contact_clock(self):
        shots = film.select([trial(1), trial(2, side='match', top='other')])
        self.assertEqual(shots['topup']['case'],1)
        self.assertEqual(shots['side']['case'],2)
        for key in ('topup','side'):
            shot = shots[key]
            self.assertEqual(shot['selection'],'command_match')
            self.assertTrue(shot['added_match'])
            self.assertEqual((shot['push'], shot['tick'], shot['contact_tick']), (3,540,540))
            self.assertIn('First target impulse',film.caption(key,shot))
            timeline, poster = film.timeline(720,shot['tick'])
            self.assertEqual(timeline[poster],540)
            self.assertAlmostEqual(shot['initial_side_mm'],9.)
            self.assertAlmostEqual(shot['final_side_mm'],2.)
        json.dumps(shots,allow_nan=False)

    def test_rejected_candidate_and_abandoned_descent(self):
        for issued in (False,True):
            shot = film.select([trial(0,top='other',dispatched=issued)])['topup']
            self.assertEqual(shot['selection'],'not_selected')
            self.assertFalse(shot['topup_match'])
            self.assertEqual(shot['dispatched'],issued)
            self.assertIn('Another command' if issued else 'No stroke',film.caption('topup',shot))

    def test_planner_stop_at_the_last_state_keeps_declined_proposals(self):
        z,log = trace(dispatched=False)
        z['phase'],z['state'] = z['phase'][:480],z['state'][:481]
        row = trial(0)
        row.update(film.observations(z,log))
        shot = film.select([row])['topup']
        self.assertEqual(shot['selection'],'not_selected')
        self.assertEqual(shot['tick'],480)
        ticks,poster = film.timeline(480,shot['tick'])
        self.assertEqual((ticks[poster],ticks[-1]),(480,480))

    def test_missing_candidates_contacts_and_observations(self):
        row = trial(2,top='request',side='none')
        shots = film.select([row])
        self.assertEqual(shots['topup']['selection'],'request_only')
        self.assertEqual(shots['side']['selection'],'no_proposal')
        shot = film.select([trial(2,impulse=False)])['topup']
        self.assertIsNone(shot['contact_tick'])
        self.assertIn('No target impulse',film.caption('topup',shot))
        row['events'] = []
        self.assertEqual(film.select([row])['topup']['push'],1)
        with self.assertRaises(ValueError):
            film.select([])

    def test_gain_and_loss_are_relative_to_v172(self):
        a = trial(3,before=(10.1, 10.),after=(10.,20.))
        b = trial(4,before=(10.,20.),after=(9.,20.1))
        shots = film.select([a,b])
        self.assertEqual((shots['gain']['case'],shots['gain']['metric']),(3,'goal'))
        self.assertEqual((shots['loss']['case'],shots['loss']['metric']),(4,'drift'))
        for key in ('gain','loss'):
            self.assertEqual(shots[key]['outcome_change'],key)
            fallback = film.select([trial(1)])[key]
            self.assertEqual(fallback['selection'],'margin_comparison')
            self.assertIn('No paired '+key,fallback['title'])


class Integrity(unittest.TestCase):
    def test_bad_candidates_and_inconsistent_commands(self):
        with self.assertRaises(ValueError):
            film.proposed([[0.,0.,.1,0.,float('nan')]],None)
        z,log = trace()
        log['plans'][2]['commands'][0][0] = .03
        with self.assertRaises(ValueError):
            film.observations(z,log)
        z,log = trace()
        log['events'][1][-1]['runout173']['supported'] = False
        with self.assertRaises(ValueError):
            film.observations(z,log)

    def test_telemetry_hides_later_measurements(self):
        z,_ = trace()
        item = dict(z=z,curves=(np.ones(721),np.zeros(721)),side=film.lateral(z))
        def draw(t, shot, key):
            canvas = Image.new('RGB',film.SIZE)
            film.motion(ImageDraw.Draw(canvas),[item,item],t,key,shot)
            return canvas.crop((50,706,1870,1013)).tobytes()
        shot = film.select([trial(1)])['topup']
        changed = dict(shot,predicted_mm=30.)
        self.assertEqual(draw(339,shot,'topup'),draw(339,changed,'topup'))
        self.assertNotEqual(draw(340,shot,'topup'),draw(340,changed,'topup'))
        side = film.select([trial(2,side='match')])['side']
        before = draw(539,side,'side')
        item['side'][540:] = -95.
        self.assertEqual(before,draw(539,side,'side'))
        self.assertNotEqual(before,draw(540,side,'side'))

    def test_published_site_assets_are_protected(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            asset = folder/'v176-topup.png'
            asset.write_bytes(b'published')
            with self.assertRaises(FileExistsError):
                film.publish(folder,folder,folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual(asset.read_bytes(),b'published')


if __name__=='__main__':
    unittest.main()
