"""V47 fork design and auditing on the historical recordings. No new simulation here."""
import json
import unittest

import numpy as np

from passage_lab import robot as v46, servo
from pose_lab.audit import read
from return_lab import fork, fork_score as score
from unified_lab.arm_score import _scan


class ForkDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = [s for split in fork.SPLITS for s in fork.select(split)]

    def test_fixed_independent_training_failures(self):
        self.assertEqual([(s['split'],s['case'],s['push'],s['finalist']) for s in self.specs],
                         [('low',46,3,0),('low',5,3,1),('low',3,4,1),('low',28,4,4),
                          ('high',16,3,1),('high',3,3,3),('high',0,4,0),('high',11,4,1)])
        self.assertEqual(len({(s['split'],s['case']) for s in self.specs}),8)
        self.assertEqual(len({(s['split'],s['push'],s['undershoot']) for s in self.specs}),8)
        self.assertEqual(sum(s['order'][0] == 'original' for s in self.specs),4)
        for s in self.specs:
            self.assertEqual(fork.learn_data.partition('paired',s['split'])[s['case']],0)
            self.assertGreaterEqual(s['command_difference_mm'],3.)
        json.dumps(self.specs,allow_nan=False)

    def test_prefix_and_cadence(self):
        for s in self.specs:
            original,alternative = (fork.script(s,m) for m in fork.MODES)
            self.assertEqual(original[:-1],alternative[:-1])
            self.assertNotEqual(original[-1]['commands'],alternative[-1]['commands'])
            self.assertEqual(original[-1]['requested_hz'],alternative[-1]['requested_hz'])
            self.assertIn(s['hz'],(7.5,15.))
            for mode,script in zip(fork.MODES,[original,alternative]):
                for k,step in enumerate(script):
                    decision = fork.replay(None,None,len(script)-k,script,None,mode,[None]*k)
                    self.assertEqual(step,decision)
                    self.assertEqual(len(step['commands']),1)
                    self.assertIs(servo.select(mode,k,step),servo.select('full',k,step))
                self.assertEqual(step['horizon']['body'],0)

    def test_invalid_design_rejected(self):
        with self.assertRaises(ValueError):
            fork.select('dev')
        with self.assertRaises(ValueError):
            fork.replay(None,None,5,[],None,'original',[])
        with self.assertRaises(ValueError):
            fork.freeze({},0,2)
        invalid = dict(horizon=dict(selected=0,finalists=[dict(feasible=False)]))
        with self.assertRaises(ValueError):
            fork.freeze(invalid,2)

    def test_clear_gain_needs_valid_prefix_and_safe_alternative(self):
        def trial(miss,peak,prior=2.):
            return dict(miss_mm=miss,predicted_miss_mm=miss,progress_mm=40.-miss,
                        shortfall_mm=miss,peak_mm=peak,before_peak_mm=prior)
        x,y = trial(13.,15.),trial(10.,20.)
        self.assertTrue(score.contrast(x,y,True)['clear_gain'])
        self.assertFalse(score.contrast(x,y,False)['clear_gain'])
        self.assertFalse(score.contrast(trial(14.,21.,21.),y,True)['comparable'])
        self.assertFalse(score.contrast(x,trial(10.1,18.),True)['clear_gain'])
        breached = score.contrast(x,trial(9.,20.01),True)
        self.assertTrue(breached['new_breach'])
        self.assertFalse(breached['clear_gain'])
        self.assertTrue(score.contrast(y,x,True)['clear_regression'])

    def test_prefix_comparison_includes_all_bodies_and_times(self):
        s = self.specs[0]
        k = s['push']-1
        with np.load(fork.source(s['split'],s['case'],'npz'),allow_pickle=False) as z:
            a = {key:z[key] for key in ('actions','ticks','phase','servo_ticks','state','tcp','q','paddle')}
        b = dict(a,state=a['state'].copy())
        b['state'][:,:,3:7] *= -1.
        row = score.prefix(a,b,k)
        self.assertTrue(row['close'])
        self.assertAlmostEqual(row['track_deg'],0.,places=5)
        end = int(a['ticks'][k])
        b['state'][end,2,0] += .006
        row = score.prefix(a,b,k)
        self.assertFalse(row['close'])
        self.assertAlmostEqual(row['branch_xyz_mm'],6.,places=3)
        b['actions'] = a['actions'].copy()
        b['actions'][0,0] += .0001
        with self.assertRaises(AssertionError):
            score.prefix(a,b,k)

    def test_original_archive_prefix_passes_and_corrupted_feedback_fails(self):
        # Exercise the sensor validator with an in-memory slice of V46, leaving all
        # files untouched. This fixture contains no measurement of a new action.
        s = self.specs[0]
        split,case,push = s['split'],s['case'],s['push']
        with np.load(fork.source(split,case,'npz'),allow_pickle=False) as archive:
            z = dict(archive)
        log = read(fork.source(split,case,'json'))
        src = fork.ROOT/split
        meta = read(src/'manifest.json')
        scan = _scan(src/'scan.npz',meta['scan_sha256'])
        end = z['ticks'][push]
        frames = np.count_nonzero(z['servo_ticks'] < end)
        for key in ('state','tcp','q'):
            z[key] = z[key][:end+1]
        for key in ('phase','contact','paddle','command_id'):
            z[key] = z[key][:end]
        for key in ('ticks','rgb','depth','observed'):
            z[key] = z[key][:push+1]
        for key in z:
            if key.startswith('servo_'):
                z[key] = z[key][:frames]
        z['actions'] = z['actions'][:push]
        log.update(mode='original',status='budget',plans=fork.script(s,'original'),
                   planner_ticks=z['ticks'][:-1].tolist(),actions=z['actions'].tolist(),
                   ticks=z['ticks'].tolist(),hand_impulse_Ns=log['hand_impulse_Ns'][:push],
                   paddle_Ns=z['paddle'].sum(0).tolist(),contact_Ns=z['contact'].sum(0).tolist())
        args = (z,log,s,'original',meta,scan,v46.protocol('paired')[2](split)[case])
        result = score.verify(*args)
        self.assertTrue(result['completed'])
        self.assertEqual(result['physics_ticks'],end)
        self.assertEqual(result['servo']['frames'],frames)
        self.assertGreater(result['sensors'][-1]['max_joint_swing_rad'],0.)
        json.dumps(result,allow_nan=False)
        z['servo_delta'][-1,0] += .0001
        with self.assertRaises((ValueError,AssertionError)):
            score.verify(*args)

    def test_lost_pose_does_not_count_as_gain(self):
        lost = dict(completed=False,servo=dict(frames=0),physics_ticks=0)
        case = dict(original=lost,alternative=lost,comparison=None)
        result = score.summarize([case])
        self.assertEqual(result['scheduled'],1)
        self.assertEqual(result['comparable'],0)
        self.assertEqual(result['clear_gains'],0)
        self.assertIsNone(result['mean_gain_mm'])
        json.dumps(result,allow_nan=False)
