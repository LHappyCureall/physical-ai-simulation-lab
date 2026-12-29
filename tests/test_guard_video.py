"""Verify V124 film selection, logged interventions and captions."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from guard_render import intervention,pick,source,sample_ticks,tip_event
from guard_lab.score_protocol import fee
from tools import guard_replay_video as video


def trial(success,shift,actor=False,faster=False):
    test = dict(regression=dict(mm=shift if actor else 0.,command=bool(shift and actor)),
                without=dict(mm=shift,command=bool(shift)),faster=faster,error_mm=2.,push=2)
    return dict(full=dict(success=success,pushes=4),v120=dict(success=not success),
                interventions=[test],focus=2)


def plan():
    u = [.4,0.,.45,0.,.5]
    offer = dict(command=u,body=0,kept=True)
    v = dict(mode='full',device='cuda',generated=1,kept=1,adaptive=True,hypotheses=5,
             allow_neighbor=True,fallback=True,cautious=False,support=.42,cutoff=.60,
             cap=44,uncertain=True,candidates=2,retained=2,scores_mm=[3.,2.],
             indices=[0,1],proposals=[offer],selected=True)
    f = dict(generated=True,body=0,commands=[u.copy()],feasible=True,peak_mm=13.,
             base_cost_m=.02,cost_m=.02,raw_peaks_mm=[[13.]],early=False)
    f['finish120'] = dict(tip=0.,tip_m=0.,tilt_prob=[[0.,0.,0.]]*3,success=None,
                          return_m=0.,return_value=None,miss_mm=None)
    first = dict(total_m=.02,lateral_m=0.,learn_m=0.,world_m=0.,radius_deg=None,tail_prob=None)
    second = dict(joint_m=0.,geometry_m=0.,spill_m=0.,value_m=0.,total_m=.02)
    warning = dict(radius_deg=21.,tail_prob=.03,source='single')
    h = dict(vector=v,stage='direct',body=0,finalists=[f],selected=0,warning=warning,
             lateral=dict(prior=0,rows=[first]),
             tandem=dict(prior=0,rows=[second],mode='full',world_skipped=False))
    h.update(cap=2,terminal120=dict(joint=False,value=False,remaining=4,guard=True,
                                   child_count=0,parent_count=0))
    h['reserve'] = dict(active=False,selected=False,reach=None,protected=True,offered=0,kept=0,candidates=[])
    effect = f['early124'] = dict(breach=.10,peak_mm=13.,return_value=0.,advantage=0.,alarm=False)
    effect.update(fee_m=fee(effect))
    return dict(commands=[u.copy()],horizon=h,requested_hz=15.)


class VideoSource(TestCase):
    def test_priority_and_other_case(self):
        same = trial(True,30.,False,True)
        won,lost = trial(True,12.,True),trial(False,5.,True)
        fourth = trial(True,3.,True)
        study = [won,lost,same,fourth]
        self.assertEqual(pick(study,'gain'),(won,3))
        self.assertEqual(pick(study,'loss'),(lost,1))
        self.assertEqual(pick(study,'retry'),(fourth,2))
        with self.assertRaises(ValueError):
            pick([won,lost],'retry')
        with self.assertRaises(ValueError):
            pick([won],'loss')
        with self.assertRaises(ValueError):
            pick(study,'neither')

    def test_pause_focus(self):
        with patch.object(video,'map_window'):
            m = trial(True,12.)
            self.assertEqual(video.prepare({},m),[3,2])
            m.update(focus=3)
            self.assertEqual(video.prepare({},m),[2,3])

    def test_peak_inclination_uses_all_ticks_and_excludes_target(self):
        state = np.zeros((18,3,13))
        state[:,:,6] = 1.
        state[4,0,3:7] = [1.,0.,0.,0.]
        state[9,2,3:7] = [0.,2**-.5,0.,2**-.5]
        row = dict(state=state,phase=np.ones(17,dtype=int),ticks=[0,3,6,8,14,17])
        peak = tip_event(row)
        self.assertEqual((peak['tick'],peak['body'],peak['push'],peak['phase']),(9,2,4,1))
        self.assertAlmostEqual(peak['peak_deg'],90.)
        best = dict(tip=peak)
        rest = dict(tip=dict(peak_deg=6.))
        self.assertEqual(pick([rest,best],'tip'),(best,2))
        state[9,2,3] = np.nan
        with self.assertRaises(ValueError):
            tip_event(row)

    def test_camera_clock_preserves_original_and_end_states(self):
        from budget_render import render
        from continual_render import samples
        from tools.budget_replay_video import verify_data
        self.assertIs(render.__kwdefaults__['sample_ticks'],samples)
        self.assertIs(verify_data.__kwdefaults__['sample_ticks'],samples)
        row = dict(end=27)
        self.assertEqual(sample_ticks(row),[0,8,16,24,27])
        row['slow_ticks'] = (8,16)
        self.assertEqual(sample_ticks(row),[0,*range(8,17),24,27])
        row['end'] = 13
        self.assertEqual(sample_ticks(row),[0,*range(8,14)])

    def test_tip_caption_tracks_physical_clock(self):
        e = dict(push=4,body=1,slow_ticks=(80,168),tick=132,peak_deg=90.1,advance_tick=140,
                 prior_peak_mm=19.,forecast_peak_mm=19.9,peak_drift_tick=185,drift_phase=3,
                 terminal_missing=[1])
        b = dict(stages=[{}, {}, {},dict(tick=70,lift_start=180)],first_breach=103,
                 end_tick=192,peak_mm=52.,pushes=4)
        m = dict(tip=e,full=b)
        self.assertIsNone(video.tip_caption(m,60))
        for t,label in ((102,'FORECAST'),(103,'DRIFT LIMIT'),(131,'DRIFT LIMIT'),
                        (132,'PEAK TILT'),(140,'ADVANCE'),(180,'LIFT'),(185,'PEAK DRIFT'),
                        (192,'LOST POSE')):
            self.assertEqual(video.tip_caption(m,t)[0],label)
        self.assertIn('before',video.tip_caption(m,132)[1])
        self.assertIn('52.00 mm',video.tip_caption(m,185)[1])

    def test_measured_shift(self):
        p = plan()
        f = p['horizon']['finalists'][0]
        q = dict(f['early124'],advantage=-.7)
        q['fee_m'] = fee(q)
        other = dict(f,commands=[[.4,0.,.454,-.003,.5]],cost_m=.022,early124=q)
        p['horizon']['finalists'].append(other)
        event = intervention(p,1,23.)
        self.assertTrue(event['regression']['command'])
        self.assertAlmostEqual(event['regression']['mm'],5.)
        self.assertAlmostEqual(event['error_mm'],10.)
        self.assertFalse(event['faster'])
        other['feasible'] = False
        event = intervention(p,1,11.)
        self.assertFalse(event['without']['command'])
        self.assertAlmostEqual(event['regression']['mm'],0.)

    def test_baseline_rejects_early_field(self):
        p = plan()
        with self.assertRaises(ValueError):
            source(p,1,'v120')
        p['horizon']['finalists'][0].pop('early124')
        self.assertEqual(source(p,1,'v120'),'selected')

    def test_alarm_changes_sampling(self):
        p = plan()
        event = p['horizon']['finalists'][0]['early124']
        event.update(alarm=True,breach=.22)
        event['fee_m'] = fee(event)
        with self.assertRaises(ValueError):
            source(p,1)
        p['requested_hz'] = 30.
        self.assertEqual(source(p,1),'selected')
        self.assertTrue(intervention(p,1,11.)['faster'])
        event.update(alarm=False)
        with self.assertRaises(ValueError):
            source(p,1)

    def test_early_fee_bound(self):
        p = plan()
        event = p['horizon']['finalists'][0]['early124']
        event['fee_m'] = .030
        with self.assertRaises(ValueError):
            source(p,1)

    def test_low_support_can_still_select_learned_stroke(self):
        p = plan()
        self.assertEqual(source(p,1),'selected')
        p['horizon']['vector']['fallback'] = False
        with self.assertRaises(ValueError):
            source(p,1)
        p = plan()
        p['horizon']['vector']['proposals'][0]['command'][0] += .004
        with self.assertRaises(ValueError):
            source(p,1)
        p = plan()
        p['commands'][0][0] += .003
        with self.assertRaises(ValueError):
            source(p,1)

    def test_winner_only_risk_kept_separate(self):
        p = plan()
        p['horizon']['warning']['source'] = 'ranked'
        with self.assertRaises(ValueError):
            source(p,1)
        p = plan()
        p['horizon']['lateral']['rows'][0]['radius_deg'] = 21.
        with self.assertRaises(ValueError):
            source(p,1)

    def test_retry_must_follow_a_rejected_primary_pool(self):
        p = plan()
        h = p['horizon']
        original = dict(h['finalists'][0],feasible=False,peak_mm=22.)
        h['vector']['selected'] = False
        h['finalists'][0]['generated'] = False
        h['finalists'][0]['commands'] = [[.41,0.,.44,0.,.5]]
        p['commands'] = h['finalists'][0]['commands']
        primary = dict(selected=None,finalists=[original],solver=dict(ticks=120),
                       terminal120=h['terminal120'],stage=h['stage'])
        h['rescue'] = dict(primary=primary,proposed=32,retained=16,success=True)
        p['requested_hz'] = 30.
        self.assertEqual(source(p,1),'rescued')
        original['feasible'] = True
        with self.assertRaises(ValueError):
            source(p,1)
        original['feasible'] = False
        h['rescue']['success'] = False
        with self.assertRaises(ValueError):
            source(p,1)
