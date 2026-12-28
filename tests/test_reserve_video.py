"""Test V116 film selection, recovery evidence and the winner-only warning."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from reserve_render import best,pick,source


def trial(success,progress,early=True,active=True):
    return dict(full=dict(success=success),v112=dict(success=not success),changes=[],reserve=[],
                active=[3] if active else [],early=[3] if early else [],
                decisions=[dict(push=3,selected=early,active=active,progress_mm=progress)])


def plan():
    u = [.4,0.,.45,0.,.5]
    offer = dict(command=u,body=0,kept=True)
    v = dict(mode='full',device='cuda',generated=1,kept=1,adaptive=True,hypotheses=5,
             allow_neighbor=True,fallback=True,cautious=False,support=.42,cutoff=.60,
             cap=44,uncertain=True,candidates=2,retained=2,scores_mm=[3.,2.],
             indices=[0,1],proposals=[offer],selected=True)
    f = dict(generated=True,body=0,commands=[u.copy()],feasible=True,peak_mm=13.,
             base_cost_m=.02,cost_m=.02,raw_peaks_mm=[[13.]],early=False)
    first = dict(total_m=.02,lateral_m=0.,learn_m=0.,world_m=0.,radius_deg=None,tail_prob=None)
    second = dict(joint_m=0.,geometry_m=0.,spill_m=0.,value_m=0.,total_m=.02)
    warning = dict(radius_deg=21.,tail_prob=.03,source='single')
    h = dict(vector=v,stage='direct',body=0,finalists=[f],selected=0,warning=warning,
             lateral=dict(prior=0,rows=[first]),
             tandem=dict(prior=0,rows=[second],mode='full',world_skipped=False))
    h['reserve'] = dict(active=False,selected=False,reach=None,protected=True,offered=0,kept=0,candidates=[])
    return dict(commands=[u.copy()],horizon=h,requested_hz=15.)


class VideoSource(TestCase):
    def test_lift_pause_requires_a_measured_change(self):
        from tools import reserve_replay_video as video
        timeline = [0,8,16,24,32,40]
        stage = dict(lift_feedback=[dict(tick=15,change_mm=.001),dict(tick=16,change_mm=4.)],
                     lift_end=32)
        meta = dict(full=dict(stages=[stage]))
        def schedule(*args,**kwargs):
            return timeline,{8:45,32:45},32
        with patch.object(video,'prepare',return_value=[2,4]),patch.object(video.movie,'schedule',schedule):
            self.assertEqual(video.schedule({},meta),(timeline,{24:45,32:45},32))
            stage['lift_feedback'].pop()
            self.assertEqual(video.schedule({},meta),(timeline,{8:45,32:45},32))

    def test_final_frame_has_no_successor_phase(self):
        from PIL import Image
        from tools import reserve_video as video
        img = Image.new('RGB',(1600,900))
        with patch.object(video,'plan_map'),patch.object(video,'font',side_effect=lambda *args:None):
            video.overlay(img,dict(phase=np.array([2,3])),plan(),1,2,False)

    def test_third_film_is_distinct(self):
        won,lost = trial(True,81.),trial(False,64.)
        a,b,c = trial(False,23.),trial(True,9.),trial(True,86.,early=False)
        a['v112']['success'] = False
        study = [won,lost,a,b,c]
        self.assertEqual(pick(study,'gain'),(won,3))
        self.assertEqual(pick(study,'loss'),(lost,1))
        self.assertEqual(pick(study,'retry'),(a,3))
        with self.assertRaises(ValueError):
            pick([won,lost],'retry')

    def test_actual_selection_beats_only_triggering(self):
        a,b = trial(True,70.,early=False),trial(True,8.)
        self.assertEqual(pick([a,b],'gain'),(b,2))
        a['decisions'].append(dict(push=4,selected=True,active=True,progress_mm=5.))
        self.assertEqual(best(a)['push'],4)

    def test_new_contact_and_guarded_frequency(self):
        p = plan()
        h = p['horizon']
        p['requested_hz'] = 30.
        h['vector'].update(support=None,cutoff=None,fallback=False,cap=36,generated=0,
                           proposals=[],kept=0,selected=False)
        f = h['finalists'][0]
        f.update(early=True,generated=False)
        q = h['reserve']
        q.update(reach=dict(urgency=.45,shortfall_mm=1.,success=.38,progress_mm=21.),
                 active=True,selected=True,offered=1,kept=1,candidates=[f['commands'][0].copy()])
        source(p,2)
        q['candidates'][0][1] += .02
        with self.assertRaises(ValueError):
            source(p,2)
        q['candidates'][0][1] = 0.
        p['requested_hz'] = 15.
        with self.assertRaises(ValueError):
            source(p,2)

    def test_baseline_does_not_gain_new_contacts(self):
        p = plan()
        with self.assertRaises(ValueError):
            source(p,1,'v112')
        p['horizon'].pop('reserve')
        self.assertEqual(source(p,1,'v112'),'selected')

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
        primary = dict(selected=None,finalists=[original],solver=dict(ticks=120))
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
