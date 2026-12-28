"""Test V120 film selection, recovery evidence and the winner-only warning."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from finale_render import decisions,pick,source


def trial(success,progress,issued=True,revised=True):
    return dict(full=dict(success=success,pushes=5),v116=dict(success=not success),
                effects=[],decisions=[dict(push=4,issued=issued,joint=True,revised=revised,
                                          changed=False,progress_mm=progress)])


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
    return dict(commands=[u.copy()],horizon=h,requested_hz=15.)


class VideoSource(TestCase):
    def test_highlight_joint_queue_without_implying_followthrough(self):
        from tools import finale_replay_video as video
        with patch.object(video,'map_window'):
            self.assertEqual(video.prepare({},trial(True,72.)),[5,4])

    def test_executed_fifth_is_distinct_from_a_plan(self):
        p = plan()
        h = p['horizon']
        f = h['finalists'][0]
        h['terminal120'].update(joint=True,value=True,remaining=2)
        f['commands'].append([.2,0.,.3,0.,.5])
        full = dict(actions=[[0]*5]*4,ticks=list(range(5)),miss=np.arange(6)[::-1])
        d = decisions(h,full,3)
        self.assertTrue(d['issued'])
        self.assertFalse(d['reached'] or d['revised'])
        full['actions'].append(f['commands'][-1].copy())
        self.assertTrue(decisions(h,full,3)['reached'])
        self.assertFalse(decisions(h,full,3)['revised'])
        full['actions'][-1][0] += .01
        self.assertTrue(decisions(h,full,3)['revised'])
        np.testing.assert_allclose(decisions(h,full,3)['revised_endpoints_mm'],[10.,0.])

    def test_cost_ablation_changes_first_command_only(self):
        p = plan()
        h = p['horizon']
        f = h['finalists'][0]
        alt = dict(f,commands=[f['commands'][0].copy()],cost_m=.0205,
                   finish120=dict(f['finish120'],tip_m=.002))
        h['finalists'].append(alt)
        full = dict(actions=[[0]*5]*2,ticks=list(range(3)),miss=np.array([10.,8.,3.]))
        self.assertFalse(decisions(h,full,1)['changed'])
        alt['commands'][0][0] += .01
        self.assertEqual(decisions(h,full,1)['terms'],['tip_m'])
        alt['feasible'] = False
        self.assertFalse(decisions(h,full,1)['changed'])

    def test_final_frame_has_no_successor_phase(self):
        from PIL import Image
        from tools import finale_video as video
        img = Image.new('RGB',(1600,900))
        with patch.object(video,'plan_map'),patch.object(video,'font',side_effect=lambda *args:None):
            video.overlay(img,dict(phase=np.array([2,3])),plan(),1,2,False)

    def test_third_film_is_distinct(self):
        won,lost = trial(True,81.),trial(False,64.)
        a,b,c = trial(False,23.),trial(True,9.),trial(True,86.,issued=False)
        a['v116']['success'] = False
        study = [won,lost,a,b,c]
        self.assertEqual(pick(study,'gain'),(won,3))
        self.assertEqual(pick(study,'loss'),(lost,1))
        self.assertEqual(pick(study,'retry'),(a,3))
        with self.assertRaises(ValueError):
            pick([won,lost],'retry')

    def test_actual_selection_beats_only_triggering(self):
        a,b = trial(True,70.,issued=False),trial(True,8.)
        self.assertEqual(pick([a,b],'gain'),(b,2))
        c = trial(True,23.,revised=False)
        self.assertEqual(pick([trial(True,80.),trial(False,5.),c,b],'retry'),(b,2))

    def test_new_contact_and_guarded_frequency(self):
        p = plan()
        h = p['horizon']
        p['requested_hz'] = 30.
        h['vector'].update(support=None,cutoff=None,fallback=False,cap=36,generated=0,
                           proposals=[],kept=0,selected=False)
        f = h['finalists'][0]
        f.update(early=True,generated=False)
        h['terminal120']['remaining'] = 3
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
            source(p,1,'v116')
        p['horizon'].pop('terminal120')
        p['horizon']['finalists'][0].pop('finish120')
        self.assertEqual(source(p,1,'v116'),'selected')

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
