"""Test V112 film selection, recovery evidence and the winner-only warning."""
from unittest import TestCase

from rescue_render import pick,source


def trial(success,retry=False,reserve=False,selected=False):
    return dict(full=dict(success=success),v46=dict(success=not success),
                generation='selected' if selected else 'alternative',changes=[],
                recovered=[4] if retry else [],reserve=[3] if reserve else [],
                winner_reserve=[3] if reserve else [])


def plan():
    u = [.4,0.,.45,0.,.5]
    offer = dict(command=u,body=0,kept=True)
    v = dict(mode='full',device='cuda',generated=1,kept=1,adaptive=True,hypotheses=5,
             allow_neighbor=True,fallback=True,cautious=False,support=.42,cutoff=.60,
             cap=44,uncertain=True,candidates=2,retained=2,scores_mm=[3.,2.],
             indices=[0,1],proposals=[offer],selected=True)
    f = dict(generated=True,body=0,commands=[u.copy()],feasible=True,peak_mm=13.,
             base_cost_m=.02,cost_m=.02)
    first = dict(total_m=.02,lateral_m=0.,learn_m=0.,world_m=0.,radius_deg=None,tail_prob=None)
    second = dict(joint_m=0.,geometry_m=0.,spill_m=0.,value_m=0.,total_m=.02)
    warning = dict(radius_deg=21.,tail_prob=.03,source='single')
    h = dict(vector=v,stage='direct',body=0,finalists=[f],selected=0,warning=warning,
             lateral=dict(prior=0,rows=[first]),
             tandem=dict(prior=0,rows=[second],mode='full',world_skipped=False))
    return dict(commands=[u.copy()],horizon=h)


class VideoSource(TestCase):
    def test_retry_records_progress_even_when_both_fail(self):
        a,b,c = trial(False,retry=True),trial(False,retry=True),trial(True)
        a['v46']['success'] = False
        a['progress_mm'] = [8.]
        b['progress_mm'] = [2.]
        self.assertEqual(pick([c,b,a],'retry'),(a,2))
        with self.assertRaises(ValueError):
            pick([c],'retry')

    def test_comparisons_prioritize_executed_recovery(self):
        a,b = trial(True,selected=True),trial(True,retry=True)
        c,d = trial(False,retry=True),trial(True,reserve=True)
        e = trial(True,retry=True,reserve=True)
        e['v46']['success'] = True
        self.assertEqual(pick([a,b,c,d,e],'gain'),(b,3))
        self.assertEqual(pick([a,b,c,d,e],'loss'),(c,1))
        self.assertEqual(pick([a,c,d],'gain'),(d,2))
        with self.assertRaises(ValueError):
            pick([a,d,e],'loss')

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
        self.assertEqual(source(p,1),'rescued')
        original['feasible'] = True
        with self.assertRaises(ValueError):
            source(p,1)
        original['feasible'] = False
        h['rescue']['success'] = False
        with self.assertRaises(ValueError):
            source(p,1)
