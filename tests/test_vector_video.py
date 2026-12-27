"""Verify the V104 film selection rule and provenance of the issued command."""
from unittest import TestCase

from vector_render import pick,source


def trial(pass_full,group,changed=False):
    return dict(full=dict(success=pass_full),v46=dict(success=not pass_full),
                generation=group,changes=[dict(push=2)] if changed else [])


def plan():
    u = [.4,0.,.45,0.,.5]
    offer = dict(command=u,body=0,kept=True)
    v = dict(mode='full',device='cuda',generated=1,kept=1,adaptive=True,hypotheses=5,
             allow_neighbor=True,cap=36,uncertain=True,candidates=2,retained=2,
             scores_mm=[3.,2.],indices=[0,1],proposals=[offer],selected=True)
    f = dict(generated=True,body=0,commands=[u.copy()],feasible=True)
    return dict(commands=[u.copy()],horizon=dict(vector=v,stage='direct',body=0,finalists=[f],selected=0))


class VideoSource(TestCase):
    def test_decisive_cases_prefer_executed_learned_command(self):
        a,b,c = trial(True,'alternative',True),trial(False,'selected'),trial(True,'selected')
        d = trial(True,'selected',True)
        e = trial(True,'selected',True)
        e['v46']['success'] = True
        self.assertEqual(pick([e,a,b,c],'gain'),(c,2))
        self.assertEqual(pick([e,a,b,c,d],'gain'),(d,3))
        self.assertEqual(pick([e,a,b,c,d],'loss'),(b,1))
        with self.assertRaises(ValueError):
            pick([a,c,d],'loss')

    def test_was_command_really_generated(self):
        p = plan()
        self.assertEqual(source(p,1),'selected')
        with self.assertRaises(ValueError):
            source(p,2)
        p['commands'][0][0] += .001
        with self.assertRaises(ValueError):
            source(p,1)
        p = plan()
        p['horizon']['vector']['proposals'][0]['command'][0] += .001
        with self.assertRaises(ValueError):
            source(p,1)

    def test_alternative_is_distinct_from_execution(self):
        p = plan()
        h = p['horizon']
        h['vector']['selected'] = False
        p['commands'][0][0] += .02
        h['finalists'].append(dict(commands=p['commands'],generated=False,body=0,feasible=True))
        h['selected'] = 1
        self.assertEqual(source(p,1),'alternative')
        h['finalists'][0]['feasible'] = False
        self.assertEqual(source(p,1),'kept')
