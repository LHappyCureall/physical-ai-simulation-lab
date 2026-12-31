import unittest
from unittest.mock import patch
from choice_lab import direct


class Intervention(unittest.TestCase):
    def test_binary_requires_support_and_distinct_contacts(self):
        def arm(start,body=0):
            return dict(feasible=True,body=body,commands=[[start,0.,.510,0.,.33]])
        pool = [arm(.4),arm(.401),arm(.45,1),arm(.5)]
        rows = [dict(blocked=False),dict(blocked=False),dict(blocked=False),dict(blocked=True)]
        plan = dict(horizon=dict(finalists=pool),descent128=dict(rows=rows),estimated_mass=.2,
                    estimated_friction=.37)
        h = [(None,)*4]*2
        with patch.object(direct.impact,'choices',return_value=dict(norl=0)), \
                patch.object(direct,'features'), patch.object(direct.returns,'load'), \
                patch.object(direct.returns,'estimates') as scored:
            self.assertIsNone(direct.policy(plan,None,None,h))
            pool[1] = arm(.403)
            scored.return_value = [{},dict(excess=0.)]
            self.assertEqual(direct.policy(plan,None,None,h)['choose'],0)
            scored.return_value = [{},dict(excess=.02)]
            self.assertEqual(direct.policy(plan,None,None,h)['choose'],1)
            pool[0]['body'] = 2
            self.assertIsNone(direct.policy(plan,None,None,h))

    def test_wrong_history(self):
        with self.assertRaises(ValueError):
            direct.policy({},None,None,[])
