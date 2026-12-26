"""The matched intervention panel must retain all distinct first commands."""
import unittest
from unittest.mock import patch

from bound_lab import contrast


class Contrast(unittest.TestCase):
    def setUp(self):
        pool = [dict(first=[1]),dict(first=[2])]
        self.search = dict(review=pool,stroke=1)
        self.study = dict(cases=[dict(full=dict(searches=[self.search]))],
                          full=dict(rerank=dict(overall=dict(changed=dict(v78=dict(commands=1))))))
        self.events = [dict(layout='low-000',push=3,command=dict(v83=[1],v79=[3]))]
        self.policy = dict(comparisons=dict(v79_to_v83=dict(changes=self.events,command_changes=1)))

    def rows(self):
        with patch.multiple(contrast, verify_cases=lambda *a:None, roster=lambda block:[('low',0)],
                            changes=lambda x:{'v78':{'command':True}},
                            winners=lambda x:dict(full=0,v78=1)):
            return contrast.alternatives(self.study,self.policy)

    def test_two_different_swaps_on_one_layout(self):
        self.assertEqual(self.rows(), [('low',0,1,'v78',[[1],[2]]),('low',0,2,'v79',[[1],[3]])])

    def test_duplicate_event_and_missing_command(self):
        self.events.append(self.events[0])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.rows()
        self.events.pop()
        self.events[0]['command']['v79'] = [1]
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            self.rows()
