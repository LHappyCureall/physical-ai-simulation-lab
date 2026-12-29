"""The early stop needs both a verified trajectory and a comfortable margin."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from focus_lab import fast


class TestFocusFast(TestCase):
    def test_keeps_looking_when_no_verified_finish(self):
        good = dict(commands=['a','b'], feasible=True, peak_mm=16., predicted_hit_mass=.5)
        for bad in (dict(peak_mm=16.01), dict(predicted_hit_mass=.49),
                    dict(feasible=False), dict(commands=['a'])):
            strategy = object.__new__(fast.Strategy)
            strategy.remaining = 4
            strategy.pool = [dict(good, **bad)]
            with patch.object(fast.parent.Strategy, 'children', return_value='continue'):
                self.assertEqual(strategy.children(None, None, None, None, 3), 'continue')
            strategy.pool.append(good)
            self.assertIsNone(strategy.children(None, None, None, None, 3))

    def test_probe_and_speed_control_delegate_to_parent(self):
        for mode, history in [('full', []), ('nofast', ['probe'])]:
            with patch.object(fast.parent, 'plan', return_value='prior') as base:
                self.assertEqual(fast.plan(None, None, 5-len(history), None, None,
                                           mode, history), 'prior')
                self.assertEqual(base.call_args.args[5], 'full')

    def test_candidate_selection_defers_rotation_to_final_review(self):
        h = dict(selected=0, finalists=[dict(early=False, generated=True)], vector={}, reserve={})
        result = dict(commands=['first'], horizon=h)
        cache = dict(engine=SimpleNamespace(), specialist='frozen')
        with patch.object(fast.parent.base, 'decide', return_value=result), \
                patch.object(fast.parent.tandem, 'revise') as revise:
            updated = fast.plan(None, None, 4, [None, None, cache], None,
                                'full', [(None, None, None, .5)])
        self.assertEqual(revise.call_args.args[5], 'noworld')
        self.assertTrue(h['vector']['selected'])
        self.assertEqual(updated['requested_hz'], 0.)
        self.assertNotIn('warning', h)
