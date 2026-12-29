"""V132 film selection is deterministic and tied to the exact approach exposure."""
import unittest
from unittest.mock import patch

import numpy as np

from focus_render import exposure, pick, focus
from tools.focus_replay_video import caption, verify_pair


def case(a, b, gap, seen, target=False):
    event = dict(difference_mm=gap, gained=seen, target=target, push=2)
    return dict(v128=dict(success=a), full=dict(success=b), reviews=[event])


class FocusComparison(unittest.TestCase):
    def test_separate_outcomes_and_recovered_contact(self):
        rows = [case(False, True, 5., 2), case(True, False, 6., 1), case(True, True, 10., 1),
                case(True, True, 8., 1, True), case(False, True, 1., 0)]
        for j, direction in zip([0, 1, 3], ['gain','loss','vision']):
            self.assertIs(pick(rows, direction)[0], rows[j])
        self.assertRaises(ValueError, pick, rows[:2], 'vision')
        self.assertRaises(ValueError, pick, rows[2:4], 'gain')

    def test_event_clock(self):
        row = case(False, True, 4., 1)
        row['reviews'].append(dict(difference_mm=1., gained=2, target=True, push=4))
        self.assertEqual(focus(row, 'gain')['push'], 2)
        self.assertEqual(focus(row, 'vision')['push'], 4)
        row['reviews'].clear()
        self.assertRaises(ValueError, pick, [row], 'gain')

    def test_secondary_complements_primary(self):
        top = np.array([False, True, False])
        e = exposure(top, [True, True, False])
        self.assertEqual((e['primary'], e['gained'], e['target']), (1, 1, True))
        self.assertRaises(ValueError, exposure, top, [True, False, False])

    def test_verify_current_pair_and_reject_old_baseline(self):
        rows = {m:dict(miss=np.array([.5]),peak=np.array([0.]),end=0,slow_ticks=[1,2])
                for m in ('v128','full')}
        report = dict(selection={},physics_steps=0,video={},
                      capture={m:dict(ticks=[0],max_tcp_error_mm=.01) for m in rows})
        with patch('tools.focus_replay_video.schedule', return_value=([],{},0)), \
             patch('tools.focus_replay_video.video_clock', return_value={}):
            verify_pair(report,rows,{})
            report['capture']['v124'] = report['capture'].pop('v128')
            self.assertRaises(ValueError,verify_pair,report,rows,{})

    def test_end_caption_supports_both_directions(self):
        for a, b, name in [(True, False,'V128'), (False, True,'V132')]:
            r = case(a, b, 5., 0)
            for k in ('full','v128'):
                r[k].update(end_tick=1500, final_mm=7. if r[k]['success'] else 11., peak_mm=0.)
            self.assertIn(name+' passes', caption(r, 1500)[1])
