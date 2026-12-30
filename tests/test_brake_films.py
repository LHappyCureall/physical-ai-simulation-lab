import unittest

from brake_render import pick, focus
from tools.brake_replay_video import caption


def comparison(win,other,changed=False):
    return dict(v140=dict(success=other),full=dict(success=win),
                reviews=[dict(trim_mm=0.,brake_tick=None,replanned=False,changed=changed,push=2,difference_mm=5.,under_mm=2.),
                         dict(trim_mm=0.,brake_tick=None,replanned=False,changed=False,push=3,difference_mm=14.,under_mm=-1.)])


class Replay(unittest.TestCase):
    def test_unique_passes_and_same_push(self):
        rows = [comparison(True,True),comparison(False,True),
                comparison(True,False),comparison(True,False,True)]
        self.assertIs(pick(rows,'gain')[0],rows[3])
        self.assertIs(pick(rows,'loss')[0],rows[1])
        self.assertEqual(focus(rows[1],'loss')['push'],3)
        self.assertRaises(ValueError,pick,rows[:1],'gain')

    def test_peak_is_stroke_specific(self):
        rows = [comparison(True,True),comparison(False,True)]
        rows[0]['reviews'][0]['under_mm'] = None
        rows[0]['reviews'][1]['under_mm'] = 9.1
        best,n = pick(rows,'peak')
        self.assertEqual(n,2)
        self.assertIs(best,rows[0])
        self.assertEqual(focus(best,'peak')['push'],3)

    def test_effective_trim_and_replan(self):
        row = comparison(False,True)
        row['reviews'][1].update(trim_mm=4.,brake_tick=800)
        self.assertEqual(focus(row,'peak')['push'],3)
        row['reviews'][0].update(trim_mm=3.,brake_tick=100,replanned=True)
        self.assertEqual(focus(row,'peak')['push'],2)

    def test_caption(self):
        a = comparison(False,True)
        for key in ('v140','full'):
            a[key].update(end_tick=400,final_mm=3.,peak_mm=8. if key=='v140' else 21.)
        self.assertIn('V140 passes.',caption(a,400)[1])
