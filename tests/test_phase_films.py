import unittest

from phase_render import pick, focus
from tools.phase_replay_video import caption


def comparison(win,other,changed=False):
    return dict(v136=dict(success=other),full=dict(success=win),
                reviews=[dict(changed=changed,push=2,difference_mm=5.,under_mm=2.),
                         dict(changed=False,push=3,difference_mm=14.,under_mm=-1.)])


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

    def test_caption(self):
        a = comparison(False,True)
        for key in ('v136','full'):
            a[key].update(end_tick=400,final_mm=3.,peak_mm=8. if key=='v136' else 21.)
        self.assertIn('V136 passes.',caption(a,400)[1])
