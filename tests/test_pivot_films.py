import unittest

from pivot_render import pick, focus
from tools.pivot_fork_video import timeline
from tools.pivot_replay_video import caption


def comparison(win,other,generated=False):
    return dict(v132=dict(success=other),full=dict(success=win),
                reviews=[dict(generated=generated,push=2,difference_mm=50.),
                         dict(generated=False,push=3,difference_mm=4.)])


class Replay(unittest.TestCase):
    def test_unique_passes_and_same_push(self):
        rows = [comparison(True,True),comparison(False,True),
                comparison(True,False),comparison(True,False,True)]
        self.assertIs(pick(rows,'gain')[0],rows[3])
        self.assertIs(pick(rows,'loss')[0],rows[1])
        self.assertEqual(focus(rows[1],'loss')['push'],3)
        self.assertRaises(ValueError,pick,rows[:1],'gain')

    def test_timeline_pins_shorter_arm(self):
        ids = timeline({'full':dict(end=1861),'left':dict(end=1221),'right':dict(end=1243)})
        self.assertEqual(ids[-1],1861)
        self.assertIn(330,ids)
        self.assertEqual(ids[ids.index(330)+1],332)

    def test_caption(self):
        a = comparison(False,True)
        for key in ('v132','full'):
            a[key].update(end_tick=400,final_mm=3.,peak_mm=8. if key=='v132' else 21.)
        self.assertIn('V132 passes.',caption(a,400)[1])
