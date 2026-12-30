"""Clock, selection and measurement checks for the V148 films."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from tools import repeat_video as film


def event(tick,early=0.,side=0.,brake=False):
    return dict(global_tick=500+tick,tick=tick,early_trim_mm=early,lateral_mm=side,
                trim_mm=early,base_trim_mm=0.,base_alarm=brake)


def example(case,wins,events):
    return dict(case=case,split='low',rows=[[],events],pushes=[0,500],
                full=dict(success=wins,final_mm=5. if wins else 12.,peak_mm=4.),
                v144=dict(success=not wins,final_mm=18. if wins else 9.,peak_mm=4.))


class Comparison(unittest.TestCase):
    def test_opposite_outcomes_and_physical_requests(self):
        gain = example(2,True,[event(48,early=2.),event(56,brake=True)])
        loss = example(0,False,[event(48,early=3.),event(56,side=-1.4)])
        selected = film.select([gain,loss])
        self.assertEqual(selected['gain']['case'],2)
        self.assertEqual(selected['loss']['case'],0)
        self.assertEqual(selected['early']['tick'],548)
        self.assertEqual(selected['early']['case'],2)
        self.assertEqual(selected['lateral']['case'],0)
        self.assertEqual(selected['lateral']['push'],2)
        self.assertAlmostEqual(selected['lateral']['lateral_mm'],-1.4)
        with self.assertRaises(ValueError):
            film.select([loss])

    def test_no_film_with_unmeasured_adjustment(self):
        rows = [example(0,True,[event(48)]),example(1,False,[event(48)])]
        with self.assertRaises(ValueError):
            film.select(rows)

    def test_replay_never_runs_backward_or_skips_focus(self):
        for focus in (1,498,999):
            ticks,poster = film.timeline(1000,focus)
            self.assertEqual(ticks[0],0)
            self.assertTrue(np.all(np.diff(ticks)>=0))
            self.assertLessEqual(max(np.diff(ticks)),8)
            self.assertEqual(ticks[poster:poster+film.HOLD],[focus]*film.HOLD)
            self.assertEqual(ticks[-75:],[1000]*75)
        with self.assertRaises(ValueError):
            film.timeline(500,500)

    def test_peak_includes_intermediate_ticks(self):
        state = np.zeros((8,3,13))
        state[3,2,1] = -.020
        z = dict(state=state,phase=np.arange(7),hz=240,goal=np.array([.010,0.]))
        self.assertTrue(film.outcome(z)['success'])
        state[3,2,1] -= .000001
        stats = film.outcome(z)
        self.assertAlmostEqual(stats['peak_mm'],20.001)
        self.assertFalse(stats['success'])
        state[3,2,1] = np.nan
        with self.assertRaises(ValueError):
            film.outcome(z)

    def test_existing_output_prevents_any_copies(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'v148-lateral.png').write_bytes(b'Existing')
            with self.assertRaises(FileExistsError):
                film.publish(folder,folder,folder)
            self.assertFalse((folder/'film-index.json').exists())
            self.assertEqual((folder/'v148-lateral.png').read_bytes(),b'Existing')
