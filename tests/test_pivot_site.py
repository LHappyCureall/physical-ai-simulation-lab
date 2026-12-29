"""Display data preserve push boundaries, drift peaks and held-out groups."""
import unittest

import numpy as np

from tools.pivot_site import path_samples,checkpoints,dispatches


class Playback(unittest.TestCase):
    def sample(self,ticks=(0,7,19),peak=23.):
        state = np.zeros((20,3,3))
        state[:,0,0] = np.arange(20)*.001
        state[9,2,1] = -.023
        return path_samples(state,np.asarray(ticks),np.array([.01,0.]),np.zeros((2,2)),
                            dict(miss_mm=9.,peak_mm=peak,success=False),12.)

    def test_extremum_between_display_samples(self):
        data = self.sample()
        self.assertEqual(data['stop'],[7,19])
        self.assertEqual([p[0] for p in data['path']],[0,7,8,16,19])
        self.assertEqual([p[-1] for p in data['path']],[12,12,12,23,23])
        self.assertEqual(data['path'][-1],[19,9.,0.,9.,23.])
        self.assertFalse(data['ok'])

    def test_invalid_alignment(self):
        for ticks in ((1,7,19),(0,8,8,19),(0,17)):
            with self.assertRaises(ValueError):
                self.sample(ticks)
        with self.assertRaises(ValueError):
            self.sample(peak=12.)

    def test_issued(self):
        cases = dispatches()
        self.assertEqual(len(cases),9)
        late = [(r['split'],r['case']) for r in cases if r['breach'] is not None]
        self.assertEqual(late,[('high',0),('east',4)])
        for r in cases:
            self.assertAlmostEqual(max(r['prior'],max(r['curve'])),r['peak'],delta=.0001)
            if r['breach'] is not None:
                self.assertLess(r['breach'],r['lift'])
                self.assertGreater(r['tick'],r['lift'])
                self.assertLess(r['plan'],20.)

    def test_historical_interventions(self):
        rows = checkpoints()
        self.assertEqual(sum(r['withheld'] for r in rows),4)
        self.assertEqual([sum(r['tracks'][i]['ok'] for r in rows) for i in range(3)],[11,16,10])
        for r in rows:
            tracks = r['tracks']
            np.testing.assert_allclose([t['path'][0] for t in tracks],[tracks[0]['path'][0]]*3,atol=.001)
            for t in tracks:
                self.assertIn(t['stop'][0],[x[0] for x in t['path']])
            if r['film']:
                self.assertEqual((r['split'],r['case']),('low',16))
                self.assertEqual([t['ok'] for t in tracks],[False,False,True])
