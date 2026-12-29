"""V138 calibration and contact forecast API."""
import json
import unittest
import numpy as np

from phase_lab import contact,contact_fit,contact_risk as risk,contact_model as model


class Risk(unittest.TestCase):
    def test_metrics_with_ties_and_closed_upper_edge(self):
        stats = risk.metrics([0.,.5,.5,1.],[0,0,1,1])
        self.assertAlmostEqual(stats['auc'],.875)
        self.assertAlmostEqual(stats['brier'],.125)
        self.assertAlmostEqual(stats['ece'],0.)
        self.assertEqual(sum(v['n'] for v in stats['bins']),4)
        self.assertIsNone(risk.metrics([1.],[1])['auc'])

    def test_calibration_uses_only_prior_partitions(self):
        with np.load(contact_fit.TABLE,allow_pickle=False) as z:
            tab = {k:z[k] for k in z.files}
        logits = model.decode(model.load(),tab['x'],tab['base'])[1]
        net = risk.fit(tab,logits)
        ids = tab['subset']=='development'
        tab['y'][ids] = 1.e6
        tab['x'][ids] = 1.e6
        logits[ids] = -100.
        again = risk.fit(tab,logits)
        for k in net:
            np.testing.assert_array_equal(net[k],again[k])
        index = np.flatnonzero(tab['subset']=='train')[0]
        tab['group'][index] = tab['group'][tab['subset']=='calibration'][0]
        self.assertRaises(ValueError,risk.fit,tab,logits)

    def test_json_ready_decision_forecast(self):
        obs = np.array([[.49,0.,.116,0.,0.,0.,1.],[.59,.08,.116,0.,0.,0.,1.],
                        [.62,-.08,.116,0.,0.,0.,1.]])
        cmd = [.39,0.,.49,0.,.4]
        history = [(obs,cmd,obs,.19)]
        c = dict(body=0,commands=[cmd],path=[obs.tolist()])
        args = (contact.load(),obs,obs,np.array([.55,0.]),4,.3,.2,history)
        self.assertEqual(contact.predict(*args,[]),[])
        result = contact.predict(*args,[c,c])
        self.assertEqual(result[0],result[1])
        p = result[0]
        self.assertEqual(np.shape(p['xy_mm']),(5,3,2))
        self.assertEqual(max(p[k+'_mm'] for k in ('approach','push','lift','settle')),p['peak_mm'])
        for k in ('breach','breach_raw'):
            self.assertTrue(0.<p[k]<1.)
        json.dumps(result,allow_nan=False)
        cmd[2] = cmd[0]
        self.assertRaises(ValueError,contact.predict,*args,[c])
