"""Tests for calibrated probabilities, adaptive dispatch and impulse validation."""
from unittest import TestCase,skipIf
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@skipIf(torch is None,'Requires the V95 and V98 prediction stack')
class ForecastAudit(TestCase):
    def setUp(self):
        from tandem_lab import spin_audit,spin_impulse
        self.audit,self.imp = spin_audit,spin_impulse
        self.draws = np.array([[0,1],[1,0],[0,0],[1,1]])

    def test_calibration_boundaries(self):
        p = np.array([0.,.025,.05,.1,.2,1.])
        bins = self.audit.bin_risk(p,np.array([0,1,0,0,1,1]))
        self.assertEqual([b['windows'] for b in bins],[1,1,1,1,2])
        self.assertEqual([b['events'] for b in bins],[0,1,0,0,2])

    def test_brier_on_common_event(self):
        rows = [dict(index=0,error=35.,prior=30.,p=.9,prior_p=.1,prior_radius=30.),
                dict(index=0,error=29.,prior=31.,p=.1,prior_p=.9,prior_radius=30.),
                dict(index=1,error=30.,prior=29.,p=.1,prior_p=.1,prior_radius=30.)]
        check = self.audit.compare_risk(rows,self.draws)
        self.assertAlmostEqual(check['v95']['brier'],.01)
        self.assertEqual(check['v95']['covered_layouts'],1)
        self.assertAlmostEqual(check['paired_brier_gain'],1.6/3.)
        self.assertEqual(self.audit.compare_risk([],self.draws),{})

    def test_piecewise_spin(self):
        change = np.zeros((1,4,3,3))
        change[...,0] = [6.,-6.,-12.]
        profile = self.imp.interpolate(np.zeros((1,4)),change)
        self.assertEqual(profile.shape,(1,4,25))
        np.testing.assert_allclose(profile[0,0],np.r_[np.arange(6),np.arange(6,-13,-1)],atol=1.e-10)

    def test_profile_rmse(self):
        rows = [dict(index=0,before=np.ones(4),after=np.zeros(4),defect=0.),
                dict(index=1,before=np.full(4,7.),after=np.full(4,2.),defect=0.)]
        result = self.imp.metrics(rows,self.draws)
        self.assertEqual(result['spin_profile']['v95'],2.)
        self.assertEqual(result['spin_profile']['v98'],1.)
        self.assertEqual(result['windows'],2)
        self.assertEqual(self.imp.metrics([],self.draws),dict(windows=0))
