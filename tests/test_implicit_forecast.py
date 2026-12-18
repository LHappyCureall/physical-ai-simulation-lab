"""Block calibration, rotational mean and per-world step selection."""
import unittest
import numpy as np
import torch

from implicit_lab.model import refine
from implicit_lab.score import average, blocks, bound


class ForecastTest(unittest.TestCase):
    def test_block_is_world_mean_over_time_and_objects(self):
        x = np.arange(2*120*3).reshape(2,120,3)
        np.testing.assert_allclose(blocks(x),[[89.5,269.5],[449.5,629.5]])

    def test_order_statistic_and_extrapolation(self):
        e = np.arange(1,21)[:,None]*np.array([[1.,2.]])
        s = np.ones_like(e)
        y = np.array([[19.,39.,38.]])
        report = bound((e,s),(y,np.ones_like(y)),True)
        self.assertEqual(report['rank'],19)
        self.assertEqual(report['upper'],[[19.,38.,38.]])
        self.assertEqual(report['in_range']['coverage'],.5)
        self.assertEqual(report['extrapolated']['coverage'],1.)

    def test_bound_is_independent_of_test_outcomes(self):
        e = np.arange(1.,21.)[:,None]
        t = np.array([[2.,3.]])
        for y in (np.zeros_like(t),1000*t):
            row = bound((e,2*e),(y,t),True)
            self.assertEqual(row['upper'],[[1.,1.5]])
            self.assertEqual(bound((e,2*e),(y,t),False)['upper'],[[19.,19.]])

    def test_chordal_mean_is_sign_invariant(self):
        a = np.array([[[[1.,0.,0.,0.,0.,.6,.8]]]])
        b = a.copy()
        b[...,0] = 4.
        b[...,3:] *= -1.
        out = average([a,b,a])
        self.assertAlmostEqual(out[0,0,0,0],2.)
        self.assertAlmostEqual(abs(out[0,0,0,3:]@a[0,0,0,3:]),1.)

    def test_angular_motion_or_impulse_refines_just_that_world(self):
        R = torch.eye(3).expand(4,2,3,3)
        v = torch.zeros(4,2,3)
        L = torch.zeros_like(v)
        f = torch.zeros(4,2,2,3)
        v[1,1,0] = .63
        L[2,0,1] = 12.
        f[3,1,0,0] = 40.
        mode = refine((None,R,v,L),(None,None,torch.ones(4,2,1),None,None,R),f)
        self.assertEqual(mode.tolist(),[False,True,True,True])
