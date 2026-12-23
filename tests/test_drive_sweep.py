"""The travel sweep measures range, keeping the matched controller study separate."""
import unittest

import numpy as np

from drive_lab import backward, robot, sweep
from reach_lab import contact


class EnvelopeTests(unittest.TestCase):
    def test_panel_contains_both_maximizers(self):
        w = backward.load()
        for split in robot.FAMILIES:
            shape = robot.arm_layout(split)
            state, goal, props = robot.protocol('paired')[2](split)[0]
            mass, mu = props[0]
            spec = sweep.panel(state, goal, shape, mu, mass, w)
            self.assertEqual(len(set(spec['indices'])), 4)
            self.assertTrue(contact.screen(contact.frame(state, shape), np.asarray(spec['commands'])).all())
            for weights, j, field in [(w, 0, 'prediction_mm'),
                                      (np.zeros_like(w), spec['nominal_pick'], 'nominal_mm')]:
                reach = backward.capacity(weights, state, goal, shape, mu, mass)[0]
                self.assertAlmostEqual(spec[field][j], reach*1000)
            self.assertIsNone(sweep.panel(state, state[0, :2], shape, mu, mass, w))

    def test_common_start_and_trajectory_constraint(self):
        archive = dict(ticks=[0, 1, 2, 3], state=np.zeros((4, 3, 13)),
                       q=np.zeros((4, 9)), tcp=np.zeros((4, 3)))
        archive['state'][:, :, 6] = 1.
        spec = dict(commands=[[.4, 0., .5, 0., .4]], direction=[1., 0.])
        data = dict(state=np.zeros((627, 3, 13)), paddle=np.zeros((626, 3)),
                    contact=np.zeros((626, 3, 3)), phase=np.zeros(626), q=np.zeros((627, 9)),
                    tcp=np.zeros((627, 3)), velocity=np.zeros(9), cmd=np.array(spec['commands'][0]))
        data['state'][:, :, 6] = 1.
        data['state'][-1, 0, :2] = [.072, .014]
        data['state'][326, 1, 1] = .021
        result = sweep.trial(data, archive, spec, 0)
        self.assertAlmostEqual(result['measured_mm'], 72.)
        self.assertTrue(result['breach'])
        data['state'][0, 1, 0] = .0001
        with self.assertRaises(ValueError):
            sweep.trial(data, archive, spec, 0)
        data['state'][0, 1, 0] = 0.
        data['state'][0, 1, 9] = .002
        with self.assertRaises(AssertionError):
            sweep.trial(data, archive, spec, 0)
