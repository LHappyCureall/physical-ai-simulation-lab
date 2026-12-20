"""Chronology, train/validation separation and cold-control checks for V55."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from continual_lab.explore import Robust
from object_lab.observations import digest
from terminal_lab import explore,robot


class MultiRoundExploration(unittest.TestCase):
    def test_train_only_shapes_and_untouched_validation(self):
        self.assertEqual(robot.independence()['v55'],32)
        def ids(block):
            return {index for _,tiles in robot.SCENES[block] for index in tiles}
        training = ids('round1')|ids('round2')
        self.assertTrue(training.isdisjoint(ids('validation')|ids('test')))
        for block,(seed,n,modes) in robot.ADAPT.items():
            for offset,s in enumerate(('low','high'),1):
                spec = explore.schedule(block,s)
                self.assertEqual(spec['seed'],seed+offset)
                self.assertEqual(spec['recordings'],[f'{modes[0]}-{i:03d}' for i in range(n)])

    def test_fresh_stream_and_forbidden_blocks(self):
        a,parent = explore.resume(Path('.'),'round1','high')
        self.assertIsNone(parent)
        self.assertEqual(a.model.count,0)
        for block,split in [('paired','low'),('ablate','high'),('round1','dev')]:
            with self.assertRaises(ValueError):
                explore.resume(Path('.'),block,split)

    def test_resumed_information_and_mean_both_carried_over(self):
        for split in ('low','high'):
            first,tag = explore.resume(robot.ROOT,'round2',split)
            self.assertEqual((tag['block'],tag['split']),('round1',split))
            self.assertFalse(first.model.frozen)
            self.assertGreater(first.model.count,0)
            self.assertGreater(np.linalg.norm(first.model.weights()),0.)
            x = np.array([1.,0.,0.,0.,0.,0.,0.])
            self.assertLess(first.model.novelty(x),Robust().novelty(x))
            second,tag = explore.resume(robot.ROOT,'validation',split)
            self.assertEqual(tag['block'],'round2')
            self.assertGreater(second.model.count,first.model.count)
            self.assertTrue(second.model.frozen)
            with self.assertRaises(RuntimeError):
                second.model.update(x,np.zeros(3))
            self.assertEqual(second.feedback,[])

    def test_reject_wrong_surface_and_damaged_weights(self):
        source = robot.ROOT/'round1'/'low'
        with TemporaryDirectory() as root:
            base = Path(root)
            for split in ('low','high'):
                folder = base/'round1'/split
                folder.mkdir(parents=True)
                for f in ('weights.npz','labels.json','manifest.json'):
                    (folder/f).write_bytes((source/f).read_bytes())
            broken = base/'round1/low/weights.npz'
            broken.write_bytes(broken.read_bytes()+b'X')
            self.assertNotEqual(digest(broken),json.loads((source/'manifest.json').read_bytes())['weights'])
            for split in ('low','high'):
                with self.assertRaises(ValueError):
                    explore.resume(base,'round2',split)
