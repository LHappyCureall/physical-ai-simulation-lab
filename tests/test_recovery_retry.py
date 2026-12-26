"""Safety bounds for extra contacts and conservative deployment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from reach_lab import contact
from recovery_lab import promotion, resume, robot
from recovery_lab.retry import grid


class ExtraContact(unittest.TestCase):
    def test_grid(self):
        for split in robot.FAMILIES:
            layout = robot.arm_layout(split)
            tested = 0
            for state,goal,_ in robot.protocol('paired')[2](split):
                commands = grid(state,goal,layout)
                self.assertEqual(commands.shape[1:],(5,))
                self.assertLessEqual(len(commands),20)
                self.assertTrue(np.isfinite(commands).all())
                if len(commands):
                    self.assertTrue(contact.screen(contact.frame(state,layout),commands,.006).all())
                    d = np.linalg.norm(commands[:,None,:4]-commands[None,:,:4],axis=-1)
                    self.assertTrue((d[np.triu_indices(len(d),1)]>.005).all())
                tested += len(commands)
                self.assertEqual(grid(state,state[0,:2],layout).shape,(0,5))
            self.assertGreater(tested,0)

    def test_restore_uses_only_the_remaining_budget(self):
        stroke = dict(case=0,fork_index=4,recovery={'commands':[[.4,0.,.5,.1,.44]]})
        forced = resume.intervene({'commands':[]},'resume',stroke,None,None)
        forced['commands'].clear()
        self.assertEqual(len(stroke['recovery']['commands']),1)
        for k in (0,5):
            with self.assertRaises(ValueError):
                resume.intervene({'commands':[]},'resume',dict(stroke,fork_index=k),None,None)
        with self.assertRaises(ValueError):
            resume.intervene({'commands':[1]},'resume',stroke,None,None)

    def test_recheck_before_selection(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            receipt = root/'promotion.json'
            with patch.object(promotion,'decide',return_value={'default':'full','hashes':{'gate':'a'}}):
                receipt.write_text('{"default":"full","hashes":{"gate":"a"}}',encoding='utf8')
                self.assertEqual(promotion.active(root),'full')
                receipt.write_text('{"default":"full","hashes":{"gate":"b"}}',encoding='utf8')
                self.assertEqual(promotion.active(root),'v46')
                receipt.write_text('{"default":"full",',encoding='utf8')
                self.assertEqual(promotion.active(root),'v46')
