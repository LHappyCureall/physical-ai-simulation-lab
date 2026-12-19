"""Check V38 contact access, search objective, controller memory and demonstration provenance."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from object_lab.observations import digest
from pose_lab.audit import read
from reach_lab import contact
from sequence_lab import actions, planner, replay, robot, score


ROOT = Path(__file__).resolve().parents[1]/'reference/sequence'


class SequenceTest(unittest.TestCase):
    def test_protocol(self):
        seeds = set()
        for block in robot.BLOCKS:
            modes, splits, source = robot.protocol(block)
            self.assertEqual(robot.budget(block), 5 if block == 'extended' else 3)
            self.assertIn('sequence', modes)
            for split in ('dev', 'low', 'high'):
                self.assertNotIn(splits[split][0], seeds)
                seeds.add(splits[split][0])
                self.assertEqual(len(source(split)), splits[split][1])

    def test_obstacle_is_first_not_target(self):
        layout = [np.zeros((1, 2))]*3
        state = np.zeros((3, 7))
        state[:, 6] = 1.
        state[:, :2] = [[.40, 0.], [.56, .061], [.60, -.10]]
        geometry = contact.frame(state, layout)
        q, body = actions.obstacle(state, geometry, np.array([.57, 0.]))
        self.assertEqual(body, 1)
        self.assertGreater(len(q), 0)
        self.assertTrue(contact.screen(actions.focus(geometry, body), q).all())
        self.assertFalse(contact.screen(geometry, q).any())
        np.testing.assert_array_equal(geometry[0][:, 0], state[:, :2])
        with self.assertRaises(ValueError):
            actions.focus(geometry, -1)

    def test_no_compensation_after_early_breach(self):
        poses = np.zeros((3, 5, 2, 3, 7))
        poses[0, :, 0, 1, 0] = .025
        poses[1, :, -1, 2, 0] = .025
        poses[2, :, -1, 0, 0] = .007
        rank = planner.cost(poses, np.zeros((3, 7)), np.zeros(2))
        self.assertEqual(rank.argmin(), 2)
        self.assertGreater(rank[0], rank[1])

    def test_material_updates_skip_obstacle(self):
        cache = dict(moves=0, target_steps=[0])
        state = np.zeros((3, 7))
        goal = np.array([.1, .1])
        models = ((([None],),), None, cache)
        context = dict(commands=[[.42, 0, .52, 0, .42]], sequence=dict(body=1))
        prior = (np.zeros((1, 3, 8)), np.ones(49)/49)
        with patch.object(planner.beam, 'update', return_value=prior) as update, \
                patch.object(planner, 'search', return_value=context):
            planner.plan(state, goal, 2, models, (), 'sequence', ['probe'])
            self.assertEqual(cache['moves'], 1)
            context['sequence']['body'] = 0
            planner.plan(state, goal, 1, models, (), 'sequence', ['probe', 'nudge'])
            self.assertEqual(update.call_args.args[0], ['probe'])
            self.assertEqual(cache['target_steps'], [0, 2])

    def test_reset_drops_prior_queue(self):
        cache = dict(follow=np.ones(5), moves=1, target_steps=[0, 2])
        with patch.object(planner.previous, 'plan', return_value={}) as probe:
            planner.plan(np.zeros((3, 7)), np.zeros(2), 5, (None, None, cache), (), 'sequence', [])
            self.assertEqual(probe.call_args.args[2], 3)
        self.assertEqual(cache, dict(follow=None, moves=0, target_steps=[0]))

    def test_logged_choices_match_objective(self):
        trials = list((ROOT/'robot/low').glob('sequence-*.json'))
        self.assertEqual(len(trials), 6)
        for f in trials:
            z = np.load(f.with_suffix('.npz'))
            with z:
                for step in read(f)['plans'][1:]:
                    if step['commands']:
                        log = step['sequence']
                        scores = planner.cost(np.array(log['paths']), z['observed'][0], z['goal'])
                        np.testing.assert_allclose(scores, log['objective_m'], atol=1.e-8)
                        self.assertEqual(int(scores.argmin()), log['selected'])

    def test_film_is_outside_denominator(self):
        info = read(ROOT/'film.json')
        source = ROOT/info['original']
        self.assertEqual(info['sha256'], digest(source))
        with np.load(ROOT/'film.npz') as film, np.load(source) as trial:
            np.testing.assert_array_equal(film['actions'], trial['actions'])
            for name, z in [('replay', film), ('original_result', trial)]:
                outcome = score._outcome(z['state'], z['ticks'], z['goal'])
                replay.check(outcome, info[name])
            diff = np.linalg.norm(film['state'][..., :2]-trial['state'][..., :2], axis=-1)
            self.assertAlmostEqual(1000.*float(diff.max()), info['max_center_delta_mm'], places=5)
        self.assertNotIn('film.npz', score.sources(ROOT))

    def test_replay_rejects_missing_keys_and_changed_action(self):
        with self.assertRaises(ValueError):
            replay.check({'selected': 2}, {})
        with self.assertRaises(AssertionError):
            replay.check([[.4, .1]], [[.4, .2]])
