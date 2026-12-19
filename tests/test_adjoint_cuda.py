"""Numerical tests of the paddle path, risk gradient and CUDA adjoint."""
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None

from pose_lab.protocol import path
from object_lab.planner import allowed
from adjoint_lab.planner import refine
from coupled_lab.planner import _costs
from adjoint_lab.robot import robot, arm_layout


class SearchTests(unittest.TestCase):
    def test_projected_descent(self):
        q = np.array([[.36, .110, .45, .114, .46], [.44, -.006, .554, .024, .4]])
        grad = np.array([[1., -1., 2., -3., -.1], [0., 1., -.5, -1., .5]])
        steps, proposals = refine(q, grad)
        self.assertGreater(len(steps), 0)
        for candidate in proposals:
            self.assertTrue(allowed(candidate).all())
            np.testing.assert_array_equal(candidate[:, 0], q[:, 0])
            self.assertLess(((candidate-q)*grad).sum(), 0.)
            self.assertTrue((abs(candidate[:, 3]-candidate[:, 1]) <= .030000001).all())
        self.assertEqual(refine(q, grad*0)[0], [])
        with self.assertRaises(ValueError):
            refine(q, grad*np.nan)


@unittest.skipIf(torch is None, 'Requires PyTorch')
class DerivativeTests(unittest.TestCase):
    def test_trajectory_and_velocity(self):
        from adjoint_lab.gpu import trajectory
        cmd = np.array([[.36, .01, .47, .014, .437], [.42, -.006, .54, .003, .389]])
        t = np.arange(61)/60.
        x = torch.tensor(cmd, requires_grad=True)
        output = trajectory(x)
        ref = path(cmd[:, None], t)
        np.testing.assert_allclose(output.detach()[:, :, 0], ref[:, :-1], atol=1.e-14)
        np.testing.assert_allclose(output.detach()[:, :, 1], np.diff(ref, axis=1)*60, atol=1.e-13)
        self.assertTrue(torch.autograd.gradcheck(trajectory, x, fast_mode=True))

    def test_joint_endpoint_gradient(self):
        from adjoint_lab.gpu import endpoint_loss
        s, goal, _ = robot('dev')[0]
        layout = arm_layout('dev')
        end = np.broadcast_to(s, (1, 5, 2, 3, 7)).copy()
        end[..., :2] += np.random.default_rng(30).normal(size=end[..., :2].shape)*.023
        ref = _costs(end, s, goal, layout)
        xy = torch.tensor(end[0].transpose(1, 0, 2, 3)[..., :2], requires_grad=True)
        fixed = tuple(map(torch.as_tensor, (goal, s[:, :2], ref['destinations_m'][0])))
        f = lambda x: endpoint_loss(x, *fixed)
        self.assertTrue(torch.autograd.gradcheck(f, xy))
        moved = end.copy()
        moved[0, 2, 1, 0, 0] += .0001
        delta = _costs(moved, s, goal, layout)['joint_m']-ref['joint_m']
        updated = torch.tensor(moved[0].transpose(1, 0, 2, 3)[..., :2])
        self.assertAlmostEqual(float(delta[0]), (f(updated)-f(xy)).item(), places=11)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), 'Requires a CUDA device')
    def test_cuda_reverse_agrees_with_eager_bptt(self):
        # Full 60-step tape on an independent eager graph, for one development push.
        from adjoint_lab.gpu import Runner, endpoint_loss, trajectory
        from adjoint_lab.predict import V27
        from coupled_lab.planner import _commands
        from spatial_lab.model import load
        from recursive_lab.model import inputs
        s, goal, _ = robot('dev')[0]
        layout = arm_layout('dev')
        weights = load(V27)
        points = np.zeros((5, 3, 8))
        points[:, 0, 0] = np.linspace(-.3, .3, 5)
        runner = Runner(layout, weights)
        runner.record = True
        cmd = _commands(s, goal, 1)[-3:-2]
        batch = np.broadcast_to(s, (1, 5, 3, 7))
        result = runner.predict(batch, cmd, layout, points, weights)
        end = result[0, :, None]
        desired = s[1:, :2].copy()
        actual = runner.gradient(cmd, end, goal, s, desired)
        self.assertGreater(float(np.linalg.norm(actual)), 1.e-5)
        q = torch.tensor(cmd, requires_grad=True, device='cuda')
        state, shape = inputs(batch[0], layout, points)
        state = tuple(x.contiguous().cuda() for x in state)
        shape = tuple(x.contiguous().cuda() for x in shape)
        zero = torch.zeros_like(state[0])
        for tool in trajectory(q)[0]:
            state = runner.rev.engine.step(state, zero, shape, runner.net, mode='adaptive',
                                           tool=tool[:, None].expand(-1, 5, -1))
        xy = state[0][None, ..., :2].cpu()
        loss = endpoint_loss(xy, *map(torch.as_tensor, (goal, s[:, :2], desired)))
        expected = torch.autograd.grad(loss, q)[0].cpu().numpy()
        np.testing.assert_allclose(xy.detach()[0], result[0, ..., :2], atol=1.e-7)
        np.testing.assert_allclose(actual, expected, rtol=1.e-4, atol=1.e-6)
