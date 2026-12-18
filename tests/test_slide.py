"""Synthetic integration, gradients and information boundary for slide calibration."""
import unittest
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def _fixture(a):
    # Independent scalar 120 Hz reference, including pre-step impulses.
    x, v = -.074, 0.
    samples = [x]
    for tick in range(1, 481):
        if tick in (42, 228):
            v += 1.08 if tick == 42 else -1.08
        v = np.sign(v)*max(abs(v)-a/120, 0.)
        x += v/120
        if tick % 4 == 0:
            samples.append(x)
    return dict(time=np.arange(121)/30, samples=dict(pot_x_m=np.asarray(samples)))


@unittest.skipIf(torch is None, "Optional slide calibration uses PyTorch")
class SlideTests(unittest.TestCase):
    def test_integrator_and_gradient(self):
        from asset_lab.slide import integrate
        a = torch.tensor(3.89, dtype=torch.float64, requires_grad=True)
        path = integrate(a, 121)
        expected = _fixture(3.89)["samples"]["pot_x_m"]
        np.testing.assert_allclose(path.detach().numpy(), expected-expected[0], atol=1e-12)
        np.testing.assert_allclose(path[57].detach().item()-path[56].detach().item(),
                                   -(1.08-3.89/120)/120)
        path[45].backward()
        end = lambda decel: _fixture(decel)["samples"]["pot_x_m"][45]
        self.assertAlmostEqual(a.grad.item(), (end(3.89001)-end(3.88999))/2e-5, places=7)

    def test_identification_and_blind_forecast(self):
        from asset_lab.slide import evaluate
        trace = _fixture(4.12)
        report = evaluate(trace)
        self.assertAlmostEqual(report["train"]["deceleration_mps2"], 4.12, places=5)
        self.assertLess(report["test"]["sliding"]["rmse_mm"], .001)
        self.assertLess(report["test"]["measured_end_mm"], 0)
        self.assertGreater(report["test"]["no_friction"]["mae_mm"], 500)
        trace["samples"]["pot_x_m"][54:] += np.linspace(0.1, 1., 67)
        altered = evaluate(trace)
        self.assertEqual(altered["train"], report["train"])
        self.assertEqual(altered["prediction_x_m"], report["prediction_x_m"])
        self.assertGreater(altered["test"]["sliding"]["rmse_mm"], 100)
