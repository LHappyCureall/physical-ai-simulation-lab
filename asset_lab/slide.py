"""Fit one differentiable sliding law on the first push and test the reverse push.

Gradients flow through a 1-D PyTorch surrogate. Isaac Sim supplies the data.
The fit uses only sampled positions, the time grid and known velocity kicks.
Effective deceleration absorbs contact, damping, solver and sampling effects.
It cannot identify a material's intrinsic friction coefficient from one pot.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .pepper import KICKS


HZ, FPS = 120, 30
STRIDE = HZ//FPS
CUTOFF = 1.8
TRAIN = round(CUTOFF*FPS)
SECOND = round(KICKS[1][0]*FPS)


def integrate(a, frames):
    """Exact discrete update inside each constant-sign sliding interval.

    Kicks occur before a tick. Each 120 Hz step subtracts a/HZ from speed,
    clamps at rest, and then integrates the resulting signed velocity.
    """
    end = (frames-1)*STRIDE + 1
    changes = [(0, 0.)] + [(round(t*HZ), dv) for t, dv in KICKS if round(t*HZ) < end]
    velocity = a.new_zeros(())
    segments = []
    for (start, dv), (stop, _) in zip(changes, changes[1:] + [(end, 0.)]):
        v = velocity + dv
        steps = torch.arange(1, stop-start+1, dtype=a.dtype, device=a.device)
        segment = v.sign() * torch.relu(v.abs() - steps*(a/HZ))
        segments.append(segment)
        velocity = segment[-1]
    return torch.cat(segments).cumsum(0)[::STRIDE]/HZ


def fit(x):
    """Estimate log deceleration using only the prefix before 1.80 seconds."""
    if len(x) != TRAIN:
        raise ValueError("Fit requires exactly the first 54 positions")
    y = torch.as_tensor(x, dtype=torch.float64, device="cpu")
    log_a = y.new_tensor(3.).log().requires_grad_()
    optimizer = torch.optim.LBFGS([log_a], max_iter=40, tolerance_grad=1e-12,
                                  tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        residual = integrate(log_a.exp(), TRAIN) - (y-y[0])
        loss = residual.square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return log_a.detach().exp()


def evaluate(trace):
    x = np.asarray(trace["samples"]["pot_x_m"], dtype=float)
    t = np.asarray(trace["time"], dtype=float)
    if (trace.get("asset", "pepper") != "pepper" or trace.get("fps", FPS) != FPS
            or trace.get("physics_hz", HZ) != HZ or x.shape != (4*FPS+1,)
            or t.shape != x.shape or not np.isfinite(x).all()
            or not np.allclose(t, np.arange(len(x))/FPS, rtol=0., atol=1e-9)):
        raise ValueError("Expected a 4 second pepper trace sampled at 30 Hz")
    a = fit(x[:TRAIN])
    predicted = x[0] + integrate(a, len(x)).numpy()
    if predicted[SECOND-1] != predicted[SECOND-2]:
        raise ValueError("Expected predicted rest before the reverse kick")

    # No measured state enters either forecast. Subtract each series' own
    # final pre-kick position for scoring relative travel only.
    truth = x[SECOND:] - x[SECOND-1]
    slide = predicted[SECOND:] - predicted[SECOND-1]
    ticks = np.arange(0, len(slide)*STRIDE, STRIDE) + 1
    free = KICKS[1][1]*ticks/HZ  # identical rest and kick, then zero friction

    def scores(path):
        return dict(end_mm=float(1000*path[-1]), mae_mm=float(1000*abs(path-truth).mean()),
                    rmse_mm=float(1000*np.sqrt(np.mean((path-truth)**2))))

    return dict(
        method="PyTorch log-deceleration fit, semi-implicit sliding with clamp at rest",
        caveat="One pot and two kicks. Gradients are through the surrogate only.",
        kick_s_dv_mps=[list(k) for k in KICKS], physics_hz=HZ, fps=FPS,
        train=dict(before_s=CUTOFF, frames=TRAIN, deceleration_mps2=float(a),
                   x_mae_mm=float(1000*abs(predicted[:TRAIN]-x[:TRAIN]).mean())),
        test=dict(start_s=KICKS[1][0], frames=len(slide), origin_frame=SECOND-1,
                  measured_end_mm=float(1000*truth[-1]), sliding=scores(slide),
                  no_friction=scores(free), stationary=scores(np.zeros_like(slide)),
                  absolute_x_mae_mm=float(1000*abs(predicted[SECOND:]-x[SECOND:]).mean())),
        prediction_x_m=predicted.tolist(),
    )


def _compare(actual, expected):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Unexpected fields in sliding report")
        for k in actual:
            _compare(actual[k], expected[k])
    elif isinstance(actual, (float, list)):
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-7, equal_nan=False)
    elif actual != expected:
        raise ValueError(f"Mismatch in sliding report for {actual!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", type=Path, help="Defaults to sliding.json beside the trace")
    parser.add_argument("--check", action="store_true", help="Recompute and check the existing report")
    args = parser.parse_args()
    out = args.out or args.trace.with_name("sliding.json")
    if args.trace.resolve() == out.resolve():
        parser.error("Output and trace must be distinct")
    report = evaluate(json.loads(args.trace.read_text(encoding="utf-8")))
    if args.check:
        _compare(report, json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("train", report["train"])
    print("test", report["test"])


if __name__ == "__main__":
    main()
