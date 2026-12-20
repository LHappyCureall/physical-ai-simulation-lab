# V66 · From one-step yaw residuals to multi-contact prediction

[Fit and inference](../fork_lab/rotation.py) · [Training evidence](../reference/fork/rotation/fit.json) · [Independent rollout](../fork_lab/score_rollout.py) · [Controller](FORK_CONTROL.md) · [Results](FORK_RESULTS.md)

## Forecast mechanism

The existing implicit contact solver produces a path of rigid poses. Earlier models correct the coarse dynamics and the expected response to the first contact. V66 adds a small correction for the target's rotation about world Z. This is a tabletop assumption. Roll and pitch remain part of the underlying six-degree-of-freedom forecast.

The 27 inputs come from three signed quantities multiplied by nine context features. The signed quantities are projected yaw change, lateral contact lever and transverse target motion. Context captures a bias, the magnitude of turning and leverage, target travel, neighbor drift, estimated friction and mass, paddle speed and the previous hand impulse. Changing the sign of all three signed inputs reverses the learned correction.

The target for fitting is the wrapped difference between measured settled yaw and the earlier model's forecast of that executed stroke. The fit uses 12 rounds of iteratively reweighted least squares with a 0.09 radian robust threshold and ridge penalty 20. Corrections are limited to ±0.14 radian per increment and ±0.24 radian cumulatively. Each cumulative correction left-multiplies the nominal quaternion by a world-axis rotation. It leaves centers and neighbors unchanged. For a multi-step forecast, the material estimate and last measured impulse remain frozen. All future pose features come from the simulated path.

## Historical fit

V56, V60 and V64 full-policy executions provide the one-step examples. The probe supplies context. The split reserves whole layouts, using the first 46 of 54 cases per V56 family and 22 of 27 per V60 and V64 family for fitting. V68 test layouts have no role in fitting.

| Mean absolute yaw error | Strokes | Before | After |
|---|---:|---:|---:|
| Training | 729 | 5.614° | 5.510° |
| Historical holdout | 166 | 5.626° | 5.644° |

The reduction on fitting data did not carry over to historical holdout. V66 therefore remains an experimental component of the challenger. The physical `norotation` arm tests its effect on the whole controller.

## Four new shapes and 108 test layouts

![Open-loop forecast measured over the executed action sequences](../reference/fork/rollout.png)

| Horizon after the starting observation | Windows | Mean absolute yaw before | With correction |
|---|---:|---:|---:|
| One stroke | 317 | 5.44° | 5.40° |
| Two | 210 | 8.11° | 8.23° |
| Three | 118 | 10.77° | 11.11° |
| Four | 47 | 13.40° | 14.20° |

The correction **increased four-step error by 0.80°**. The paired 95% interval for the increase was 0.36° to 1.24°. A slight reduction after one stroke did not persist. This limits the case for accumulating a one-step residual across contacts. The [full rollout records](../reference/fork/rollout.json) also include the same 47 four-step windows at each intermediate horizon, the repeated-contact subset and full rotational distance.

These are predictions for the real command sequence conditioned on its first observation. Of 317 windows, 14 share two commands with the plan originally selected by MPC. None share a three- or four-command prefix. The four-step rows are an open-loop replay of future actions chosen through feedback. They do not claim that the arm committed to a four-stroke plan online.

Among the 41 four-stroke windows with contact on multiple strokes, yaw error rose from 12.01° to 12.83°. The increase was 0.82° (95% interval 0.35° to 1.29°). Across all 47 four-stroke windows the full three-dimensional orientation error rose from 16.90° to 17.70°. This regression also appears in the fixed four-stroke cohort at the first step, where yaw error increased from 6.01° to 6.09°.

## What the new rollout tests

At each post-probe decision the audit initializes from the saved RGB-D pose. It drives the nominal hypothesis with the entire remaining sequence of **commands that the robot actually issued**. No subsequent camera correction enters this replay. The original controller did receive later camera updates when choosing those commands. The experiment measures conditional dynamics accuracy for known actions. It cannot measure whether the initial policy could have selected the full sequence in advance.

Before comparing with physical readback, each forecast must reproduce the stored plan over the shared command prefix. We then compare absolute wrapped yaw and the SO(3) geodesic angle against the measured target quaternion. A repeated-contact window requires object contact on at least two different strokes. Four-step windows start at the second push and only exist on trajectories that reached the fifth push. They provide a fixed group for measuring accumulation. Bootstrap samples keep all windows from one layout together.

Recompute the fit with `python -m fork_lab.rotation` and the independent test with `python -m fork_lab.score_rollout reference/fork`. See the [reproduction guide](FORK_REPRODUCE.md).
