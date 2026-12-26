# V95 · How much should Franka trust a rotation forecast?

[Motion model](../lateral_lab/spin.py) · [Training](../lateral_lab/spin_fit.py) · [Forecast replay](../lateral_lab/score_rollout.py) · [Uncertainty audit](../lateral_lab/spin_audit.py) · [Franka results](LATERAL_RESULTS.md)

On the [V92 layouts](RELAY_RESULTS.md), four-step orientation error had a median of 7.53° but a mean of 16.10°. The largest two errors both exceeded 69°. V95 asks two separate questions. How large could the error be on this candidate? How likely is an error above 30°?

The [V96 planner](../lateral_lab/planner.py) uses both signals when it compares multiple feasible queues on pushes three through five. For each queue it measures the maximum predicted angular radius $R$ in degrees, reduces the rotation cost by a factor $1/(1+(R/20)^2)$, and adds a penalty proportional to the first-step probability of exceeding 30°. The cap on the complete rotation term is 1 mm in either direction. A high radius reduces trust in the rotation correction. A physically infeasible candidate remains excluded regardless of the forecast.

## Learning from executed commands

The [window builder](../lateral_lab/spin_windows.py) starts from the archived [V90 windows](../reference/relay/world/windows.json) and reconstructs V92 trajectories from the issued commands, verified contact model and measured states. Each row starts after a push with a new RGB-D pose. The motion model receives an initial pose, inferred material properties, previous paddle impulse, target tiles and proposed strokes. Its later predictions use the reconstructed nominal path without additional camera observations. Measured future states provide labels. We use the geodesic angle between full 3D orientations, with either quaternion sign permitted. One step means one stroke, irrespective of stroke duration.

| Division | Layouts | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|---:|
| Fit | 814 | 2,301 | 1,487 | 785 | 296 |
| Tune | 153 | 426 | 273 | 146 | 58 |
| Calibrate | 94 | 260 | 166 | 88 | 36 |

All windows from a layout stay together. For V56 through V84 we retain V90's historical fit and tuning assignments. For V88 and V92 the first 15 layout IDs per family contribute to fitting and the rest to calibration. The counts exclude trials without a post-probe action. V96 uses separate layouts and target shapes. The training script checks the historical window digest and the per-recording hashes for all 108 V92 trials.

## The selected angular correction

The frozen [V90 GRU](RELAY_WORLD.md) predicts a planar heading correction above its contact solver and preserves its learned angular impulse balance. V95 leaves its positions, neighbor states and momentum predictions unchanged. It revises the target heading and scores uncertainty using 11 signed features and 16 context features. These describe the stroke direction and speed, lever arm, prior spin, approach relative to neighbors, contact geometry, material estimates and cumulative turn. A fixed layer of 96 random projections at seed 95048 uses paired lateral reflections. Antisymmetric responses can change signed yaw. Symmetric responses estimate error size and extreme-event risk.

We first fitted robust yaw residuals using 12 iteratively reweighted ridge solves, with three weights for the errors above 30° and five candidate gains. Tuning preferred zero additional correction among those candidates. We then compared a second family of 16 simpler settings that scale cumulative turn and damp the prior yaw correction. The [training record](../reference/lateral/world/fit.json) lists all 31 evaluations. Every horizon has equal weight in the selection criterion. For each horizon we add mean error, 0.8 times mean excess above 30° and 0.05 times the 95th percentile.

The selected correction in radians is

$$
\Delta\psi=0.05\,\mathrm{clip}(\psi_{90}-\psi_{0},-1.5,1.5)
             -0.25\,\mathrm{clip}(\delta_{90},-0.6,0.6).
$$

The first difference wraps to the principal angle. Here $\delta_{90}$ is V90's heading correction relative to the guide. The update is clipped to ±20°. The selected four-step mean dropped from 13.54° to 13.21° on tuning layouts but increased from 8.27° to 9.28° on fit layouts. Those panels informed development. We also inspected aggregate calibration diagnostics during development, so only the fresh V96 trial panel tests generalization.

## Two uncertainty estimates

1. A regularized Bernoulli model estimates the probability that the corrected SO(3) error exceeds 30°. Training uses observed event frequencies without class balancing. The independent comparison uses the historical fit frequency for each horizon as its constant predictor. Lower Brier score means lower squared probability error.
2. A ridge head predicts a scale from the logarithm of one plus the angular error in degrees. For each horizon, we divide errors by the fitted scale and take the maximum over overlapping windows from the same calibration layout. For $n$ available layouts the multiplier is the order statistic of rank $\lceil 0.9(n+1)\rceil$. The final angular radius is capped at 180°. A control radius follows the same procedure with all scales set to one.

The calibration set contributed 94, 78, 52 and 36 layouts at successive horizons. Long horizons select for trials that ran longer. Each layout also supplies fewer overlapping windows as the horizon increases. Consequently a longer horizon can have a smaller radius. The 90% target applies separately at each horizon. New shapes, a different policy and the use of historical diagnostics make observed coverage on the new data especially important.

| Historical calibration | V90 mean | V95 mean | V95 P95 | Mean radius | Window coverage | Errors >30° |
|---|---:|---:|---:|---:|---:|---:|
| One step | 6.32° | 6.25° | 23.84° | 19.91° | 96.5% | 10/260 |
| Two steps | 8.68° | 8.75° | 31.04° | 33.05° | 95.2% | 9/166 |
| Three steps | 10.46° | 10.51° | 34.44° | 42.64° | 94.3% | 7/88 |
| Four steps | 11.09° | 11.04° | 35.78° | 23.17° | 94.4% | 2/36 |

## Independent V96 test

**The four-step forecast missed both targets.** Mean angular error reached 12.57° against a goal below 10°. The nominal 90% radius covered 27 of 37 four-step outcomes, or 73.0% (95% interval 58.3%–86.8%). The mean improvement over the prior on the same trajectories was 0.07° (−0.53° to +0.67°). At two steps the new correction increased mean error by 0.21° (+0.02° to +0.40°).

![Measured angular error, predicted uncertainty and event frequency on the independent V96 layouts](../reference/lateral/uncertainty.png)

[Window forecasts](../reference/lateral/rollout.json) · [Calibration checks, per-layout errors and ablations](../reference/lateral/uncertainty.json)

We reconstructed forecasts from each recorded RGB-D starting pose using the actual issued command suffix. V90 and V95 see identical inputs. The benchmark measures open-loop prediction given these commands. Franka replans after each push, so later commands can differ from the ones considered online. Of 299 first-step windows, 190 recorded uncertainty scores during planning. Independent replay recovered all 190 within 4.3 × 10⁻¹⁴ degrees and 4.2 × 10⁻¹⁷ probability.

| Strokes | Windows | V90 mean | V95 mean (95% interval) | V95 P95 | Mean radius | Layouts covered | Fixed radius and coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 299 | 6.65° | 6.70° (6.01–7.44) | 21.27° | 20.41° | 97/107 | 30.10° · 100/107 |
| 2 | 192 | 9.38° | 9.59° (8.26–10.99) | 29.00° | 34.63° | 92/97 | 35.01° · 92/97 |
| 3 | 95 | 11.66° | 11.66° (9.32–14.45) | 30.22° | 45.69° | 57/58 | 35.59° · 56/58 |
| 4 | 37 | 12.64° | 12.57° (8.66–16.65) | 36.27° | 24.30° | 27/37 | 24.65° · 30/37 |

Coverage requires **every** window of the given length on a layout to fall inside its radius. Intervals use 5,000 bootstrap draws of whole layouts within each family. The short windows overlap and come from more trials. Only 37 of the 108 trials supplied all four post-probe actions. Of those, 21 finished below 10° of angular error. Among 34 four-step windows with contact on at least two strokes, mean error was 11.26° against 11.30° for V90.

| Four-step family | Below 10° | Mean |
|---|---:|---:|
| Low | 4/8 | 13.39° |
| High | 4/5 | 8.03° |
| West | 4/12 | 17.61° |
| East | 9/12 | 8.88° |

### Can the controller identify the largest mistakes?

| Strokes | V90 errors >30° | V95 errors >30° | Sum of V95 probabilities | V95 Brier | Constant Brier |
|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 8 | 6.58 | 0.02497 | 0.02631 |
| 2 | 8 | 9 | 5.83 | 0.04353 | 0.04498 |
| 3 | 4 | 6 | 3.97 | 0.05774 | 0.05951 |
| 4 | 5 | 5 | 2.28 | 0.11724 | 0.12144 |

At four steps all five errors above 30° persisted after the correction and fell outside the predicted radii. The Brier improvement of 0.0042 had a 95% interval of −0.0004 to +0.0100. [West 010](../reference/lateral/paired/west/full-010.json) had the largest error at 50.86° with a radius of 27.20° and predicted extreme-event probability of 8.1%. [East 005](../reference/lateral/paired/east/full-005.json) had the highest predicted probability at 13.4% and an actual error of only 0.66°. These outcomes support keeping the uncertainty penalty small. Before increasing its weight, test on an additional unseen panel with more complete four-stroke trajectories and evaluate coverage by contact pattern.

### What happened after pushing a neighbor?

Four of the five largest errors followed a second push aimed at a neighbor. V95 assigned those eight neighbor-first forecasts a combined expectation of only 0.47 extreme events. The [audit](../reference/lateral/uncertainty.json) lists the contributing layouts under `exploratory`.

| Second push aimed at | Mean error | Inside radius | Errors >30° | Sum of probabilities |
|---|---:|---:|---:|---:|
| Target | 9.25° | 24/29 | 1/29 | 1.81 |
| Neighbor | 24.60° | 3/8 | 4/8 | 0.47 |

We noticed this split after reviewing the errors. The controller chose its actions, and the groups were small. All seven trials that used a V94 side proposal also aimed at the target on push two. None of the seven exceeded 30°. These overlaps make it hard to separate the effect of the second push from the layout and the later action choices. A useful next test would restart the same post-probe state with both a target push and a neighbor push where both are feasible.

## Reproduce

Use the repository's CPU PyTorch environment and [native verifier](../CONTRIBUTING.md). These commands check stored outputs. The last command below writes a local copy of the figure.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m lateral_lab.spin_windows
python -m lateral_lab.spin_fit
python -m unittest discover -s tests -p 'test_lateral_spin*.py'
python -m lateral_lab.spin_audit --figure runs/uncertainty.png
```

For a fresh run with archives through V92, pass `--publish` once to the window builder and training script. Then [capture and score V96](LATERAL_CONTROL.md#reproduction), including the open-loop forecast replay. Run `python -m lateral_lab.spin_audit --publish --figure reference/lateral/uncertainty.png` to write the independent report and figure. The [tests](../tests/test_lateral_spin.py) check that a shorter issued prefix gives the same uncertainty as an otherwise identical longer queue, that causal padding matches training, and that a sign-flipped quaternion has the same error.
