# V140 · Did predicting rotation reversals improve long forecasts?

[Franka results](PHASE_RESULTS.md) · [V139 training](PHASE_SPIN.md) · [Matched forecasts](../reference/phase/rollout.json) · [Uncertainty and ablations](../reference/phase/uncertainty.json)

**V139 predicted 59.12 reversals across 271 one-step commands. We measured 62.** The predicted probabilities improved on the historical frequency at this horizon. Four steps ahead the mean orientation error was **16.53°** with a 95% interval of 11.83° to 22.28°. All six errors above 30° occurred in the High scene. The model failed the [10° promotion criterion](../phase_lab/criteria.py).

![Orientation errors, severe errors, momentum reversals and matched endpoint predictions after each new observation](../reference/phase/spin.png)

## Same commands, same geometry

We compare the frozen V135 and V139 models on commands actually issued by V140 in 108 new layouts. Both receive the current RGB-D pose, completed commands and impulses, estimated material properties, reconstructed geometry and the same physical guide. Each open-loop prediction uses the remaining issued commands and receives no further measurements. The endpoint error is the shortest SO(3) angle from the projected target pose to the measured orientation.

| Steps | Windows / layouts | V135 mean | V139 mean [95% interval] | V139 P95 | V135 observed / expected | V139 observed / expected |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 271 / 108 | 6.26° | 6.14° [5.37, 6.96] | 22.03° | 7 / 7.48 | 5 / 5.81 |
| 2 | 163 / 81 | 9.89° | 9.17° [7.60, 10.87] | 26.85° | 9 / 13.60 | 6 / 8.23 |
| 3 | 82 / 50 | 12.36° | 12.23° [9.46, 15.43] | 39.60° | 7 / 7.93 | 7 / 4.61 |
| 4 | 32 / 32 | 17.54° | 16.53° [11.83, 22.28] | 50.10° | 7 / 6.31 | 6 / 3.09 |

Each model forecasts its own probability of exceeding 30° of error. Expected counts sum those probabilities. Each row averages the eligible windows, with 5,000 bootstrap draws of whole layouts within scene families. The two predictions for a layout stay paired along with all of its overlapping windows. The 12 qualification layouts and the separate 12 ablation layouts are excluded from these tables.

All 32 trajectories reaching push five had contact during at least two of the four post-probe pushes. V139's median four-step error was 11.01°. The mean fell by 1.01° relative to V135, with a paired interval of −0.48° to +2.56°. On the 31 complete sequences issued by the V136 comparator, mean error instead rose from 13.53° to 14.03°. The evidence for a general four-step gain remains weak.

| Scene | Sequences | V135 mean | V139 mean | V139 below 10° | V139 observed / expected over 30° |
|---|---:|---:|---:|---:|---:|
| Low | 6 | 4.80° | 5.44° | 6 | 0 / 0.56 |
| High | 15 | 26.66° | 24.38° | 3 | 6 / 2.12 |
| West | 6 | 8.86° | 7.37° | 4 | 0 / 0.29 |
| East | 5 | 15.88° | 17.31° | 1 | 0 / 0.13 |
| All | 32 | 17.54° | 16.53° | 14 | 6 / 3.09 |

## Predicting reversals

A reversal occurs when the vertical component of angular momentum changes sign within the first 100 ms after peak angular speed. Both the peak and an opposite sample must exceed the [measurement threshold](PHASE_SPIN.md) in magnitude. The table compares V139 with the fixed reversal rate at that horizon in V136 development data. Brier scores measure squared probability error. Lower scores are better.

| Steps | Reversals | V139 expected | Brier, historical rate → V139 | 95% interval for Brier reduction | Error on reversal windows, V135 → V139 |
|---:|---:|---:|---:|---:|---:|
| 1 | 62 / 271 | 59.12 | 0.1765 → 0.1589 | [+0.0004, +0.0341] | 6.54° → 6.32° |
| 2 | 35 / 163 | 33.53 | 0.1686 → 0.1600 | [-0.0097, +0.0264] | 9.31° → 7.91° |
| 3 | 19 / 82 | 17.27 | 0.1797 → 0.2015 | [-0.0546, +0.0104] | 9.26° → 9.21° |
| 4 | 8 / 32 | 7.29 | 0.1985 → 0.1849 | [-0.0304, +0.0635] | 25.92° → 24.45° |

For the 62 one-step reversals, forcing V139 to use its no-reversal branch raised angular error from 6.32° to 6.51°. The paired benefit of mixing branches was 0.20° [0.07, 0.34]. Four steps ahead the eight reversal windows averaged 24.45°, versus 13.89° on the other 24. The [audit](../phase_lab/spin_replay.py) also reports a V135 proxy based on the probability mass of conditional momentum profiles that change sign. V135 lacks a dedicated reversal probability.

## When does a newer frame help?

We keep the same 32 final poses after push five and restart the prediction at each observation. The remaining command sequence is identical for both models.

| New prediction before | Remaining pushes | V135 | V139 | V139 below 10° | V139 above 30° | V139 reduction from the initial forecast [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Push 2 | 4 | 17.54° | 16.53° | 14 | 6 | — |
| Push 3 | 3 | 8.02° | 7.84° | 26 | 1 | 8.69° [+3.57, +14.75] |
| Push 4 | 2 | 5.63° | 5.20° | 27 | 0 | 11.33° [+6.29, +17.36] |
| Push 5 | 1 | 2.66° | 2.44° | 32 | 0 | 14.10° [+9.34, +19.92] |

The first refresh improved 22 of 32 V139 forecasts and removed five severe misses. In [High 011](../reference/phase/paired/high/full-011.json) the endpoint error fell from 64.49° to 2.16°. In High 007 it rose from 13.47° to 25.54°. A later prediction has a shorter horizon, a newer pose and more executed history. These changes must be separated from the effect of limiting the update in the new visual filter.

## Testing the filter and the dynamics separately

These inference controls change one term at a time while retaining V135 and the physical guide. The last control omits the explicit blend of guide yaw into the final estimate. The neural network still sees guide features.

| Forecast | One step | Two | Three | Four |
|---|---:|---:|---:|---:|
| V139 | 6.14° | 9.17° | 12.23° | 16.53° |
| Remove the extra V139 visual state | 6.18° | 9.21° | 12.23° | 16.36° |
| Keep the visual state with unrestricted updates | 6.12° | 9.18° | 12.16° | 16.38° |
| Always choose the no-reversal branch | 6.16° | 9.18° | 12.25° | 16.56° |
| Zero the V139 recurrent transition | 6.19° | 9.15° | 12.47° | 16.47° |
| Omit the explicit physical guide correction | 6.23° | 9.69° | 12.45° | 17.58° |

The visual state changed the estimated chance of a severe error on all 271 first steps by more than one part per million. At four steps, bounding the visual update **increased** error by 0.15° [0.03, 0.30] compared with an unrestricted update. Nine four-step forecasts started with an innovation above the fitted cutoff. Their mean rose from 13.35° to 13.91°. A large residual can carry useful motion information. Removing the explicit guide blend raised the full mean by 1.05°, with a wide interval of −0.53° to +2.62°.

## Rare failures and planner decisions

V139 expected 3.09 severe errors in 32 four-step forecasts and incurred six. In High 011 it gave a probability of just 3.08% and a 50.73° radius. The error reached 64.49°. Across all four-step cases the nominal 90% radius averaged 49.44° and covered 30 of 32. A fixed 70.03° development radius covered all 32.

| Steps | Brier score, V135 → V139 | Log loss, V135 → V139 | Calibration gap, V135 → V139 |
|---:|---:|---:|---:|
| 1 | 0.0227 → 0.0181 | 0.0868 → 0.0734 | 1.67% → 1.27% |
| 2 | 0.0382 → 0.0294 | 0.1500 → 0.1099 | 4.35% → 2.54% |
| 3 | 0.0677 → 0.0662 | 0.2407 → 0.2367 | 5.13% → 3.29% |
| 4 | 0.1923 → 0.1639 | 0.5784 → 0.5817 | 15.17% → 13.72% |

The scores use each model's own errors. The calibration gap averages absolute differences between expected and observed rates within fixed bins, weighted by bin size. Scoring both probabilities on the same V139 four-step events gave Brier scores of 0.1681 and 0.1639. The paired reduction interval [−0.0308, +0.0387] includes zero.

The planner priced the first step of each physically feasible candidate. The [replay](../phase_lab/spin_replay.py) checked 986 candidates in 274 V140 searches. In 255 searches more than one option cleared all vetoes. Holding all other fees and constraints fixed, substituting V135 angular costs changed zero proposals. V139 added 19 caution warnings and cleared one, increasing the count from 108 to 126. The warning threshold is a 20° radius or a 15% event probability. Later decisions can respond to warnings. Fixed candidate sets cannot establish the effect on closed-loop success.

The recorded probability and angular radius matched the replay for all 693 issued post-probe commands. The main study contributed 266 V136 commands and 271 V140 commands. The five ablation arms contributed another 156. The V136 comparator and the `nospin` arm use V135. All other arms use V139.

## Reproduce

Use the [project environment](../CONTRIBUTING.md), native contact verifier, published physical scores and frozen checkpoints. These commands compare regenerated data with the published files. Add `--figure path/to/chart.png` to the last command to draw a fresh figure.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_phase_spin*.py'
python -B -m phase_lab.spin_rollout reference/phase
python -B -m phase_lab.spin_audit --root reference/phase
```
