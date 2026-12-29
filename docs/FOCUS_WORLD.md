# V132 · Can the model recognize its largest rotation errors?

[Physical tests](FOCUS_RESULTS.md) · [V131 model and training](FOCUS_TRAINING.md) · [Open-loop forecasts](../reference/focus/rollout.json) · [Uncertainty scores](../reference/focus/uncertainty.json) · [V127 study](DESCENT_WORLD.md)

**V131 expected 7.81 large errors across 42 four-step forecasts. Eight occurred.** V127 expected 3.63 on the same commands and missed by more than 30° on the same eight layouts. The V131 mean orientation error was **16.51°** with a 95% interval of **12.31° to 21.00°**. This misses the 10° target.

![Angular error, expected and observed large errors, V131 radii and refreshed forecasts](../reference/focus/tail.png)

## One to four pushes ahead

Both predictors replay the commands issued by the V132 controller. Each count compares observed errors with the sum of the probabilities the same predictor assigned to its own errors.

| Steps | Windows / layouts | V127 mean | V131 mean [95% interval] | V131 P95 | V127 observed / expected | V131 observed / expected |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 306 / 108 | 6.55° | 6.49° [5.67, 7.37] | 21.30° | 9 / 4.87 | 8 / 7.33 |
| 2 | 198 / 93 | 9.82° | 9.79° [8.24, 11.47] | 33.39° | 14 / 9.32 | 14 / 14.09 |
| 3 | 105 / 63 | 11.95° | 11.80° [9.26, 14.50] | 42.59° | 12 / 8.63 | 13 / 9.32 |
| 4 | 42 / 42 | 16.28° | 16.51° [12.31, 21.00] | 50.95° | 8 / 3.63 | 8 / 7.81 |

At four steps, the median was 9.07° and 23 of 42 forecasts were within 10°. A few much larger errors pulled the mean above target. The paired reduction from V127 was −0.22° [−0.90, +0.43]. Among the 41 sequences with contact during at least two pushes, the mean went from 16.47° to 16.70°. On a separate set of 35 sequences issued by V128, the means were 17.05° and 17.03°.

| Scene | Complete sequences | V127 mean | V131 mean | Under 10° | V131 observed / expected over 30° |
|---|---:|---:|---:|---:|---:|
| Low | 18 | 18.79° | 18.57° | 9 | 4 / 3.51 |
| High | 9 | 20.36° | 21.04° | 3 | 3 / 2.14 |
| West | 6 | 5.76° | 6.76° | 6 | 0 / 0.72 |
| East | 9 | 14.21° | 14.34° | 5 | 1 / 1.44 |

## Where risk is still underestimated

| Steps | Brier, V127 → V131 | Log loss, V127 → V131 | Calibration error, V127 → V131 |
|---:|---:|---:|---:|
| 1 | 0.0269 → 0.0240 | 0.1048 → 0.0959 | 1.77% → 1.85% |
| 2 | 0.0599 → 0.0565 | 0.2123 → 0.2006 | 3.80% → 2.48% |
| 3 | 0.0921 → 0.0928 | 0.3075 → 0.3156 | 3.63% → 5.58% |
| 4 | 0.1591 → 0.1350 | 0.5076 → 0.4170 | 11.13% → 7.03% |

Lower values are better. The [audit](../focus_lab/tail_audit.py) uses squared probability error, binary log loss in nats and the weighted absolute calibration gap across fixed probability bins. The table scores each model against its own errors. The audit also scores both forecasts against the same V131 labels, which matters when a correction moves an error across 30°. At four steps all labels agree. The 95% intervals for reductions in Brier [−0.0133, +0.0647] and log loss [−0.0360, +0.2377] both include zero.

Three-step risk still falls short by 3.68 events. At four steps, a close total hides some local misses. Twelve cases received probabilities from 20% up to 40%. Five large errors occurred against 3.43 expected. In Low 008, V131 assigned 13.46% risk to an error that reached 51.64°. This was the only four-step error outside the nominal 90% radius. The adaptive radius averaged 61.23° and covered 41 of 42 cases. A constant 55.30° radius from the historical V128 calibration covered all 42.

## What changes when the observation is refreshed?

The comparison keeps the same 42 measured final poses and replays the remaining commands after each new observation.

| RGB-D starting point | Pushes left | V131 mean | Under 10° | Above 30° | Reduction from original forecast [95% interval] |
|---|---:|---:|---:|---:|---:|
| Before push 2 | 4 | 16.51° | 23 | 8 | — |
| Before push 3 | 3 | 8.61° | 29 | 2 | 7.90° [4.46, 11.69] |
| Before push 4 | 2 | 8.39° | 30 | 3 | 8.12° [3.48, 13.03] |
| Before push 5 | 1 | 3.18° | 39 | 0 | 13.32° [8.93, 17.91] |

Restarting after push 2 gave the largest early reduction. This control combines a shorter horizon with a fresh pose and additional motion history. The separate physical `noview` control in the [controller evaluation](FOCUS_RESULTS.md) tests whether requesting another camera view changes execution.

## What influenced the planner?

The planner evaluates first-command risk on each verified contact. It can use that forecast to adjust price and to flag greater uncertainty for the next decision. Across 307 V132 searches, the [replay](../focus_lab/tail_replay.py) preserved all other costs, geometry checks and hard vetoes on 1,136 candidates. Substituting V127 angular prices changed **zero** preflight proposals. Among the 306 issued post-probe commands, V131 raised four caution flags and cleared six relative to V127. The flag activates at a radius of 20° or an event probability of 15%. Later searches could then follow a different path. The fixed candidate sets cannot establish the resulting effect on success.

The following controls remove individual terms at inference and use the same 42 endpoints. The four-step direct correction already has zero fitted weight.

| Control | Four-step mean | Expected large errors | Log loss on V131 events |
|---|---:|---:|---:|
| V131 | 16.51° | 7.81 | 0.4170 |
| Remove the V131 recurrent connection | 16.46° | 8.53 | 0.4218 |
| Restore event intercepts from before V128 calibration | 16.51° | 3.41 | 0.4810 |
| Remove accumulated increments | 16.36° | 7.81 | 0.4170 |
| Remove the contact lever term | 16.46° | 7.81 | 0.4170 |

The historical intercept update explains most of the change in total risk. Neither yaw correction term shows a clear four-step gain. A useful next experiment is to test an observation request triggered by the predicted risk before committing to a long continuation. The comparison would need the same layouts, planning budget and stopping rules.

## What each forecast can see

Each of the 108 primary layouts has a shared first probe. The [open-loop replay](../focus_lab/tail_rollout.py) starts just before an issued push from 2 through 5. It gives both angular models the same current RGB-D estimate, previous observations, completed impulses, estimated material properties, reconstructed geometry and subsequent issued commands. The guide is recomputed by the same physical verifier. No later observation enters that forecast.

The angular error is the shortest rotation in SO(3) between the predicted and measured target poses. A large turn can be predicted correctly. The event is **a forecast error above 30°**. A canceled approach without a push contributes to physical safety scores only. A withdrawal followed by a replacement belongs to the push that ultimately executes.

For each horizon, the analysis averages eligible endpoints. The 95% intervals come from 5,000 bootstrap resamples of whole layouts within scene families. Overlapping forecasts from the same layout stay together. Only trajectories reaching push 5 contribute to the four-step result. A later start answers a different question because it shortens the horizon and provides a newer pose and motion history.

The recorded online probability and radius matched the replay on all 833 issued post-probe commands, including 299 V128 and 306 V132 commands in the main comparison and 228 commands across the seven ablation arms. The ablation arms each supplied only two to five complete sequences, so the primary matched forecasts provide a larger sample for comparing angular models.

## Reproduce

Use [the repository setup](../CONTRIBUTING.md) and the published V132 physical recordings, models and score tables. These commands reconstruct the predictions and compare them with the published files. The final command can also regenerate the chart by adding `--figure path/to/chart.png`.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_focus_tail*.py'
python -B -m focus_lab.tail_rollout reference/focus
python -B -m focus_lab.tail_audit --root reference/focus
```
