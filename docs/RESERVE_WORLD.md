# V115 · Learning the direction of spin after contact

[Controller results](RESERVE_RESULTS.md) · [Films](RESERVE_VIDEO.md) · [Angular predictions](../reference/reserve/rollout.json) · [Independent audit](../reference/reserve/uncertainty.json)

A tool moving forward can turn the same object clockwise or counterclockwise. A small change in where it touches the rim can reverse the torque. A single averaged trajectory can then predict almost no rotation even though both possible rotations are large. V115 keeps three trajectories through the scoring step so that their disagreement can also inform the warning sent to Franka.

## What the model sees

The [predictor](../reserve_lab/spin.py) starts from the frozen [V111 observer](RESCUE_WORLD.md). Each completed stroke contributes the RGB-D poses before and after the push, the issued command and the total pusher impulse. For each proposed command queue the model combines this history with the inferred geometry, estimated contact properties and the rigid-body forecast. It accumulates evidence in time order. The warning on the first command is independent of commands later in the queue.

Each mode predicts nine samples of the target's vertical angular momentum at 25 ms intervals, centered at maximum angular speed. The physics records provide training labels and evaluation measurements. At prediction time the model works in **time relative to peak speed**, without the measured event clock. Alignment at peak speed tests the shape of the curve. First contact timing is scored separately.

1. **Resolve the sign.** The three labels are negative, unresolved and positive. The middle label covers magnitudes up to 0.02 mN·m·s at peak angular speed. One classifier estimates the probability of a resolved peak. A second estimates its conditional probability of being positive. The two directional experts share coefficients under sign reversal. Reflecting the signed features swaps their probabilities and negates the corresponding trajectories.
2. **Combine the trajectories.** The probability-weighted mean supplies the target profile. The forecaster combines a yaw residual at the endpoint, accumulated per-stroke residuals and the integral of the profile divided by the inferred vertical inertia. It adjusts the complementary angular impulse so target plus remainder still equals the parent model’s external impulse. This identity checks internal balance. Accuracy requires a separate comparison with the measured increments.
3. **Warn the controller.** A regression model estimates the scale of orientation error. A second classifier estimates the chance of an error over 30°. Both see the spread between modes. Each horizon gets a separate scale multiplier for its nominal 90% radius, calibrated on the largest normalized error within each layout. The planner uses the forecast of the chosen stroke even when it skips angular fees during ranking.

The correction changes only target yaw. We measure the shortest quaternion angle to the recorded target, so out-of-plane tilt still contributes to the reported SO(3) error.

## Which trajectories are replayed?

The [archive](../reference/reserve/world/windows.json) keeps all windows from a layout together. Each window begins after the opening probe or a later completed stroke. A window of length four contributes four endpoint labels.

| Use in V115 | Source | Layouts | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---:|---:|---:|---:|---:|
| Fit experts and warning heads | V56–V96 | 1,168 | 3,286 | 2,118 | 1,114 | 427 |
| Tune gates, gains and warning probabilities | V100, V104, V108 | 318 | 872 | 554 | 282 | 101 |
| Calibrate angular radii | V112 | 108 | 282 | 174 | 83 | 29 |

V111 had already used some of these historical layouts. The independent comparison comes from V116.

The [training run](../reference/reserve/world/fit.json) contains 6,945 distinct endpoint labels. V111 missed by over 30° on 195 of them, including 25 over 60°. The experts and mode classifiers see three copies above 30° and five above 60°, for **7,385 effective samples**. For the conditional sign classifier each resolved sample also contributes its mirror with the opposite label. The warning heads fit the original event frequencies. The [uniform control](../reference/reserve/world/uniform.json) uses each label once and independently tunes the same architecture on the same historical splits.

On the V112 calibration data, mean four-step error moved from 12.70° to 12.24°. The 95th percentile increased from 41.43° to 42.37° and two out of 29 errors remained above 30°. This illustrates why the independent tests track the tail as well as the mean.

## What happened on new layouts?

The independent comparison includes every issued post-probe command in the 108 V116 trajectories. Both angular models receive the same observed start and the same sequence of executed commands. Each window rolls forward without additional observations. The future commands come from the recorded closed-loop policy, so this test measures angular prediction conditional on those commands. It cannot tell us whether a different forecast would have caused a different command.

![V111 and V115 orientation error, peak momentum and calibrated warnings](../reference/reserve/uncertainty.png)

| Steps | Windows | V111 mean | V115 mean | 95% interval for reduction | V115 P95 | Errors above 30° in V111 → V115 | Layouts inside V115 radius |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 275 | 5.99° | 5.93° | [−0.11°, +0.26°] | 19.21° | 5 → 4 | 96/108 |
| 2 | 167 | 9.72° | 9.41° | [−0.11°, +0.76°] | 28.08° | 9 → 8 | 86/95 |
| 3 | 72 | 13.72° | 13.51° | [−0.06°, +0.50°] | 49.92° | 7 → 7 | 44/49 |
| 4 | 23 | 15.34° | 14.68° | [−0.70°, +2.41°] | 42.08° | 3 → 2 | 21/23 |

Each confidence interval uses 5,000 paired bootstrap samples of whole layouts. A layout counts as covered only when every eligible window at that horizon fits inside its own radius. The comparisons at all four horizons include zero in their intervals for improvement.

**The four-step stability target remains unmet.** Only 23 layouts used all five pushes. Eleven of those forecasts finished below 10°. The 95% interval for mean error was 8.88°–21.82°. On the 21 complete windows with at least two contact strokes, mean error moved from 15.14° to 14.92°.

The [online checks](../reserve_lab/spin_audit.py) matched all 275 chosen-action warnings to the first step of an independently reconstructed forecast. Of these, 144 were scored during ranking, 114 after the cost gap settled the ranking and 17 with a single feasible finalist. The largest disagreement in radius was below 10⁻⁹ degrees. A separate check compares V112’s recorded warnings against V111, the model actually used on the baseline arm. All 271 baseline warnings matched. On the 21 complete V112 command sequences, four-step error was 19.49° for V111 and 18.53° for V115. These trajectories differ from the 23 V116 sequences above. Comparing 19.49° directly with 14.68° would mix the effect of model changes with differences in the actions and endpoints.

After the third push in [West 001](../reference/reserve/paired/west/full-001.json), RGB-D registration lost a neighbor. Both post-probe forecast windows remain in the evaluation. Their inputs end before that last observation and their labels use measured physical poses. The two-step and one-step errors on the target were 11.36° and 2.28°. See `verification.terminal_missing` for each controller and ablation.

## Where the large errors come from

[West 024](../reference/reserve/paired/west/full-024.json) moved below the 30° cutoff, from 32.01° to 19.55°. The other two large errors exceeded the predicted radii.

| Four-step case | V115 error after each command | Final radius | Predicted chance above 30° | Last peak sign |
|---|---|---:|---:|---|
| [West 016](../reference/reserve/paired/west/full-016.json) | 39.08° → 42.33° → 49.30° → 43.71° | 35.36° | 9.2% | Positive predicted, negative measured |
| [East 005](../reference/reserve/paired/east/full-005.json) | 0.61° → 24.27° → 61.36° → 77.15° | 45.11° | 9.6% | Positive predicted and measured |

West 016 already had a large error after the first forecasted stroke. Reinitializing before push three cut the final error to 1.25°. In East 005 that restart left 83.40° of error. Reinitializing before push four decreased it to 14.93°. Even choosing the best final mode with hindsight would have left 75.55° on the original East 005 forecast. Its failure began earlier in the sequence.

**Warning quality depends on the event being scored.** The V115 model predicted 3.20 four-step errors over 30° and observed two. Its mean 90% radius was 45.17°. Against each model’s own errors the four-step Brier score fell from 0.1171 to 0.1058. Against the **same V115 error labels**, V111 scored 0.0954 and V115 scored 0.1058. Lower is better. The latter comparison shows weaker probability estimates on this small sample.

## Can the model detect a reversal?

![One-step spin direction, profile errors and two measured reversals](../reference/reserve/momentum.png)

V115 predicted the sign of the weighted peak correctly on 214 of 262 resolved one-step strokes. V111 got 213 correct. Of 248 pairs with both signs resolved, 121 reversed. V115 detected 95 reversals, missed 26 and raised 22 false alarms. One-step peak RMSE fell from 0.447 to 0.438 mN·m·s. The plot compares reversals with the smallest and largest one-step orientation errors.

Taking the most probable of the three classes gave 224 correct classifications across all 275 strokes, including 12 of 13 unresolved peaks. Calibration changed the one-step three-class Brier score from 0.2675 to 0.2654. The paired interval for improvement was −0.0030 to +0.0070.

## Which components helped?

![Matched endpoint forecast restarts and fixed-command alternatives](../reference/reserve/refresh.png)

Restarting before pushes two, three, four and five produced mean errors of **14.68°, 10.64°, 4.29° and 3.42°** on the same 23 endpoints. These results combine a shorter forecast with a later RGB-D estimate. Only the first value measures four-step accuracy.

The [fixed-command comparisons](../reserve_lab/spin_timing.py) retain the complete four-command sequence. The no-replay model was independently fitted. All other interventions change inference only. Positive reductions favor V115.

| Alternative | Mean four-step error | 95% interval for reduction with V115 |
|---|---:|---:|
| Uniform training without replay | 14.88° | [−0.67°, +1.36°] |
| Remove completed-stroke history | 14.23° | [−0.855°, −0.002°] |
| Omit the integrated profile correction | 14.50° | [−0.81°, +0.29°] |
| Select only the most probable mode | 15.41° | [−1.32°, +2.76°] |
| Assign equal weights | 14.40° | [−1.88°, +1.35°] |
| Remove gate calibration | 14.67° | [−0.15°, +0.13°] |
| Use measured mode at every step, offline | 15.21° | [−2.29°, +3.51°] |
| Choose lowest error at last step, offline | 12.63° | [−2.84°, −1.47°] |

Replay lowered the mean slightly, with an interval that includes zero. On the 20 windows where the parent stayed within 30°, uniform training did slightly better, 9.67° versus 9.86°. Only three parent errors exceeded 30°. These descriptive subgroups cannot establish a reliable tail benefit. Removing history lowered the point estimate as well. None of the interventions reached 10°, including both diagnostics that use future information.

## Inspect an individual forecast

In the [audit JSON](../reference/reserve/uncertainty.json), each `timing.rows[i].steps[j]` describes a real decision. The first element follows the probe. The `timing.four_steps` records instead start before push two and end at push five.

- `mode_prob`, `mode_peak` and `mode_profile` use the order negative, unresolved, positive. `predicted_mode` is the index of the largest probability. The online forecast uses all three probabilities.
- `mode_error_deg` forces only the final mode, keeping earlier probability mixtures intact. `alternatives.oracle_mode` substitutes the measured mode at every step. `alternatives.oracle_best_last` chooses the lowest final error with hindsight. Both are offline diagnostics.
- `profile_valid` masks the samples actually available in a recorded stroke. A sample outside the stroke repeats the nearest boundary value. `profile_complete` requires all nine times, while `complete` checks only the 100 ms following the peak. The profile plots omit clipped samples.
- `modes.confusion` uses measured classes as rows and most probable classes as columns. The three-class Brier score sums squared probability errors over the classes before averaging over windows. The sign reliability table excludes unresolved peaks.

## Reproduce

Use the CPU PyTorch environment and native verifier in the [contribution guide](../CONTRIBUTING.md). From the repository root, run the following checks.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m reserve_lab.spin_windows
python -m reserve_lab.spin_fit
python -m unittest discover -s tests -p 'test_reserve_spin*.py'
python -m reserve_lab.spin_audit --figure runs/v115-uncertainty.png --refresh-figure runs/v115-refresh.png --momentum-figure runs/v115-momentum.png
```

The commands reconstruct the training archive, both fitted models and the independent comparison. They check against the published records. Add `--publish` only when creating fresh artifacts in empty output locations. Reconstruct the [command forecasts](../reserve_lab/score_rollout.py) before creating a fresh audit.

The [model tests](../tests/test_reserve_spin.py) cover data splits, replay counts, sign reversal, impulse balance and agreement between single and batched forecasts. The [diagnostic tests](../tests/test_reserve_spin_audit.py) check mode boundaries, conditioning on the final mode and isolation of future measurements.
