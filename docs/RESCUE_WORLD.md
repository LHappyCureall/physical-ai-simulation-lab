# V111 · Estimating spin from RGB-D feedback

[Online model](../rescue_lab/spin.py) · [Training](../rescue_lab/spin_fit.py) · [V112 results](RESCUE_RESULTS.md) · [Franka films](RESCUE_VIDEO.md)

In [V108](ANCHOR_WORLD.md), all four extreme rotation errors came from trajectories where the cost gap settled the choice of the second push. That shortcut preserved the winner but also suppressed a signal that could have triggered more search on the next push. V111 estimates angular momentum from completed actions. The [V112 controller](../rescue_lab/planner.py) checks angular risk for every chosen post-probe command, even when angular cost cannot alter the ranking.

## What the model can see

The controller records a short history of each completed stroke. It includes the RGB-D poses before and after that stroke, the issued command and the measured tool impulse. The model also sees estimated mass, friction, scanned geometry and the candidate commands. A four-step forecast starts just after the opening probe and predicts pushes two through five. It receives no later observations. The shorter tests can use additional completed strokes.

**Reconstructing the last stroke.** A ridge regression estimates the target's signed vertical angular momentum at the instant of maximum angular speed. Its inputs combine observed changes in heading, lateral slip, the command's lever arm, measured impulse and travel of all three bodies. The model keeps the latest estimate alongside a weighted history. Each older stroke receives half the weight of its successor. When evaluating future commands the model multiplies this context by 0.75 for each step beyond the first.

**Predicting the next stroke.** A second regression predicts nine momentum values from 100 ms before peak angular speed to 100 ms after it, spaced 25 ms apart. It uses the estimated history and the frozen V106 motion and contact forecasts. Interactions between the signed state and contact probabilities help distinguish similar approaches with opposite rotation. The profile is linear between samples. Integrating it by the trapezoidal rule and dividing by the estimated inertia gives a signed turn estimate for that interval.

**Relating momentum to the final pose.** For the intervals ending 25, 50 and 100 ms after peak speed, the model computes the change in target momentum from the fitted profile. It preserves the V106 estimate of total external angular impulse and assigns the difference to other spin and orbital motion. This enforces balance algebraically. We check each component against the measured motion separately.

A robust regression predicts the incremental yaw error from the profile and the command history. The model accumulates those increments over the forecast. A second correction compares integrated motion around the peak with the V106 turn over the entire stroke. The fitted gains can be negative because the two time intervals differ. The total correction is bounded to ±0.75 radians. V106 still supplies the target translation, neighbor poses and the contact timing predictions.

This is a stroke-level observer. The model never receives simulator velocities, exact inertia or future peak time as inference inputs. The [label builder](../rescue_lab/spin_windows.py) uses them to construct supervised targets from 240 Hz logs. It evaluates the vertical component of $R I R^T \omega$ at six-tick intervals around the maximum-speed tick and clamps samples at the stroke boundaries. Motion before and after the peak is evaluated on that relative clock. The model does not predict the peak's absolute timestamp.

## Training and calibration

The [archive](../reference/rescue/world/windows.json) records checksums for 2,980 historical JSON and NPZ files. All windows from a given layout stay in one partition. Only trajectories with a command after the opening probe contribute windows. The V112 exploration, gate, paired and ablation trials are excluded from every training and calibration stage.

| Partition | Layouts | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|---:|
| Fit | 814 | 2,301 | 1,487 | 785 | 296 |
| Tune through V104 | 567 | 1,575 | 1,008 | 523 | 201 |
| Calibrate on V108 | 105 | 282 | 177 | 88 | 31 |

The [training record](../reference/rescue/world/fit.json) includes all 150 gain combinations per horizon. The tuning objective adds mean SO(3) error, 0.8 times mean excess above 30° and 0.05 times P95. Every horizon selected a zero gain for a third, direct endpoint correction.

| Steps | Increment gain | Integral gain | V106 objective | V111 objective |
|---:|---:|---:|---:|---:|
| 1 | 0.25 | 0 | 7.069° | 7.063° |
| 2 | 0.50 | 0 | 9.985° | 9.983° |
| 3 | 0.50 | −0.10 | 13.051° | 13.017° |
| 4 | 0.50 | −0.25 | 16.302° | 16.181° |

The extreme-error classifier predicts the probability that the final orientation error exceeds 30°. Its inputs include the current, largest and accumulated risk indicators along the predicted trajectory. The tuning partition sets a separate slope and intercept for the log odds at each horizon. For a nominal 90% angular radius, a second model predicts error scale. Each V108 layout contributes its largest error-to-scale ratio at that horizon to the split conformal order statistic.

On V108 the observer reconstructed past peak momentum with RMSE 0.430 mN·m·s against 0.717 for a zero estimate. The four-step mean angular error fell from 16.63° to 16.56°, while P95 rose from 75.56° to 76.13°. These are calibration results.

## Independent V112 evaluation

![Momentum estimates, angular drift and extreme rotation risk](../reference/rescue/uncertainty.png)

[All issued forecasts](../reference/rescue/rollout.json) · [Angular audit and matched comparisons](../reference/rescue/uncertainty.json)

Both models receive the same initial observed pose and sequence of issued commands. The later commands can differ from the initial plan because Franka replans before each push. Errors are full SO(3) angular distances to the target's measured resting orientation. The 95% intervals use 5,000 paired bootstrap draws of whole layouts within each family.

**The four-step mean was 12.70°.** It fell by 0.21° relative to V106 on the same commands, with a 95% interval for the reduction from −0.42° to +0.86°. All 29 complete trajectories involved target-neighbor contact on at least two strokes. Only 19 finished below 10°. The median was 7.72°, but two errors over 30° accounted for 36% of the total.

The [stability test](../recovery_lab/score_protocol.py) requires at least 30 windows and an upper 95% confidence bound below 10°. Both conditions failed. The four-step mean's interval was 7.49° to 19.52°. Low, High, West and East contributed 2, 8, 9 and 10 windows respectively.

| Steps | Windows / layouts | V106 mean | V111 mean | V111 P95 | Mean reduction, 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 282 / 108 | 5.91° | 5.92° | 19.00° | −0.01° [−0.04, +0.01] |
| 2 | 174 / 91 | 7.89° | 8.04° | 22.04° | −0.16° [−0.30, −0.01] |
| 3 | 83 / 54 | 10.43° | 10.63° | 30.32° | −0.20° [−0.50, +0.09] |
| 4 | 29 / 29 | 12.90° | 12.70° | 41.43° | +0.21° [−0.42, +0.86] |

### Can the model detect a reversal?

![Measured spin directions, profile errors and two contrasting reversals](../reference/rescue/momentum.png)

Over the 282 completed strokes that immediately preceded a forecast, the observer reconstructed peak momentum with RMSE **0.444 mN·m·s** against 0.681 for a zero estimate. The paired reduction interval was 0.179 to 0.297. Predicting the following stroke was harder. V106 and V111 both got 203 of 262 resolved one-step directions right.

We count a reversal only when the measured signed peak changes sign and both magnitudes exceed 0.02 mN·m·s. This left 241 one-step pairs. The model compares the sign of its estimated preceding peak to the sign of its forecast. For later steps both peaks are predicted from the same starting history. The table reports RMSE in mN·m·s. The profile column includes only strokes with all nine samples inside the recorded boundaries.

| Steps | V106 peak | V111 peak | V111 profile / count | Reversals detected | False positives |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.443 | 0.439 | 0.256 / 280 | 80 / 115 | 32 |
| 2 | 0.419 | 0.404 | 0.223 / 173 | 42 / 73 | 15 |
| 3 | 0.368 | 0.351 | 0.198 / 83 | 20 / 36 | 15 |
| 4 | 0.252 | 0.248 | 0.142 / 29 | 11 / 14 | 3 |

The populations differ by horizon. Longer windows require more executed commands and their endpoint strokes can be shorter. At four steps, the target angular impulse RMSE across the three post-peak intervals fell from 0.1507 to 0.1397 mN·m·s, with a paired reduction interval of 0.0010 to 0.0212. The corresponding remaining-motion RMSE was 0.1233 versus 0.1217. The external impulse RMSE stayed at 0.1948 by construction.

The bottom panels show the smallest and largest one-step orientation errors among measured reversals. On East 024, push five ended within 0.09° of the prediction. In the [West 000 recording](../reference/rescue/west-pair.mp4), the second push reversed the measured peak from −0.61 to +0.69 mN·m·s while the forecast remained at −0.91. The angular error reached 31.39° and drift reached 32.87 mm.

### Does the warning reach the arm?

We reconstructed all 282 chosen commands and their histories. The maximum absolute differences from the online forecasts were below 8 × 10⁻¹⁴ degrees for the radius and 3 × 10⁻¹⁶ for the probability. A radius of at least 20° or an estimated probability of at least 15% triggers a warning. On these trials **every warning came from the radius**. All four one-step errors over 30° happened on push two and received a warning. Another 123 warnings accompanied errors no greater than 30°. The radius also covers moderate uncertainty, so the triggers have limited specificity for extreme errors.

| Forecast source | Chosen commands | Warnings | Followed by a larger search budget |
|---|---:|---:|---:|
| Compared angular costs while ranking | 134 | 45 | 30 |
| Cost gap settled the ranking | 134 | 75 | 63 |
| Only one feasible finalist | 14 | 7 | 5 |
| Total | 282 | 127 | 98 |

A warning can request faster visual updates on an eligible current stroke. It adds six slots if a subsequent adaptive search takes place. Some trials end before another search and some pools cannot fill every extra slot. These counts show that angular information reached the policy. They cannot establish a gain in task success.

### Extreme risk and uncertainty

Both Brier columns score the event **V111's error exceeds 30°** on identical windows. Smaller scores are better. A layout counts as covered when every window of that length lies inside the predicted radius.

| Steps | Observed / expected large errors | V106 Brier | V111 Brier | V111 mean radius | Layouts covered |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 / 5.95 | 0.01334 | 0.01362 | 22.16° | 105 / 108 |
| 2 | 4 / 7.87 | 0.02081 | 0.02160 | 34.78° | 90 / 91 |
| 3 | 5 / 5.60 | 0.06151 | 0.06242 | 48.53° | 52 / 54 |
| 4 | 2 / 3.07 | 0.06881 | 0.07037 | 52.22° | 27 / 29 |

V111's Brier score was slightly worse at every horizon. At four steps the estimated reduction was −0.00156 [−0.00660, +0.00300]. V106 covered the same 27 layouts with a mean radius of 39.50°. Both extreme errors fell outside V111's nominal 90% radius.

| Trial | Error | Radius | Risk estimate | Error with a fresh start before push four |
|---|---:|---:|---:|---:|
| [High 013](../reference/rescue/paired/high/full-013.json) | 51.08° | 36.31° | 9.3% | 0.49° |
| [East 005](../reference/rescue/paired/east/full-005.json) | 81.71° | 48.99° | 9.7% | 7.53° |

### How much does the estimated history help?

![Matched endpoints and fixed-command ablations](../reference/rescue/refresh.png)

On the same 29 final poses, restarting before pushes two, three, four and five gave mean errors of **12.70°, 8.55°, 3.90° and 2.55°**. Each restart changes the observed state and the number of remaining steps. Only the first of these tests measures four-step prediction.

We also kept all four steps and disabled one model pathway at a time without retraining the remaining weights. Every paired interval for the change in angular error included zero. Removing the observer alone slightly lowered the point estimate. In contrast, the estimated history improved the risk score relative to the same V111 classifier without that history. The four-step estimate relies on only two positive cases.

| Four-step model | Mean angle | 95% interval for reduction with full V111 | Brier on full V111 errors |
|---|---:|---:|---:|
| V111 | 12.696° | — | 0.07037 |
| Remove completed-stroke history from V111 | 12.693° | [−0.241°, +0.226°] | 0.07400 |
| Zero the estimated past peaks only | 12.600° | [−0.372°, +0.175°] | 0.07347 |
| Omit the final profile integral correction | 12.858° | [−0.487°, +0.807°] | — |
| Omit accumulated residuals from the final sum | 12.874° | [−0.473°, +0.867°] | — |

In the [machine-readable audit](../reference/rescue/uncertainty.json), `timing.rows` contains one-step estimates and `timing.four_steps` contains the four-step endpoints. Each `profile` and `profile_measured` follows `timing.offsets_ms`. Use `profile_valid` to exclude samples that repeat a boundary value, or `profile_complete` to require a complete window. The older `complete` flag checks only the post-peak 100 ms. The `refresh.rows` values follow increasing starting push.

## Reproduce

Use the CPU PyTorch environment and native verifier from the [contribution guide](../CONTRIBUTING.md). Run these checks at the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m rescue_lab.spin_windows
python -m rescue_lab.spin_fit
python -m unittest discover -s tests -p 'test_rescue_spin*.py'
python -m rescue_lab.spin_audit --figure runs/v111-uncertainty.png --refresh-figure runs/v111-refresh.png --momentum-figure runs/v111-momentum.png
```

The commands compare the reconstructed archive, fitted weights and independent audit with the published records. Use fresh output paths for the plots. To build the archive and model in an empty output directory, add `--publish` to the first two modules. After running the V112 evaluation and [forecast replay](../rescue_lab/score_rollout.py), use `python -m rescue_lab.spin_audit --publish --figure reference/rescue/uncertainty.png --refresh-figure reference/rescue/refresh.png --momentum-figure reference/rescue/momentum.png` for a fresh report.

The [model tests](../tests/test_rescue_spin.py) check the observed history, layout partitions, units, reflection symmetry, impulse balance and agreement of short prefixes with longer forecasts. The [audit tests](../tests/test_rescue_spin_timing.py) check peak sampling, winner-only forecasts and removal of individual model inputs.
