# V127 · Can three hypotheses explain the next four turns?

[Controller](DESCENT_CONTROL.md) · [Evaluation](DESCENT_RESULTS.md) · [Forecast code](../descent_lab/spin.py) · [Training record](../reference/descent/world/fit.json) · [Open-loop scores](../reference/descent/rollout.json) · [Calibration audit](../reference/descent/uncertainty.json)

## What the network predicts

An off-center push can have similar translation and very different rotation depending on which part of a neighbor first makes contact. For each future step, the [recurrent network](../descent_lab/spin.py) assigns probability to three possible errors in the [V123](GUARD_WORLD.md) target heading. The error is the signed difference between the measured and predicted heading wrapped to ±180°. A negative error means that the actual turn was more clockwise than predicted. Each class has its own predicted turn and positive scale.

| Hypothesis | Error relative to V123 | Training endpoints |
|---|---:|---:|
| Negative | Below −5° | 1,935 |
| Central | Within ±5° | 5,615 |
| Positive | Above 5° | 1,953 |

The three classes describe residual heading, so even a large absolute turn may fall in the central class. The network sees the estimated material response, the completed RGB-D and impulse history, V123 predictions, predicted angular momentum profiles and geometric contact features. A 48-unit recurrent state propagates across the proposed commands. The forecasts are causal. Extending a command sequence leaves the earlier predictions unchanged.

The point estimate combines the central expert, a probability-weighted mean of the three residuals clipped at ±40° and a term that can undo the V123 heading correction. The [trainer](../descent_lab/spin_fit.py) selects weights for each horizon on historical tuning data, then limits the resulting correction to ±30°. A quaternion increment around the world vertical preserves the previous model’s inclination. Position and full angular momentum profiles still come from the earlier models. At four steps the fitted weights are 1 for the central term, 0.5 for the mixture and 1 for canceling the V123 correction. The score measures the shortest rotation between predicted and measured **3D orientations**, including any remaining pitch and roll error.

## Training and calibration

The [archive](../reference/descent/world/calibration.json) holds all overlapping windows from each physical layout in the same partition. It adds the V124 challenger to the historical V123 data. Older policies used some of these examples for their own tuning. Only the new V128 layouts measure independent transfer.

| Partition | Physical layouts | Post-probe sequences | Four-step sequences | V123 mean at four steps | V127 mean at four steps |
|---|---:|---:|---:|---:|---:|
| Fit, V56–V112 and V124 indices 0–7 per family | 1,626 | 4,528 | 566 | 8.33° | 8.07° |
| Tune, V116 and V120 | 216 | 554 | 50 | 14.01° | 13.07° |
| Radius calibration, V124 indices 8–26 per family | 76 | 199 | 21 | 14.86° | 14.20° |

Each of 48 epochs adds 567 replays to the 4,528 fitting sequences. The sampler increases exposure to errors over 30°, errors over 60° and any 5° tilt. Of 9,503 valid endpoints, 214 had V123 errors over 30° and 15 exceeded 60°. The angular loss combines three-way cross-entropy with a conditional Laplace loss for the measured class and corrects for oversampling. The separate tilt loss gives more weight to rare positive outcomes. All training ran on one CPU thread with seed 127085.

### Orientation error risk

- The three probabilities use a temperature fitted on the tuning layouts for each horizon. A shared mixture spread combines variation between the proposed turns with the variance within each class.
- Two Laplace tails estimate the probability that the error around the chosen heading will exceed 30°. This scalar approximation uses the real line for residuals, so it can overstate the risk across the ±180° wrap. The trainer recalibrates the log odds against full SO(3) errors on the tuning data and blends in the V123 risk. The new model contributes 75%, 50%, 75% and 100% at horizons one through four.
- The nominal 90% radius scales with a geometric mean of the mixture spread and the earlier model’s scale, each with a 1° floor added. For each horizon the [calibrator](../lateral_lab/spin_fit.py) keeps the largest standardized error per physical layout. It selects the finite-sample 90% order statistic across layouts. Only 21 calibration layouts supplied four-step windows. New shape combinations and controller changes may shift the distribution.

### Risk of tipping during a push

A second output estimates the probability of reaching 5°, 15° and 45° of inclination for each of the three bodies. Targets use the largest tilt across the entire stroke, including descent and lift. For rare events the trainer fits smoothed offsets on the tuning set and combines the new and prior predictors using a shared weight and a Beta(1.5,2.5) penalty. The resulting forecast assigns 13% to the new head and 87% to V123. A cumulative minimum makes each higher threshold at most as likely as the previous one.

The tuning set contains six overlapping body observations at or above 45°. None of the 76 layouts used to calibrate the rotation radius reached 5° of tilt. The historical [High 001 incident](../reference/descent/incident.json) reached 90.15° during descent. V127 assigned 73.58% to the red neighbor reaching 45° and estimated a 74.87° peak. **High 001 was used for fitting.** It illustrates which veto would fire on this earlier trajectory.

## How to read the independent test

The [matched forecast audit](../descent_lab/score_rollout.py) reconstructs the nominal physical guide from the same estimated start and the actual commands sent to Franka. Every forecast starts after the common probe or a later completed push. It may use the recorded sequence of future commands, but receives no later images or measured states. A four-step prediction starts before push two and ends after push five. The closed-loop controller can still replan at each push. A shorter forecast with a newer observation answers a different question.

The [measurement code](../descent_lab/spin_timing.py) groups withdrawals followed by replacement with the eventual issued push. A canceled approach after the last issued push counts toward the task’s safety metrics and is excluded from angular forecast windows. The [audit](../descent_lab/spin_audit.py) checks the signed residuals, probabilities, spread, ordinal forecasts and radii against the actual selected queue on every issued V128 post-probe command. Bootstrapping resamples physical layouts 5,000 times within scene families, keeping paired forecasts and overlapping windows together.


## Independent V128 results

**The four-step error fell from 20.05° to 18.89° on the same 33 action sequences.** The 95% interval for the paired reduction is 0.26° to 2.07°. Only 15 of 33 final poses came within 10°. The main failure remains the size of the turn after early contact.

| Steps | Windows | Layouts | V123 mean | V127 mean and 95% interval | V127 P95 | Errors over 30°, observed / expected |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 289 | 108 | 6.66° | 6.59° [5.85, 7.36] | 20.13° | 7 / 4.95 |
| 2 | 181 | 95 | 9.78° | 9.66° [8.26, 11.16] | 37.27° | 17 / 9.48 |
| 3 | 86 | 53 | 12.90° | 12.39° [9.42, 15.54] | 42.80° | 11 / 7.04 |
| 4 | 33 | 33 | 20.05° | 18.89° [12.52, 26.11] | 62.29° | 9 / 2.57 |

The 108 layouts supplied 289 post-probe commands. Their first-step forecasts matched the online records for all 289 decisions, including replacements. Longer windows require more pushes and select a smaller group of layouts. Among the 31 four-step windows with contact on at least two strokes, the mean fell from 19.75° to 18.84°.

For a separate control, we ran both forecasts on the trajectories executed by V124. Its 36 four-step cases averaged 19.22° for V123 and 18.40° for V127. The paired improvement interval spans −0.31° to 1.86°. The [controller comparison](DESCENT_RESULTS.md) shows that lower forecast error did not translate into more successful placements.

### Which turns were missed?

![Three signed residuals and corresponding probability masses](../reference/descent/mixtures.png)

At four steps the highest-probability class was correct 17 times out of 33. V127 expected about 12 central outcomes and observed seven. Choosing the expert closest to the answer after seeing the final orientation would still leave **13.45°** of mean error. That diagnostic suggests the proposed turn magnitudes also need work.

| Forecast on the same 33 command sequences | Mean error |
|---|---:|
| V127 | 18.89° |
| Drop the weighted mixture, keep the central expert | 19.72° |
| Drop both expert terms, keep the previous correction term | 20.76° |
| Remove recurrence from the new network | 19.87° |
| Apply only the most probable turn | 18.83° |
| Use class probabilities before temperature calibration | 18.42° |

The mixture term improved the central forecast by 0.83° with a paired interval of 0.08° to 1.61°. These are offline changes to an already fitted model, holding the physical trajectories fixed. The separate closed-loop ablations supplied only three to five four-step trajectories per arm, with different actions and stopping points.

### Uncertainty and the effect of screening

![Observed angular errors, confidence radii and event probabilities](../reference/descent/uncertainty.png)

- **Coverage.** V127 covered 30 of 33 four-step layouts with a mean radius of 45.43°. The 95% interval for layout coverage is 80% to 100%. A constant 40.62° radius covered 28. The V123 forecast covered 30 with a wider mean radius of 65.34°.
- **Large errors.** The same nine cases exceeded 30° before and after the correction. V127 expected only 2.57. Recalibrating the raw four-step risk improved the Brier score from 0.2733 to 0.2427. The historical constant rate scored 0.2428 and V123 scored 0.2071. Lower is better. In High 021 the forecast assigned just 6.4% to an event that reached 76.4°.
- **Tipping.** The 289 executed strokes supply 867 body observations. None reached 5° of tilt. Predicted counts for 5°, 15° and 45° were 0.64, 0.31 and 0.25. The planner had already screened its actions. These observations cannot establish how often the model detects a real tip. See [East 010](../reference/descent/retry-pair.json) for a rejected contact.

### What a later observation changes

![Final pose errors after refreshing at different pushes](../reference/descent/refresh.png)

On the same 33 final poses, moving the forecast start from push two to push three reduced mean error to **7.61°**. Starting before pushes four and five reduced it to 4.27° and 2.37°. These forecasts use updated observations, updated contact history and fewer unobserved steps. They support refreshing after early contact. The four-step target remains open.

## Reproduce the measurements

Start at the repository root with CPU PyTorch, NumPy, SciPy, Matplotlib and the [native verifier](../CONTRIBUTING.md). The following commands validate the published files and generate three optional plots under `runs`. Training verification repeats all 48 epochs.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_descent_spin*.py'
python -B -m descent_lab.spin_windows
python -B -m descent_lab.spin_fit
python -B -m descent_lab.score_rollout reference/descent
New-Item -ItemType Directory -Force -Path runs
python -B -m descent_lab.spin_audit --figure runs/v127-uncertainty.png --refresh-figure runs/v127-refresh.png --mixture-figure runs/v127-mixtures.png
```

The [model tests](../tests/test_descent_spin.py) check causality, signed classes, analytical tail probabilities, quaternion updates and the rotation ablation. The [audit tests](../tests/test_descent_spin_audit.py) verify cancellation boundaries, replacement choices and ordinal probabilities.
