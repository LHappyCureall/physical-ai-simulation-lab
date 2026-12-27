# V102 · Predicting two directions of spin

[Model](../vector_lab/spin.py) · [Training](../vector_lab/spin_fit.py) · [Direction tests](../vector_lab/spin_modes.py) · [Uncertainty audit](../vector_lab/spin_audit.py) · [Franka results](VECTOR_RESULTS.md)

In the [V100 study](TANDEM_WORLD.md#the-direction-of-spin), four of five large four-step orientation errors occurred when the estimated angular momentum had the wrong sign. A near-central push can turn an object either way. A single estimate close to zero can conceal two plausible, opposing rotations.

V102 predicts a positive and a negative peak, learns a probability for each, and follows the first 100 ms of their angular momentum profiles. The test asks three questions. Does the model choose the correct direction? Does that improve the predicted orientation? Can the planner anticipate large mistakes?

## Two branches from one observation

The inputs include a starting RGB-D pose, scanned geometry, inferred mass and friction, the previous hand impulse and a planned sequence of up to four strokes. The [V98 backbone](../tandem_lab/spin.py) supplies estimated contacts, poses, momentum transfer and memory of earlier strokes. V102 keeps the translations and neighbor poses. It estimates a new yaw correction and uncertainty for the target. The comparison scores the **full 3D rotation distance** against the measured quaternion at rest.

1. **Direction.** A logistic model estimates the chance of positive vertical angular momentum when the target reaches peak angular speed. Its inputs include signed and reflected features from the V98 model. The nonlinear mapping uses 48 fixed random projections with a tanh activation and seed 102048. The sign head uses the difference of the two activations. Reflecting the signed inputs exchanges the two branch probabilities.
2. **Physical profile.** A shared ridge model estimates the peak and subsequent angular impulses for each branch. The model learns in a positive reference frame, with signs restored for the negative branch. Only the peak has a prescribed sign. Later momentum can decay or reverse.
3. **Heading.** Each branch supplies a physical correction from the difference in integrated momentum relative to V98, divided by estimated inertia. A robust regression also estimates the local yaw residual directly. Both offsets are bounded to ±1 radian. A horizon-specific blend and gain turn their probability-weighted mean into a heading change of at most 0.32 radians relative to V98.

The [labels](../bound_lab/windows.py) use recorded 240 Hz Isaac Sim states, masses and rotated inertias. At 25, 50 and 100 ms after peak speed, the three interval impulses cover target spin, remaining spin and orbital momentum, and external angular impulse. The remaining term includes orbital motion of all three centers. External impulse is inferred from the total change about a fixed origin. Each branch projects its increments onto the balance equation $I_{\rm target}+I_{\rm rest}=I_{\rm external}$ before integrating a piecewise linear momentum curve. Exact closure alone cannot show that the inferred contact impulses are accurate.

The mixture is local to each stroke. Each new pair of hypotheses shares the recurrent V98 history. The model does not enumerate a tree of all possible direction sequences or predict the time of peak impact. The two directions also serve a different purpose from the [five travel variants](../vector_lab/sweep.py) that screen candidate strokes on the GPU.

## Fitting and calibration

The [window builder](../vector_lab/spin_windows.py) verifies the [V98 archive](../reference/tandem/world/windows.json) and all 216 paired V100 challenger files. Every overlapping window from one layout stays in the same group. A layout with no command after the probe supplies no forecast. No V104 trial enters these groups.

| Group | Layouts | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|---:|
| Fit | 814 | 2,301 | 1,487 | 785 | 296 |
| Tune through V96 | 354 | 985 | 631 | 329 | 131 |
| Calibrate intervals on V100 | 106 | 307 | 201 | 106 | 41 |

The direction classifier and its evaluation omit measured peak magnitudes below 0.02 mN·m·s. This avoids assigning a sign to near-stationary cases. The fitting set supplied 4,604 resolved observations across all horizons. The tuning set supplied 1,964 and selected an inverse temperature of 1.0 by Brier score. The profile and heading regressions include the weak-spin examples.

The [tuning log](../reference/vector/world/fit.json) contains all 36 combinations of physical blend and gain. The objective adds mean rotation error, 0.8 times mean excess above 30°, and 0.05 times the 95th percentile. A single setting across all horizons selected **zero gain**. We then allowed each horizon to choose separately on the same tuning data. This gave small improvements in the objective at horizons two through four.

| Step | Physical weight | Residual gain | V98 objective | Selected objective |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 7.000° | 7.000° |
| 2 | 1 | 0.5 | 10.132° | 10.092° |
| 3 | 0 | 0.25 | 13.207° | 13.192° |
| 4 | 1 | 0.5 | 16.136° | 16.121° |

A separate logistic head predicts the chance of an orientation error above 30°. Alongside V98 features it uses sign uncertainty, disagreement between the branches, accumulated variance and disagreement between physical and direct corrections. The tuning group sets one log-odds offset per horizon. A ridge model estimates log one plus error in degrees. To obtain a nominal 90% angular radius we multiply the corresponding scale by a quantile of the normalized errors. Each calibration layout contributes its largest ratio at that horizon. The rank is $\lceil0.9(n+1)\rceil$ for $n$ layouts.

We inspected V100 aggregate diagnostics during development and used those trajectories to set interval widths. At four steps, V102 misclassified 10 of 40 resolved peak signs on V100, versus 9 for V98. Its mean rotation error was 12.66° versus 12.63°. The independent test uses only V104 trajectories.

## What the controller receives

The [V104 planner](../vector_lab/planner.py) receives one mean path per candidate, an angular radius and an extreme-error probability per stroke. Even with zero correction gain at step one, the new risk estimates can change a decision. The [rotation cost](../lateral_lab/planner.py) discounts uncertain projections using the maximum radius along the candidate queue and adds a penalty for first-step risk. The contribution is bounded to ±1 mm. A cost gap above 2 mm in all relevant rankings permits the [exact shortcut](../tandem_lab/planner.py). A skipped forecast carries no published probability.

## Independent V104 test

![Matched orientation error, direction mistakes, tail probabilities and two spin profiles](../reference/vector/uncertainty.png)

[Recorded commands and forecasts](../reference/vector/rollout.json) · [Statistics and fourth-stroke profiles](../reference/vector/uncertainty.json)

The offline replay starts both models at identical observations and predicts the remaining issued commands without another RGB-D update. These suffixes can differ from the planner's initial queues because Franka replans between pushes. Each model therefore faces the same replay problem. Early stops reduce the number of complete four-step windows. Confidence intervals use 5,000 bootstrap samples of entire layouts within each family.

**V102 reduced the mean four-step orientation error from 14.23° to 14.15°.** The 95% interval for the paired improvement ran from −0.17° to +0.33°. Only 29 of 108 layouts provided four post-probe actions. The study missed the 10° mean target and the minimum of 30 complete forecasts for the stability check. Median error was 8.09°. Sixteen of 29 errors fell below 10°. On the 27 trajectories with target–neighbor contact on at least two strokes, the mean changed from 14.44° to 14.38°.

Of 283 issued post-probe commands, the controller used the angular model on 112. It skipped 151 because of the cost gap and had a single feasible option on another 20. All 112 available first-step angular estimates matched replay within 7.2 × 10⁻¹⁴ degrees and 1.2 × 10⁻¹⁶ probability.

| Steps | Windows | V98 mean | V102 mean | V102 P95 | V98 radius / covered layouts | V102 radius / covered layouts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 283 | 6.20° | 6.20° | 19.97° | 20.19° · 99/107 | 21.88° · 103/107 |
| 2 | 176 | 9.27° | 9.29° | 32.55° | 25.26° · 77/88 | 25.97° · 78/88 |
| 3 | 88 | 11.85° | 11.93° | 34.85° | 30.39° · 51/59 | 26.30° · 49/59 |
| 4 | 29 | 14.23° | 14.15° | 51.53° | 32.43° · 26/29 | 30.06° · 26/29 |

Radii are window averages. A layout counts as covered only if all of its windows at the given horizon fell within their radii. At four steps, coverage was 89.7% (77.8%–100%). A constant 32.93° radius calibrated on V100 covered 27 of 29 layouts. The three V102 misses outside the predicted radii were precisely the three errors above 30°.

### Direction and physical profile

Each profile compares 25 samples from the measured peak through the following 100 ms at 240 Hz. Peak time is used only to align the reference during scoring. Positive reductions in profile RMSE favor V102. Units are mN·m·s.

| Steps | Resolved signs | Wrong V98 / V102 | Sign Brier | Profiles | V98 RMSE | V102 RMSE | 95% interval for reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 39 / 44 | 0.126 | 281 | 0.2466 | 0.2444 | −0.0025 to +0.0068 |
| 2 | 169 | 37 / 39 | 0.168 | 176 | 0.2379 | 0.2290 | +0.0036 to +0.0147 |
| 3 | 86 | 21 / 23 | 0.187 | 88 | 0.2513 | 0.2364 | +0.0082 to +0.0214 |
| 4 | 28 | 11 / 10 | 0.227 | 29 | 0.2520 | 0.2364 | −0.0011 to +0.0334 |

Two second strokes had very little spin and a peak too close to their end. [Low 013](../reference/vector/paired/low/full-013.json) supplied two samples including the peak. [East 017](../reference/vector/paired/east/full-017.json) supplied 24. We excluded these two partial curves only from profile RMSE, leaving all orientation errors and angular risk estimates intact. Neither peak met the minimum magnitude for direction scoring.

The mixture tracked the measured momentum curve more closely at two and three steps even as direction mistakes increased. At four steps it corrected two V98 sign mistakes and introduced one. In the 75–90% confidence band it missed four of nine signs against 1.47 expected. The maximum angular impulse balance defect across both branches was below 1.1 × 10⁻¹⁹ kg·m²/s.

### How much would knowing the direction help?

![Final orientation error at different restart points and with different branch choices](../reference/vector/refresh.png)

The right panel changes only the last direction choice while preserving the estimated history, gain and clipping. Equal weights averaged 14.06°. Choosing the more likely branch produced 14.29°. **Using the actual sign at the final peak still gave 14.11°.** Even choosing the lower-error branch on every trajectory after seeing the final orientation yielded 12.43°. Two extreme errors remained. These last two checks require measured outcomes. They are diagnostic comparisons, and the continuous mixture can occasionally beat both discrete branches.

The left panel takes the same 29 trajectories and predicts the same final poses, each time starting later. Only the first row below measures a four-step forecast.

| Start observation | Remaining strokes | Mean error | Below 10° | Above 30° | 95% interval for reduction from four steps |
|---|---:|---:|---:|---:|---:|
| Before push 2 | 4 | 14.15° | 16 | 3 | — |
| Before push 3 | 3 | 9.21° | 21 | 3 | 0.16° to 11.11° |
| Before push 4 | 2 | 5.09° | 25 | 1 | 3.29° to 16.11° |
| Before push 5 | 1 | 2.52° | 29 | 0 | 6.27° to 18.37° |

Later starts refresh the pose, inferred properties and contact history while shortening the forecast. This diagnostic cannot separate those effects. It also keeps the final command sequence fixed, so it provides no evidence of improved task success under replanning.

### Three large misses

The [forecast archive](../reference/vector/rollout.json) shows how the errors developed from the observation before push two.

| Trial | Step 1 | Step 2 | Step 3 | Step 4 | Predicted risk above 30° | Last peak sign |
|---|---:|---:|---:|---:|---:|---|
| [West 004](../reference/vector/paired/west/full-004.json) | 18.29° | 18.64° | 47.58° | 73.37° | 16.1% | Wrong |
| [High 020](../reference/vector/paired/high/full-020.json) | 2.29° | 28.62° | 59.25° | 64.74° | 7.4% | Correct |
| [East 010](../reference/vector/paired/east/full-010.json) | 1.65° | 19.72° | 35.41° | 31.73° | 6.1% | Wrong |

On West 004, the last peak was −0.690 mN·m·s. V102 assigned the positive branch a probability of 75.6%. The positive branch missed by 74.71°, and even the correctly signed negative branch missed by 69.19°. Starting again before push three reduced the final error to 3.67°.

The Brier score below averages the squared difference between an event probability and its binary outcome. For a matched comparison, both probability columns score the event that **V102's** error exceeded 30°. The archive also scores each model against its own mistakes.

| Steps | V98 extremes | V102 extremes | V102 expected | V98 Brier | V102 Brier |
|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 6 | 7.63 | 0.02033 | 0.02031 |
| 2 | 12 | 11 | 8.41 | 0.05675 | 0.05658 |
| 3 | 11 | 10 | 5.68 | 0.10461 | 0.10464 |
| 4 | 3 | 3 | 2.68 | 0.09424 | 0.09368 |

The four-step probability score improved by 0.00056 with a 95% interval of −0.00030 to +0.00186. The three-step model underestimated the number of large errors. All three eventual extremes already exceeded 30° by step three. A useful follow-up would predict the timing and order of intermediate contacts and test a rule that asks for a fresh observation when the two branches disagree. Such a rule should be tested against a fixed observation schedule on new layouts.

## Reproduce

Use the CPU PyTorch environment and native verifier in the [contribution guide](../CONTRIBUTING.md). In the repository root, run

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m vector_lab.spin_windows
python -m vector_lab.spin_fit
python -m unittest discover -s tests -p 'test_vector_spin*.py'
python -m vector_lab.spin_audit --figure runs/v102-uncertainty.png --refresh-figure runs/v102-refresh.png
```

These commands compare recomputed archives, fitted coefficients and results to the published values. With the historical sources available and fresh output paths, add `--publish` to the first two modules to write a new model. After the V104 control study and [matched rollout](../vector_lab/score_rollout.py), use `python -m vector_lab.spin_audit --publish --figure reference/vector/uncertainty.png --refresh-figure reference/vector/refresh.png`. The [model tests](../tests/test_vector_spin.py) check reflected features, branch signs, impulse balance and prediction prefixes. The [diagnostic tests](../tests/test_vector_spin_modes.py) check sign counts and probability bins.
