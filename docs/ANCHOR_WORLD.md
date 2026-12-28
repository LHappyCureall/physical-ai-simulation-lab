# V106 · Learning the timing of contact

[Forecast model](../anchor_lab/spin.py) · [Historical labels](../anchor_lab/spin_windows.py) · [Training](../anchor_lab/spin_fit.py) · [Timing tests](../anchor_lab/spin_timing.py) · [Franka results](ANCHOR_RESULTS.md)

In the [V104 tests](VECTOR_WORLD.md), even an oracle choosing the better of two final spin directions missed the target orientation by 12.43° on average. By the third predicted stroke, all three cases ending above 30° had already exceeded that threshold. V106 tests whether the time of contact and the angular motion earlier in a stroke can help predict the final orientation.

## Which clock does the model use?

One forecast step is one stroke. Each step includes motion before and after the tool travels forward. The training data record 240 physics ticks per second. Two clocks link the observations to the model.

- **Forward motion.** Phase zero is the start of forward travel, and phase one is its end. Contact means a measured impulse above 10⁻⁷ N·s between the target and at least one neighbor. We exclude contact with the paddle from this definition. The first detected contact can occur before the forward motion starts. A negative time records that earlier event.
- **Peak spin.** A second clock starts when the target reaches maximum angular speed. It divides the following 100 ms into intervals of 25, 25 and 50 ms. Measured peak times align labels during training and evaluation. The controller never receives the measured future peak.

The model estimates three quantities from the starting RGB-D pose, the planned commands, an inferred mass and friction coefficient, the previous tool impulse, scanned target geometry and the frozen [V102 predictions](../vector_lab/spin.py). It predicts whether the target will touch a neighbor, whether the first contact occurs at or before phase zero given a contact, and the first contact phase conditional on contact starting later. Two logistic models and a ridge regression use a shared nonlinear feature map. The features include lateral position, relative travel and closest approach on the current and preceding strokes.

The [audit](../anchor_lab/spin_audit.py) converts the predicted phase to milliseconds using the recorded duration of forward travel. This is an evaluation of normalized timing. It does not test prediction of the stroke duration. The audit also records the first and last active ticks. A late active tick can follow several breaks in contact. Only the first onset has a timing prediction.

## How contact changes orientation

The physical correction uses the full stroke and the short period around peak spin.

1. **Eight time intervals.** The boundaries are forward phases 0.45, 0.55, 0.65, 0.75, 0.85, 1 and 1.2. The first and last bins extend to the stroke boundaries. At each tick the simulator supplies the rotated inertia and angular velocity. The label is the integral of vertical angular momentum divided by the target inertia estimated from the scan and inferred mass. Summing the eight predictions gives a planar turn estimate. Its difference from the V102 turn is one source of correction.
2. **Impulse transfer.** A second head corrects the [V98 profile](TANDEM_WORLD.md) inside V102. In each post-peak interval it predicts changes in target spin, remaining spin plus orbital momentum, and total angular momentum. Projection enforces target plus remainder equal to the external angular impulse. The pre-existing V98 peak stays fixed. Integrating the change in the target momentum curve relative to that profile gives a second source of correction.
3. **Residual memory.** A robust regression estimates the incremental yaw error. A recurrence carries a fraction of each residual into the next forecast step. The initial observation supplies the starting pose. An open-loop forecast gets no new vision between steps.

Let $p$ be the estimated contact probability, $r$ the V102 radius in degrees and $d$ its two-branch angular spread in radians. With $u=r/24+3d+p(1-p)$, the retained fraction is $0.35+0.60/(1+u^2)$. The residual receives weight $0.25+0.75/(1+u^2)$, and the physical terms receive the complementary weight. The uncertainty signal affects residual memory and mixing. It leaves the simulation time step unchanged.

## Fitting and calibration

The [archive](../reference/anchor/world/windows.json) checks 2,764 historical trajectory files and the frozen V102 inputs. No V108 data enter fitting, model selection or calibration. All overlapping windows on one layout belong to the same group. Some trajectories stop immediately after the probe and supply no post-probe windows.

| Group | Layouts | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|---:|
| Fit | 814 | 2,301 | 1,487 | 785 | 296 |
| Tune through V100 | 460 | 1,292 | 832 | 435 | 172 |
| Calibrate on V104 | 107 | 283 | 176 | 88 | 29 |

The [tuning sweep](../reference/anchor/world/fit.json) evaluated 256 combinations per horizon using mean SO(3) error plus 0.8 times mean excess above 30° and 0.05 times P95. Every horizon chose zero gain for a separate direct endpoint correction.

| Forecast step | Residual memory gain | Impulse gain | Full stroke gain | V102 objective | V106 objective |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | +0.25 | +0.10 | 7.047° | 7.016° |
| 2 | 0.5 | −0.25 | +0.25 | 9.803° | 9.682° |
| 3 | 1 | −0.25 | +0.25 | 12.815° | 12.661° |
| 4 | 1 | +0.25 | −0.10 | 15.941° | 15.925° |

The correction is clipped to ±0.32 radians relative to V102. The signs of the fitted gains reflect errors in an existing predictor and cannot establish physical torque direction. Translations and neighbor poses stay unchanged.

A logistic head estimates the chance that the final 3D orientation error exceeds 30°, with one log-odds offset per horizon tuned on the second group. A ridge model predicts the error scale. On V104 the largest ratio of error to scale per layout and horizon determines a nominal 90% radius via the split conformal order statistic. This calibration group supplied only 29 four-step windows. Mean error there fell from 14.15° to 13.92°, but P95 rose from 51.53° to 52.14°.

The [planner](../anchor_lab/planner.py) uses the angular model on closely ranked candidate queues. In adaptive mode, a radius of at least 20° or a risk of at least 15% on the chosen first command adds six candidate slots to the next search. The [cost-gap shortcut](../tandem_lab/planner.py) can omit angular estimation when no admissible rotation cost could change the winner. The offline audit forecasts every issued post-probe suffix, including skipped cases.

## Independent V108 test

![V106 timing and orientation errors, risk and measured contact onsets](../reference/anchor/uncertainty.png)

[All forecasts](../reference/anchor/rollout.json) · [Contact times, angular statistics and comparisons](../reference/anchor/uncertainty.json)

Each test starts V102 and V106 at the same observed pose with the same issued commands. The commands can differ from the original plan because the controller replans between strokes. Errors are full SO(3) angular distances to measured resting poses. Intervals use 5,000 bootstrap draws of whole layouts within each family.

**V106 predicts the timing of new contacts more accurately. Four-step rotation error remains high.** Only 31 of 108 layouts supplied four post-probe commands. In these trials the median error was 7.76° and 22 predictions fell below 10°. Four large misses contributed 62.3% of the total angular error and pushed the mean to 16.63° (95% interval 8.62° to 26.46°). At three steps the model regressed by 0.55° on average.

| Steps | Windows / layouts | V102 mean | V106 mean | V106 P95 | Mean reduction, 95% interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 282 / 105 | 6.551° | 6.616° | 26.10° | −0.064° [−0.178, +0.050] |
| 2 | 177 / 89 | 10.637° | 10.760° | 39.20° | −0.123° [−0.324, +0.081] |
| 3 | 88 / 57 | 14.190° | 14.740° | 65.65° | −0.550° [−0.976, −0.129] |
| 4 | 31 / 31 | 16.631° | 16.627° | 75.56° | +0.004° [−0.312, +0.315] |

### Timing the first contact

Each row scores contact on the last predicted stroke. Geometry estimates when the tool reaches the target, then estimates when the target and a neighbor pass closest along their predicted relative motion. A second baseline always predicts 65% of forward travel. The table reports mean absolute timing error only where the first measured contact occurred after forward motion began. The contact Brier score uses all windows, including no contact and early contact. Lower values are better.

| Steps | Contacts / windows | Early | Later | Geometry | Fixed 65% | V106 | Contact Brier |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 206 / 282 | 24 | 182 | 95.70 ms | 47.43 ms | 35.53 ms | 0.1350 |
| 2 | 142 / 177 | 23 | 119 | 103.82 ms | 44.01 ms | 37.49 ms | 0.1403 |
| 3 | 76 / 88 | 17 | 59 | 92.49 ms | 51.68 ms | 37.74 ms | 0.1202 |
| 4 | 28 / 31 | 10 | 18 | 87.94 ms | 51.46 ms | 32.38 ms | 0.0907 |

At four steps the 95% interval for the improvement was 32.57 to 78.72 ms over geometry and 6.09 to 31.36 ms over the fixed phase. These 18 onsets test timing conditional on the event. They do not test whether the model can identify every collision in advance. For example, on High 015 the first measured contact preceded forward travel by 1.05 seconds. The conditional timing estimate for a later start is inapplicable there.

### Why does orientation still drift?

All 31 final strokes had at least 100 ms of measurements after peak spin. Pooling the three impulse components and post-peak intervals, the correction reduced RMSE from 0.2474 to 0.2428 mN·m·s relative to its internal V98 starting profile. Against the V102 weighted mixture, component errors increased.

| Angular impulse RMSE in mN·m·s | V102 | V106 | 95% interval for reduction |
|---|---:|---:|---:|
| Target spin | 0.2301 | 0.2427 | [−0.0242, +0.0013] |
| Remaining spin and orbit | 0.2183 | 0.2192 | [−0.0100, +0.0091] |
| Total external impulse | 0.2598 | 0.2644 | [−0.0141, +0.0023] |

The impulse balance held within 5.5 × 10⁻²⁰ N·m·s at four steps. This checks the projection algebra. The measured errors above show how far the projected angular impulses still diverge from the actual motion.

![Restart and ablation analysis](../reference/anchor/refresh.png)

To isolate individual contributions, we recomputed V106 on the same issued sequences, changing one component at a time. All four-step comparison intervals include zero. On average the correction moved the V102 forecast by just 0.74° at this horizon.

| Change during prediction | Four-step mean | 95% interval for reduction with full V106 |
|---|---:|---:|
| Fix onset at 65% | 16.641° | [−0.072°, +0.102°] |
| Remove impulse correction | 16.646° | [−0.080°, +0.121°] |
| Keep only the current residual | 16.517° | [−0.344°, +0.129°] |
| Fix trust at 0.625 and retention at 0.65 | 16.762° | [−0.227°, +0.493°] |
| Remove the full-stroke integral term from the final sum | 16.700° | [−0.059°, +0.205°] |

### Can a fresh camera observation help?

We kept the same 31 endpoints and restarted from a later recorded pose, shortening the prediction each time. On [West 025](../reference/anchor/paired/west/full-025.json), the error dropped from 93.05° when starting before push three to 0.41° when starting before push four. All four large misses fell below 3° on this two-step test. This diagnostic changes both the starting information and the prediction length. It cannot establish a gain in four-step accuracy or closed-loop success.

| Observe before push | Commands left | Mean error | Below 10° | Above 30° |
|---:|---:|---:|---:|---:|
| 2 | 4 | 16.63° | 22 | 4 |
| 3 | 3 | 10.37° | 22 | 2 |
| 4 | 2 | 3.31° | 30 | 0 |
| 5 | 1 | 2.00° | 31 | 0 |

### Does the risk signal flag large errors?

The model predicted a total of 2.87 errors over 30° across the 31 four-step windows. Four occurred. On this same binary outcome the Brier score fell from 0.10931 for V102 to 0.10791 for V106, with a paired improvement interval of −0.00186 to +0.00529. The nominal 90% radius grew from 30.17° to 40.19° on average. Both versions covered 27 of 31 layouts. All four large errors fell outside the V106 radius.

| Layout | Step 1 | Step 2 | Step 3 | Step 4 | Final radius | Estimated chance above 30° |
|---|---:|---:|---:|---:|---:|---:|
| Low 001 | 5.42° | 39.14° | 69.60° | 73.07° | 54.88° | 14.1% |
| Low 008 | 4.49° | 25.75° | 76.12° | 78.05° | 37.89° | 6.0% |
| High 015 | 31.83° | 49.13° | 53.97° | 59.69° | 33.01° | 7.1% |
| West 025 | 0.23° | 50.56° | 97.78° | 110.29° | 70.16° | 23.9% |

These are successive errors in a single open-loop forecast beginning before push two. All four cases had already crossed 30° by the third step. None of the other 27 complete trajectories exceeded 30° at step three.

Of 282 issued post-probe commands, 117 had live angular estimates. Recomputed one-step radii and probabilities matched these estimates to within 3 × 10⁻¹⁴ degrees and 2 × 10⁻¹⁶ respectively. The controller skipped 148 evaluations on cost separation and another 17 commands had only a single feasible choice. The audit includes all 282. A missing live estimate cannot be interpreted as zero risk.

The cost shortcut preserves the current winner but can affect the **next** search. Among the 31 complete trajectories, the shortcut ran on push two in 22 cases, including all four large errors. Recomputing the chosen stroke alone would have triggered the next search reserve in 12 of those 22, including Low 001, Low 008 and High 015. This retrospective count uses the first step of each four-step window in `rollout.json` and the `world_skipped` flag in each trial. Testing that reserve on fresh layouts would reveal whether the extra search improves execution.

For per-case checks, `timing.rows` lists one-step observations and `timing.four_steps` lists four-step forecasts. Match the latter to `four_steps` by the layout index. The fields `onset_measured_ms` and `last_measured_ms` are both null when no contact occurred. The field `onset_pred_ms` is conditional on a new onset. `refresh.rows` lists matched final errors in order of starting push.

## Reproduce

Use the CPU PyTorch environment and native verifier in the [contribution guide](../CONTRIBUTING.md). In the repository root, run

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m anchor_lab.spin_windows
python -m anchor_lab.spin_fit
python -m unittest discover -s tests -p 'test_anchor_spin*.py'
python -m anchor_lab.spin_audit --figure runs/v106-uncertainty.png --refresh-figure runs/v106-refresh.png
```

These commands compare recomputed archives, fitted coefficients and results to the published values. With the historical sources available and fresh output paths, add `--publish` to the first two modules to write a new model. After the V108 control study and [matched rollout](../anchor_lab/score_rollout.py), use `python -m anchor_lab.spin_audit --publish --figure reference/anchor/uncertainty.png --refresh-figure reference/anchor/refresh.png`. The [model tests](../tests/test_anchor_spin.py) check reflections, uncertainty gates, impulse balance and prediction prefixes. The [diagnostic tests](../tests/test_anchor_spin_timing.py) check the physics clock, contact thresholds, resampling and temporal ablations.
