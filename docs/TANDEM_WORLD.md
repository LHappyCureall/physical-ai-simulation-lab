# V98 · Predicting spin through repeated contact

[Model](../tandem_lab/spin.py) · [Training](../tandem_lab/spin_fit.py) · [Momentum audit](../tandem_lab/spin_impulse.py) · [Risk audit](../tandem_lab/spin_audit.py) · [Franka results](TANDEM_RESULTS.md)

On the [previous study](LATERAL_WORLD.md), four of the five extreme four-step errors followed a command aimed at a neighbor. That observation came from just eight such trajectories. V98 tests whether predicting angular impulse exchange can improve a long forecast, and whether Franka can identify the actions where a large error is more likely.

## What the model predicts

One step means one commanded stroke. A forecast starts at the latest RGB-D pose and runs for up to four strokes without further observations. At each step V98 keeps the translations and neighbor poses predicted by V95. It updates the target's heading and estimates the chance that its full 3D orientation error will exceed 30°. A second output gives an angular radius with a nominal 90% coverage target.

The starting point is the [frozen V95 estimator](../lateral_lab/spin.py), including its [V90 recurrent dynamics](../relay_lab/world.py). Each stroke has a predicted peak and three subsequent intervals ending at 25, 50 and 100 ms. V98 estimates a correction to ten values, comprising the target's signed vertical angular momentum at peak angular speed and three angular impulse components per interval.

| Component | Quantity used for supervision |
|---|---|
| Target | Change in the target's spin about the vertical axis |
| Rest | Change in the other two spins plus orbital angular momentum of all three centers |
| External | Change in total angular momentum about an inertial origin fixed at the target center at peak angular speed |

The [label builder](../bound_lab/windows.py) computes these differences from the simulator's 240 Hz states, measured inertias and masses. External impulse is inferred from the total change. It includes the effects of the table and the robot. The labels do not resolve force at each individual contact patch.

### From angular impulse to heading

The new features include relative velocity, approach speed, an estimate of orbital angular momentum weighted by contact proximity, and the relative distance between the stroke start and each object. A one-stroke lag and cumulative features describe earlier contacts. The impulse head uses ridge regression to correct the frozen estimate. For each interval, it projects the three predicted changes onto the balance equation. With $c=(1,1,-1)^T$ and raw increments $q$,

$$
q^*=q-c(c^Tq)/3.
$$

This makes target plus rest equal the predicted external change. Closure is an algebraic property. The independent audit also checks the individual components against measured motion.

The corrected target angular momentum is continuous and linear between knots. The model integrates it with the trapezoidal rule. The change in this integral relative to the frozen estimate, divided by the estimated target moment of inertia, gives a per-stroke angular correction $a_i$ clipped to ±1 radian. The model accumulates these changes across strokes. Each new stroke receives its own peak prediction, so an impulse from a previous stroke cannot create a fictitious velocity through a stationary reset.

The [35-way tuning sweep](../reference/tandem/world/fit.json) compared five gains for a direct yaw regression and seven gains for the accumulated change. Selection weighted the four horizons equally, adding mean SO(3) error, 0.8 times mean excess above 30° and 0.05 times P95. Tuning chose zero direct yaw gain and an accumulated gain of −0.2. The resulting update is

$$
\psi_{98,k}=\psi_{95,k}+\operatorname{clip}\left(-0.2\sum_{i=1}^{k}a_i,-0.3,0.3\right).
$$

The negative coefficient was the lowest tested value. It calibrates a residual on top of V95's existing spin correction. Its sign alone does not establish the direction of physical torque. The tuning score changed from 11.538° to 11.489°, a small difference that calls for a fresh test.

## Training and calibration

The [window builder](../tandem_lab/spin_windows.py) verifies the archived [V90 windows](../reference/relay/world/windows.json) and all 432 trajectory files from the V92 and V96 paired challenger arms. Within a layout, every overlapping forecast stays in the same group. A trial that stops after the probe contributes no forecast.

| Stage | Layouts | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|---:|
| Parameter fitting | 814 | 2,301 | 1,487 | 785 | 296 |
| Model selection and event calibration | 247 | 686 | 439 | 234 | 94 |
| Interval calibration on V96 | 107 | 299 | 192 | 95 | 37 |

The fit group follows V95's historical training assignments. Its earlier tuning and calibration groups now form the 247-layout development set. A regularized logistic model predicts the probability of SO(3) error above 30°. One log-odds intercept per horizon adjusts the event rate on the development set. The final V96 interval calibration uses a separate ridge estimate of log one plus the error in degrees. For each horizon, the maximum ratio of error to predicted scale on each layout contributes one score. The scale multiplier is the sorted score at rank $\lceil 0.9(n+1)\rceil$ among $n$ layouts.

On the **V96 calibration set**, four-step orientation error changed from 12.57° to 12.54°. The root mean squared error over the ten peak and impulse components fell from 0.263 to 0.232 mN·m·s. Four errors exceeded 30°, against a total predicted count of 3.74. These outcomes helped set the interval widths. Only the new V100 layouts measure generalization.

## How MPC uses the estimates

On the second through fifth pushes, the [planner](../tandem_lab/planner.py) evaluates candidate queues after physical screening. The largest angular radius along the queue reduces the weight given to the rotation correction. The first step's extreme-error probability adds a penalty. The entire rotation cost stays within ±1 mm. If the two best feasible choices differ by more than 2 mm in all relevant rankings, the planner can skip the angular call without changing the winner. A skipped call carries no probability estimate. The offline test still forecasts every issued suffix.

## Independent V100 results

**V98 predicted the exchange of angular impulse more accurately. The four-step heading forecast still missed the 10° target.** Of the 108 layouts, 41 supplied all four post-probe commands. The mean SO(3) error on these trajectories was 12.63°, the median was 7.72°, and 24 of 41 errors fell below 10°. The 95% interval for the mean extended from 9.15° to 16.44°. The paired reduction relative to V95 was 0.009° (−0.185° to +0.199°).

![V98 angular error, measured spin and rare-event calibration](../reference/tandem/uncertainty.png)

[Forecasts for each command](../reference/tandem/rollout.json) · [Interval, event and impulse evidence](../reference/tandem/uncertainty.json)

Both models saw identical initial observations and recorded command sequences. The offline replay uses the issued suffix even when MPC later revised its queue. Of 307 issued first steps, 180 had an online angular estimate, 115 qualified for the cost-gap shortcut, and 12 had just one feasible choice. All 180 available estimates matched the independent replay within 2.5 × 10⁻¹⁴ degrees and 2.0 × 10⁻¹⁶ probability. Confidence intervals use 5,000 bootstrap draws of whole layouts within each family.

| Steps | Windows | V95 mean | V98 mean | V98 P95 | V95 radius / covered layouts | V98 radius / covered layouts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 307 | 6.06° | 6.05° | 20.36° | 19.61° · 96/106 | 19.24° · 96/106 |
| 2 | 201 | 7.87° | 7.85° | 22.29° | 31.65° · 92/95 | 23.33° · 86/95 |
| 3 | 106 | 9.86° | 9.87° | 29.11° | 43.84° · 64/65 | 29.94° · 61/65 |
| 4 | 41 | 12.64° | 12.63° | 37.02° | 23.08° · 34/41 | 32.54° · 38/41 |

Radii are window means. A layout counts as covered when **all** of its windows at that horizon fall inside their predicted radii. At four steps the wider V98 intervals covered 92.7% (84.1%–100%). A constant 35.23° radius calibrated on the same V96 set covered the same number. Confidence about an individual error remains limited.

### Which physical quantities improved?

The momentum audit checks 25 samples per stroke at 240 Hz, from peak angular speed through the next 100 ms. The observed peak time aligns the reference profile for scoring. The model receives no measured peak time. This test measures the profile after contact, leaving absolute collision timing untested. Each entry below is an RMSE in mN·m·s on the fourth predicted stroke. Positive gains favor V98.

| Quantity | V95 | V98 | 95% interval for gain |
|---|---:|---:|---:|
| Target angular momentum profile | 0.3438 | 0.3406 | −0.0186 to +0.0293 |
| Target angular impulse | 0.2774 | 0.2562 | +0.0028 to +0.0465 |
| Remaining system angular impulse | 0.3193 | 0.2659 | +0.0319 to +0.0744 |
| External angular impulse | 0.3618 | 0.3757 | −0.0343 to +0.0061 |

The first-step spin profile improved from 0.3112 to 0.2983 mN·m·s. By the fourth step the estimated advantage had narrowed. In the 37 complete windows with target–neighbor contact on at least two strokes, the target impulse RMSE fell from 0.2854 to 0.2653 mN·m·s, while the mean orientation error went from 12.02° to 12.03°. The largest projected balance defect across the primary forecasts was 1.09 × 10⁻¹⁹ kg·m²/s or smaller. This check does not constrain the accuracy of the external impulse estimate.

### Could the model anticipate the largest misses?

We count extreme errors strictly above 30°. The Brier score is the mean squared difference between a probability and a binary event. Both probability columns below use the same event, **V98's error exceeding 30°**, so the comparison remains meaningful when a point forecast crosses the threshold. The full record also reports each model against its own events.

| Steps | V95 errors >30° | V98 errors >30° | V98 expected | V95 Brier on V98 events | V98 Brier |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 5 | 6.98 | 0.01594 | 0.01595 |
| 2 | 2 | 2 | 6.79 | 0.01021 | 0.01108 |
| 3 | 5 | 3 | 5.63 | 0.02731 | 0.02703 |
| 4 | 4 | 5 | 3.21 | 0.10905 | 0.10471 |

The two-step model overpredicted risk. Its Brier score worsened by 0.00087 (0.00047–0.00131). The estimated four-step improvement of 0.00434 had a wide interval of −0.00439 to +0.01537. Four of the five extreme four-step errors had predicted risks below 10%.

| Family | Four-step windows | Mean error | Below 10° | Above 30° | Covered |
|---|---:|---:|---:|---:|---:|
| Low | 6 | 26.88° | 1 | 3 | 4 |
| High | 7 | 7.48° | 5 | 0 | 7 |
| West | 14 | 11.02° | 9 | 1 | 14 |
| East | 14 | 10.71° | 9 | 1 | 13 |

[Low 007](../reference/tandem/paired/low/full-007.json) produced the largest error at 61.61° with a predicted radius of 24.13° and a 5.4% extreme-event probability. The six Low cases together accounted for three extremes against an expectation of 0.46. These small groups combine different shapes, materials and reset distributions. The panel cannot isolate friction as the cause.

### The direction of spin

The final stroke on Low 007 had vertical angular momentum of −0.250 mN·m·s at peak speed. V98 predicted +0.053 mN·m·s. On four of the five trajectories with extreme errors, predicted and measured spin had opposite signs at this instant. Six of the other 36 trajectories also had a sign mismatch. These counts compare the first samples of the measured and predicted profiles under `momentum.four_steps` in the [audit](../reference/tandem/uncertainty.json). We checked this association after seeing the errors. On [Low 018](../reference/tandem/paired/low/full-018.json), the remaining extreme case, the correction moved the error from 29.75° to 30.05°.

The previous association between a second push aimed at a neighbor and extreme error did not recur. Only three of the 41 complete trajectories targeted a neighbor on push two. All three fell below 30°. The five extremes followed target-directed commands. A useful follow-up would collect more low-friction trajectories with matched branches, measure angular velocity before its peak and test separate predictions for clockwise and counterclockwise spin.

## Reproduce

Use the CPU PyTorch environment and native verifier described in [the contribution guide](../CONTRIBUTING.md). Run these commands from the repository root against the archived study.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m tandem_lab.spin_windows
python -m tandem_lab.spin_fit
python -m unittest discover -s tests -p 'test_tandem_spin*.py'
python -m tandem_lab.spin_audit --figure runs/v98-uncertainty.png
```

The first two commands rebuild and compare the stored arrays. For a fresh study with V96 and its predecessors present, use `--publish` once on the first two commands. After the [independent V100 test](TANDEM_CONTROL.md#reproduction) and forecast replay, run `python -m tandem_lab.spin_audit --publish --figure reference/tandem/uncertainty.png`. The [model tests](../tests/test_tandem_spin.py) check prefix invariance, quaternion signs, impulse balance and continuity. The [audit tests](../tests/test_tandem_spin_audit.py) check probability bins, common-event comparisons and the 240 Hz profile interpolation.
