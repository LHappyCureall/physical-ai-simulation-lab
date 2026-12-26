# V86 · When will the target spin back?

[Reversal model](../recovery_lab/world.py) · [Window construction](../recovery_lab/windows.py) · [Fit and controls](../recovery_lab/fit.py) · [Angular audit](../recovery_lab/momentum.py) · [Tests](../tests/test_recovery_spin.py)

A push can turn the target in one direction before a second impact reverses its motion. A small final pose error can hide this sign change. V86 therefore makes two distinct predictions. A classifier estimates whether a reversal is likely. A dynamics model forecasts the peak angular momentum and three subsequent values. We count a physical reversal only if the predicted peak and predicted 100 ms spin have opposite signs and **both magnitudes exceed 0.05** in units of $10^{-3}$ kg·m²/s. The measured event uses the same rule.

## Forecast and impulse correction

The [V82 checkpoint](BOUND_WORLD.md) remains frozen inside the [new weights](../reference/recovery/world/weights.npz). It supplies nominal poses, spin, and inertia estimates. V86 uses the initial RGB-D observation, recorded commands, the previous paddle impulse, material estimates, scanned geometry and simulated poses. A lagged feature vector carries earlier predicted rotation, spin, neighbor rotation and the 100 ms tail. No later camera measurements, contact traces or physical labels enter a forecast. This is a forecast conditional on commands from an actual episode. The arm can replan as new frames arrive.

The new network evaluates a lateral reflection of the signed features alongside the original. The odd component supplies signed impulse and heading corrections. The even component supplies the event score and the weights of a projection. The event score has a class-balanced training loss. Treat it as a ranking signal. Its threshold controls a smooth gate with slope factor five. The gate can move the predicted spin toward a value opposite in sign to the predicted peak. We distribute this change over three intervals with fractions 0.10, 0.30 and 0.60 before projecting the joint estimates.

For each action we use the target center at its peak angular speed as a fixed inertial origin. At 240 Hz the next samples are 6, 12 and 24 ticks later, clamped to the final in-stroke tick. Define $a$ as the target spin change about the vertical axis. Let $b$ include both neighbors' spin changes and the orbital angular momentum changes of all three bodies. Let $e$ be the net external angular impulse, inferred from the total change. The paddle and table can exert torque on the system. This inferred term includes numerical residuals and cannot isolate the two sources.

For raw estimates $y=(a,b,e)^T$, set $C=[1,1,-1]$ and $D=\mathrm{diag}(\mathrm{softmax}(\ell))$ with three learned logits shared by the intervals of each push. The corrected vector is

$$
z=y-D C^T(C D C^T)^{-1} C y.
$$

Since $C D C^T=1$, this is a scalar defect followed by a weighted correction. It minimizes the squared adjustment in the $D^{-1}$ metric and enforces $Cz=0$. Uniform logits recover V82's equal allocation. The projection redistributes predicted inconsistency. Independent errors on the three channels still matter because all three predictions can be wrong together.

We integrate the signed target momentum at peak and at 25, 50 and 100 ms using trapezoids, then divide by the estimated polar inertia. Its change relative to V82, the event gate and a learned residual feed a recurrent heading correction. The heading adjustment relative to the nominal solver is bounded by ±0.54 rad. The final target pose is level on the tabletop. The orientation error uses full quaternion geodesic distance. The new head leaves the V82 XY predictions and neighbors unchanged.

## Historical data and model selection

The [archive](../reference/recovery/world/windows.json) adds 284 V84 windows to 2,116 earlier windows from V56 through V80. A window starts immediately after an executed push and extends to the end of that episode. It contains one to four later commands. Layouts with no post-probe command contribute no windows. All overlapping windows from one layout stay together.

* The first 46 layouts of each V56 family and the first 22 of each later family contribute up to 1,974 windows across 695 layouts. Of these, 253 extend four steps.
* For inner selection, 116 windows from 43 even-numbered V84 layouts in the training split are set aside. The frozen V82 model had never trained on V84. The inner fit uses 1,858 windows.
* The grid compares five checkpoint epochs, three pose gains and four gate thresholds. At each horizon the criterion is the mean angle error plus 0.20 times its 90th percentile, 0.06 times its 95th percentile and three times transient momentum MAE, minus 1.5 times the F1 score of physical reversals. We minimize the average criterion over all four horizons.
* The chosen refit uses all 1,974 training windows, 100 full-batch epochs, gain 0.5, gate threshold 0.5 and seed 86041. The objective combines orientation error, momentum and impulse errors and class-balanced reversal loss. Windows receive extra weight after two contact-bearing strokes.
* The remaining 153 historical layouts contribute 426 held-out windows. No V88 episode enters the training archive, inner selection or historical evaluation.

| Historical mean rotation error | One step | Two steps | Three steps | Four steps |
|---|---:|---:|---:|---:|
| Windows | 426 | 273 | 146 | 58 |
| V82 | 5.22° | 7.49° | 10.81° | 13.59° |
| V86 | 5.22° | 7.51° | 10.88° | 13.55° |
| Refit without reversal gate and event loss | 5.23° | 7.57° | 10.85° | 13.44° |
| Refit without the V86 projection | 5.20° | 7.50° | 10.87° | 13.54° |

The [fit log](../reference/recovery/world/fit.json) includes all 60 grid points and two separately trained controls. At four steps, the V82 minus V86 angular error was 0.048° with a 95% interval of −0.362° to +0.484°. The [held-out diagnostic](../reference/recovery/world/hold.json) resamples whole layouts 2,000 times to keep overlapping windows together.

| Historical horizon | True reversals | Classifier hits / false alarms | Physical hits / false alarms | V82 transient MAE | V86 transient MAE |
|---|---:|---:|---:|---:|---:|
| 1 | 47 | 23 / 116 | 7 / 30 | 0.244 | 0.243 |
| 2 | 28 | 8 / 54 | 0 / 14 | 0.222 | 0.213 |
| 3 | 19 | 3 / 23 | 0 / 9 | 0.245 | 0.243 |
| 4 | 7 | 0 / 4 | 0 / 1 | 0.238 | 0.251 |

At four steps, the raw mean absolute angular imbalance was 0.105. The largest remaining defect after projection was below $6\times10^{-17}$. The measured MAEs of target spin, remaining angular momentum and external angular impulse were 0.164, 0.154 and 0.226. Predicting zero gives 0.179, 0.152 and 0.228. The four-step transient MAE **increased** by 0.014 with a 95% interval of 0.0006 to 0.0264. A tight balance residual does not establish accurate reversal forecasting.

## Independent V88 command forecasts

The [paired forecast audit](../reference/recovery/rollout.json) and the [angular audit](../reference/recovery/momentum.json) compare V82 and V86 on the same V88 commands. Of 108 layouts, 105 had at least one post-probe command. The resulting 310 windows share some commands. We compare errors within a window and resample whole layouts. These forecasts cannot tell us what commands V82 would have chosen in closed loop.

| Horizon | Windows | V82 rotation | V86 rotation | True reversals | Classifier hits / false alarms | V82 physical hits / false alarms | V86 physical hits / false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 310 | 5.61° | 5.57° | 38 | 26 / 112 | 3 / 15 | 5 / 39 |
| 2 | 205 | 7.54° | 7.39° | 21 | 9 / 50 | 0 / 14 | 2 / 19 |
| 3 | 115 | 9.49° | 9.23° | 10 | 2 / 11 | 0 / 7 | 1 / 3 |
| 4 | 50 | 10.45° | **10.17°** | 4 | 1 / 1 | 0 / 5 | 1 / 3 |

The mean four-step angle fell by 0.28°. The paired forecast audit resamples all layouts within each family 5,000 times. Its 95% interval for the decrease runs from −0.13° to +0.69°. As a check, the angular audit resamples the 50 contributing layouts together 2,000 times and gives −0.17° to +0.69°. The [stability rule](../recovery_lab/score_protocol.py) requires at least 30 four-step windows with the upper 95% confidence bound for the pooled V86 mean below 10°. The sample meets the size requirement. The mean itself exceeds 10° and the interval is **7.16° to 13.91°**. Low gave 6.81° across 9 layouts, High 9.67° across 9, West 12.72° across 14 and East 10.11° across 18. Error rose on High and West.

For repeated contact we require at least two pushes with a target–neighbor contact onset within the forecast. Several impacts in a single push count once. The exact window and onset sequence is checked against the paired forecast file.

| Repeated contact | Windows | V82 rotation | V86 rotation | V82 transient MAE | V86 transient MAE | V86 physical hits / events |
|---|---:|---:|---:|---:|---:|---:|
| 2 steps | 148 | 6.86° | 6.67° | 0.137 | 0.140 | 1 / 15 |
| 3 steps | 107 | 8.88° | 8.61° | 0.145 | 0.151 | 1 / 9 |
| 4 steps | 50 | 10.45° | 10.17° | 0.141 | 0.138 | 1 / 4 |

All 50 four-step windows belong to this subset. The transient MAE decrease was 0.0027 with a 95% interval of −0.0089 to +0.0135. The projection reduced a raw mean absolute imbalance of 0.0865 to a maximum remaining defect below $6\times10^{-17}$. Yet the MAEs of the three increments were 0.100, 0.089 and 0.145. Predicting zero gave lower errors on every channel at 0.090, 0.078 and 0.135. Angular balance held numerically while signed changes remained hard to forecast. Three of the four reversals went undetected by the projected dynamics.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md) and native verifier. The window builder verifies the earlier source hashes. The training check rebuilds the grid and all three models. The historical check compares predicted momentum against the archived labels. CPU double precision and one worker are used throughout.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m recovery_lab.windows
python -m recovery_lab.fit
python -m recovery_lab.momentum --historical
python -m unittest discover -s tests -p 'test_recovery_spin.py'
```

For a fresh checkout with earlier archives only, add `--publish` once to the first three commands above. After paired V88 collection and the [open-loop evaluation](../recovery_lab/score_rollout.py), run `python -m recovery_lab.momentum`. Add `--publish` once to create a new report. The independent audit rebuilds physical labels from 240 Hz traces and checks the V82 and V86 angles against the paired forecast file without changing either model.
