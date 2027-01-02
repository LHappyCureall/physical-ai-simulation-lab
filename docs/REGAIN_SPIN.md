# V175 · Correcting rotation drift across four pushes

[Predictor](../regain_lab/spin.py) · [Training](../regain_lab/spin_fit.py) · [Weights](../reference/regain/world/weights.npz) · [Historical results](../reference/regain/world/fit.json) · [Independent replay](../regain_lab/spin_rollout.py)

**On 46 complete historical V172 paths, four-step mean orientation error fell from 12.94° to 11.54°.** The paired 95% interval for the reduction was 0.58° to 2.25°. Thirty of those paths finished under 10°, up from 29. The four-step mean still exceeded the 10° goal, and five extreme-event endpoints remained especially difficult.

## What the model learns

The [V171 predictor](PULSE_SPIN.md) provides a quaternion at each step. V175 learns the signed yaw difference between that prediction and the measured endpoint. It also learns how the difference changes from one push to the next. At inference, the second estimate accumulates from zero at the current observed pose. The model combines the direct and accumulated estimates at each step and limits the added yaw to ±18°. Scoring always uses the full SO(3) angle between quaternions.

The 42 inputs include V171’s signed contact and visual features, disagreement with earlier predictors, predicted transverse motion, prior turns, and the history of event risk along the proposed path. At step *k* the predictor can see completed observations and the first *k* proposed commands and guides. The training labels use physical state from the recordings. Future frames and measured outcomes stay outside inference.

V175 preserves V171’s translations, neighboring poses, angular uncertainty fields and camera decisions. The `memory_shift_deg` field reports the first V175 correction relative to V171. The `nospin` control restores all V171 outputs. Online MPC requests the first step for each candidate. The four-step assessment conditions on the recorded command sequence and makes no further visual updates.

## How the calibration isolates long paths

Training uses both recorded arms from V152 and V156 plus the full controller from V160. The 324 layouts yield 1,500, 960, 509 and 197 forecast windows at horizons one through four. All suffixes and controller arms from a layout share one vote at each horizon. Each horizon receives the same total weight. The fit uses ridge regression with a 4° Huber transition on yaw errors and wrapped error increments.

An event means a measured yaw increment above 30° in magnitude or a V159 orientation error over 30°. A specialist also includes V171 errors over 30° and uses a 14° Huber transition. Its training set contains 262, 93, 66 and 37 windows by horizon. The calibration compares ordinary training with double and quadruple weights on these samples.

V164 and V168 are development panels. For each horizon, the objective gives 75% weight to all windows and 25% to the event subset. Each error carries an additional cost equal to one quarter of the excess above 30°. Relative to V171, the two-panel score averages the mean change and the worse change. Model selection weights horizons one through four by 1, 1, 2 and 4. Each head can be suppressed, and any unused mixture weight leaves the V171 forecast in place.

| Horizon | Endpoint weight | Accumulated increment weight | Specialist weight |
|---|---:|---:|---:|
| 1 | 0.375 | 0.625 | 0 |
| 2 | 0 | 1.000 | 0 |
| 3 | 0 | 0.500 | 0 |
| 4 | 0 | 0.500 | 0 |

The selected fit uses ridge penalty 25 and ordinary training weights. **Event-aware calibration survived selection. Extra training weight and the dedicated specialist did not.** On V164 the four-step mean rose from 11.77° to 12.15°, while V168 fell from 14.39° to 13.59°. The development results show why the model still needs a separate evaluation.

## Historical holdout on V172

The fit and calibration used no V172 or V176 outcomes. The historical test replays V172’s full-controller commands from the same starting observations for both models. Whole layouts are resampled within each scene, keeping the two forecasts together. Each horizon includes every eligible starting window. Only paths with four issued commands after the probe contribute to the final row.

| Horizon | Windows | V171 mean | V175 mean | Without event emphasis | V175 P95 |
|---|---:|---:|---:|---:|---:|
| 1 | 307 | 5.24° | 5.09° | 5.17° | 16.77° |
| 2 | 200 | 7.35° | 7.13° | 7.18° | 21.01° |
| 3 | 106 | 8.96° | 8.70° | 8.69° | 25.16° |
| 4 | 46 | 12.94° | 11.54° | 12.54° | 31.16° |

The control without event emphasis uses the same ridge penalty, ordinary training weights and gains calibrated solely on mean SO(3) error. Removing the accumulated increment alone returns the four-step error to 12.94°. The four-step P95 fell from 36.94° to 31.16° and errors over 30° fell from five to four.

The four-step benefit came mainly from the 41 endpoints whose last step did not meet the event definition. Their error fell from 9.45° to 7.89°. On the five event endpoints it barely changed, from 41.56° to 41.51°, with a paired gain interval of −4.04° to +3.01°. These five cases provide too little evidence to claim stable extreme-event improvement. At one step, mean error on 46 events fell from 12.68° to 11.09°, while the 261 routine windows rose from 3.93° to 4.04°.

A separate diagnostic restarts the forecast at most once after a V171 camera trigger. It restarted 28 of the 46 paths, yielding 6.97° across all 46. Matching restart counts and timing frequencies within each scene at random gave 7.29°. The interval for this timing advantage spans −1.42° to +1.99°. Both procedures use later observations and are excluded from the open-loop target.

## Reproduce

Use the project’s scientific Python environment and the historical recording archives. The first command runs development only. The second refits and verifies both saved weights and historical scores. The last runs the causality, ablation and input checks.

```powershell
python -B -m regain_lab.spin_fit --dry
python -B -m regain_lab.spin_fit
python -B -m unittest discover -s tests -p test_regain_spin.py
```

Once the independent V176 panel and its physical scores are present, run `python -B -m regain_lab.spin_rollout reference/regain` to verify its saved results. The initial publisher adds `--publish` in a directory without existing forecast outputs. The audit reconstructs V148, V172 and full-controller estimates, checks issued commands and camera decisions, and reports open-loop errors, ablations and restart diagnostics separately. The plot tracks a fixed cohort across all four steps alongside results from all eligible windows.
