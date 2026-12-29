# V136 · How far ahead can Franka predict a turn?

[Physical tests](PIVOT_RESULTS.md) · [V135 model and training](PIVOT_SPIN.md) · [Forecasts](../reference/pivot/rollout.json) · [Angular audit](../reference/pivot/uncertainty.json)

**V135 reduced mean four-step orientation error from 17.23° to 16.13° on the same 30 command sequences.** The paired reduction was 1.11° with a 95% interval of 0.31° to 1.93°. The median was 9.55° but the largest error reached 78.36°. The upper confidence bound on the mean was 23.77°, so the model failed the [10° promotion criterion](../pivot_lab/criteria.py).

![V131 and V135 orientation errors and event counts, V135 prediction radii and matched endpoint refresh](../reference/pivot/spin.png)

## Predicting the same final pose after each new observation

Of the 108 layouts in the main physical study, 30 reached push five under V136. We held their measured final poses and the remaining executed commands fixed. Before each push we supplied the latest RGB-D estimate and the commands and impulses up to that point. Starting later gives the model more observations and shortens the prediction horizon.

| New prediction before | Remaining pushes | Mean | Below 10° | Above 30° | Reduction from the original forecast [95% interval] |
|---|---:|---:|---:|---:|---:|
| Push 2 | 4 | 16.13° | 15 | 4 | — |
| Push 3 | 3 | 16.21° | 21 | 3 | -0.08° [-11.57, +8.77] |
| Push 4 | 2 | 5.69° | 26 | 0 | 10.44° [+4.21, +17.81] |
| Push 5 | 1 | 1.97° | 30 | 0 | 14.16° [+7.65, +21.79] |

The first refresh brought six more cases below 10° but left mean error almost unchanged. Two layouts show why. In West 015 the error fell from 78.36° to 7.43°. In [Low 026](../reference/pivot/paired/low/full-026.json) it rose from 4.35° to **138.11°**. V131 also missed that refreshed endpoint by 140.33°. After another observation the V135 error fell to 6.36°. Testing the next observation against the previous prediction on cases like this could help distinguish a real change of motion from an unstable forecast.

## Open-loop accuracy

The [replay](../pivot_lab/spin_rollout.py) compares both models on every eligible sequence issued by V136 after the shared initial probe. They start from the same measured pose, accumulated history, estimated properties and reconstructed geometry. They receive the issued commands and recomputed physical guidance. Later camera observations stay hidden during each forecast. The error is the shortest SO(3) angle between predicted and measured target orientations. An event is a forecast error above 30°. Expected counts sum the probabilities of those errors.

| Steps | Windows / layouts | V131 mean | V135 mean [95% interval] | V135 P95 | V131 observed / expected | V135 observed / expected |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 287 / 108 | 5.94° | 5.94° [5.10, 6.85] | 21.14° | 4 / 6.94 | 4 / 7.21 |
| 2 | 179 / 93 | 8.97° | 9.10° [7.39, 10.99] | 28.33° | 8 / 13.61 | 9 / 14.56 |
| 3 | 86 / 56 | 14.16° | 13.99° [9.82, 18.79] | 40.32° | 10 / 10.55 | 8 / 11.18 |
| 4 | 30 / 30 | 17.23° | 16.13° [9.54, 23.77] | 66.86° | 4 / 7.50 | 4 / 8.21 |

On the 29 four-step windows containing contact during at least two strokes, error fell from 15.25° to 14.22° with a paired reduction of 1.03° [0.21, 1.87]. As a separate check, on the 32 four-step sequences issued by the V132 controller, V131 scored 17.18° and V135 scored 16.49°. That paired reduction had a wider interval of −0.28° to 1.67°.

| Scene | Sequences | V131 mean | V135 mean | V135 below 10° | V135 observed / expected over 30° |
|---|---:|---:|---:|---:|---:|
| Low | 11 | 18.46° | 17.67° | 6 | 2 / 3.14 |
| High | 7 | 11.29° | 9.89° | 4 | 0 / 1.65 |
| West | 6 | 20.20° | 18.07° | 4 | 1 / 2.17 |
| East | 6 | 18.95° | 18.62° | 1 | 1 / 1.26 |
| All | 30 | 17.23° | 16.13° | 15 | 4 / 8.21 |

Each average weights windows equally. The 95% intervals use 5,000 bootstrap samples of whole layouts within scene families. Each resampled layout carries both model predictions and all overlapping windows. The 12 qualification layouts and the 12 ablation layouts are separate from these averages.

## Can the model recognize dangerous errors?

V135 forecast 8.21 errors above 30° over four steps. Four occurred. The two models missed the same four cases, and V135 assigned higher total risk. Its nominal 90% angular radius averaged 56.71° and covered 27 of 30 endpoints. A fixed 49.13° radius from V132 development data also covered 27. On East 005, V135 gave a 12.56% chance of a severe error and a radius of 23.01°. The error was 37.35°.

| Steps | Brier score, V131 → V135 | Log loss, V131 → V135 | Calibration gap, V131 → V135 |
|---:|---:|---:|---:|
| 1 | 0.0143 → 0.0146 | 0.0705 → 0.0715 | 1.02% → 1.35% |
| 2 | 0.0390 → 0.0444 | 0.1593 → 0.1745 | 3.86% → 4.08% |
| 3 | 0.0811 → 0.0680 | 0.2727 → 0.2357 | 5.09% → 6.14% |
| 4 | 0.1058 → 0.1191 | 0.3617 → 0.3885 | 11.66% → 14.05% |

Lower scores are better. Each model predicts its own event labels here. The calibration gap averages the absolute difference between observed and predicted rates in fixed bins weighted by bin size. The [audit](../pivot_lab/spin_audit.py) also scores both forecasts on the same V135 error labels. Four-step reductions in Brier score [−0.0305, +0.0010] and log loss [−0.0678, +0.0095] both include zero.

## The signed momentum hypotheses

The class is the sign of vertical angular momentum at the measured peak angular speed. A central band of ±0.02 mN·m·s captures unresolved turns. V135 chooses the most probable class for accuracy and averages all three estimates by probability for the peak mean absolute error (MAE). The last three columns use mN·m·s. The class counts describe measurements.

| Steps | V135 correct | Clockwise / unresolved / counterclockwise | V131 peak MAE | V135 peak MAE | Reduction [95% interval] |
|---:|---:|---:|---:|---:|---:|
| 1 | 239 / 287 | 138 / 16 / 133 | 0.252 | 0.247 | [-0.020, +0.029] |
| 2 | 130 / 179 | 86 / 7 / 86 | 0.282 | 0.290 | [-0.039, +0.021] |
| 3 | 66 / 86 | 44 / 2 / 40 | 0.290 | 0.264 | [-0.012, +0.062] |
| 4 | 19 / 30 | 18 / 1 / 11 | 0.274 | 0.281 | [-0.064, +0.053] |

At four steps the model confused five clockwise turns with counterclockwise turns and made five errors in the other direction. It assigned the one unresolved turn to the clockwise class. Peak MAE showed no clear improvement at any horizon.

## Which components made a difference?

The [component tests](../pivot_lab/spin_replay.py) change one term during inference and retain the original physical guide and V131 forecast. Disabling the new history encoder removes the extra V135 update from camera pose changes, prior commands and impulses. V131 still receives its normal history.

| Forecast | One step | Two | Three | Four |
|---|---:|---:|---:|---:|
| V135 | 5.94° | 9.10° | 13.99° | 16.13° |
| Disable the new history encoder | 5.95° | 9.16° | 14.06° | 16.23° |
| Zero the V135 recurrent state transition | 5.95° | 9.31° | 14.91° | 15.99° |
| Use only the most likely momentum class | 5.94° | 9.07° | 13.95° | 16.13° |
| Omit the momentum integral | 5.94° | 9.01° | 13.90° | 16.13° |
| Use unscaled class logits | 5.94° | 9.10° | 14.00° | 16.13° |

The history update changed the first-step probability by more than one part per million on all 287 issued V136 commands. It reduced one-step log loss on V135 events from 0.0771 to 0.0715. At four steps the mean orientation reduction was only 0.10° [0.01, 0.20]. The frozen fourth-step gains use the direct recurrent estimate and the inherited correction. The momentum mixture and its integral have no direct effect on that endpoint angle. A claim that the signed branches caused the full 1.11° gain would overstate the evidence.

### Effect on planning

The planner prices the first command of each feasible sequence. We replayed 1,082 candidate sequences across 287 V136 searches. In 274 searches at least two candidates passed the hard checks. Substituting the V131 angular costs while preserving other costs and vetoes changed **zero** proposals. A caution warning activates at a 20° radius or a 15% event probability. V135 added 28 warnings and cleared one, increasing the total from 89 to 116. Subsequent planning can respond to those warnings. Repricing a fixed pool cannot establish how often this improves the physical outcome.

The recorded probability and angular radius matched the replay for all 696 issued post-probe commands. The main study contributed 288 V132 commands and 287 V136 commands. The five ablation arms contributed another 121. The V132 comparator and the `nospin` arm use V131. All other arms use V135.

## Reproduce

Use the [repository setup](../CONTRIBUTING.md), the native contact verifier, the V136 physical scores and the frozen checkpoints. From the repository root run these checks to compare regenerated forecasts and statistics with the published results. The last command accepts `--figure path/to/chart.png` to redraw the figure.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_pivot_spin*.py'
python -B -m pivot_lab.spin_rollout reference/pivot
python -B -m pivot_lab.spin_audit --root reference/pivot
```
