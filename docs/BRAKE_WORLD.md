# V144 · Which changes of spin can the world model predict?

[Franka tests](BRAKE_RESULTS.md) · [V142 training](BRAKE_SPIN.md) · [Open-loop forecasts](../reference/brake/rollout.json) · [Detailed angular audit](../reference/brake/uncertainty.json)

**The new model anticipated 9.16 reversals on the last push of 31 complete sequences. Nine occurred.** On these nine cases the mean final orientation error fell from 12.08° to 9.45°. Across all 31 sequences V142 averaged **14.93°** with a 95% interval of 10.60° to 19.78°. The four-step forecast missed the [10° promotion threshold](../brake_lab/criteria.py). On the 11 complete High layouts, the mean error rose slightly.

![Paired angular errors, expected and measured large errors, momentum reversals and repeated endpoint forecasts after RGB-D updates](../reference/brake/spin.png)

## One to four pushes ahead

The [replay](../brake_lab/spin_rollout.py) gives V139 and V142 the same issued commands from the V144 controller on 108 independent layouts. Each forecast uses the current RGB-D pose, completed commands and impulses, estimated properties, geometry and nominal physical guide. No later pose or future brake decision enters the prediction. The endpoint includes the physical effect of any steering or braking that occurred. Error is the shortest SO(3) angle between estimated and measured target orientations.

| Steps | Windows / layouts | V139 mean | V142 mean [95% interval] | V142 P95 | V139 observed / expected | V142 observed / expected |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 287 / 108 | 6.40° | 6.38° [5.68, 7.14] | 26.53° | 10 / 5.92 | 10 / 5.64 |
| 2 | 179 / 93 | 8.94° | 9.06° [7.82, 10.41] | 30.25° | 12 / 9.57 | 9 / 5.63 |
| 3 | 86 / 55 | 12.91° | 12.74° [10.30, 15.50] | 37.67° | 11 / 6.69 | 11 / 8.74 |
| 4 | 31 / 31 | 15.77° | 14.93° [10.60, 19.78] | 39.94° | 6 / 3.62 | 5 / 5.48 |

The last two columns compare the actual count of errors above 30° with the sum of the probabilities each model assigned to its own large errors. The 12 qualification layouts and the separate 12 ablation layouts stay outside the main results. Each average weights eligible windows equally. Intervals use 5,000 bootstrap draws of whole layouts within scene families, preserving paired predictions and overlapping windows.

The four-step median was 12.42°. The paired mean reduction was 0.85° [−0.34, +2.02]. On the 28 sequences with contact during at least two pushes, mean error fell from 16.20° to 15.29°. On a separate set of 26 full sequences issued by the V140 comparator, error increased from 12.63° to 12.99°. These intervals and differences across controllers leave the general four-step gain uncertain.

| Scene | Sequences | V139 mean | V142 mean | V142 below 10° | V142 observed / expected over 30° |
|---|---:|---:|---:|---:|---:|
| Low | 2 | 4.42° | 3.01° | 2 | 0 / 0.41 |
| High | 11 | 14.12° | 14.22° | 6 | 2 / 2.18 |
| West | 11 | 16.92° | 15.07° | 4 | 1 / 1.75 |
| East | 7 | 19.80° | 19.22° | 2 | 2 / 1.13 |
| All | 31 | 15.77° | 14.93° | 14 | 5 / 5.48 |

## Friction estimates and the High scene

V142 estimates the likelihood of a trajectory belonging to the High family from completed contacts. The planner never receives the true test family label. The actual target friction coefficient in this family's [test configuration](../brake_lab/robot.py) was 0.455. The classifier also sees consequences of object geometry and approach, so the regime probability has no direct interpretation as a numerical coefficient.

| Steps | High windows, measured / expected | High error, V139 → V142 | High errors above 30°, V142 measured / expected | High reversals, measured / expected |
|---:|---:|---:|---:|---:|
| 1 | 75 / 75.85 | 5.49° → 5.45° | 2 / 1.53 | 16 / 17.52 |
| 2 | 48 / 48.12 | 7.13° → 7.75° | 1 / 1.62 | 10 / 13.75 |
| 3 | 25 / 24.18 | 9.90° → 9.79° | 1 / 2.69 | 7 / 8.50 |
| 4 | 11 / 9.44 | 14.12° → 14.22° | 2 / 2.18 | 4 / 3.66 |

The High four-step change has a wide interval. The estimated reduction of −0.09° ranges from −2.85° to +2.79°. For the other 20 complete sequences, the mean fell from 16.68° to 15.32°. The High estimate remains uncertain with only 11 long sequences.

## Two different reversal events

A within-stroke reversal requires vertical angular momentum to change sign within 100 ms after peak angular speed. A switch compares peak momentum on consecutive projected pushes. Both signs must exceed 0.02 mN·m·s in magnitude. These [definitions](BRAKE_SPIN.md) allow a stroke to meet either criterion, both or neither. There is no preceding predicted push at step one.

| Steps | Reversals, measured / expected | Brier score, V139 → V142 | Switches, measured / expected | Brier score, V140 frequency → V142 |
|---:|---:|---:|---:|---:|
| 1 | 65 / 65.52 | 0.1410 → 0.1431 | — | — |
| 2 | 37 / 43.31 | 0.1421 → 0.1431 | 74 / 77.27 | 0.2427 → 0.1701 |
| 3 | 20 / 21.05 | 0.1820 → 0.1910 | 36 / 39.29 | 0.2437 → 0.2264 |
| 4 | 9 / 9.16 | 0.1786 → 0.1629 | 14 / 13.03 | 0.2482 → 0.2384 |

Brier scores are mean squared probability errors. Smaller values are better. The within-stroke baseline is V139. For switches we use the historical frequency at the matching horizon in V140. At two steps, predicting switches reduced the Brier score by 0.0726 [0.0471, 0.0972]. At four steps the 14 sequences ending with a switch averaged 16.46° under V139 and 14.83° under V142. The switch head affects the risk estimate. Its separately fitted direct yaw weight is zero, so this subgroup difference does not establish a causal benefit of the switch head.

## What changed after a new observation?

For these same 31 final poses the replay restarts before each remaining command. A later start supplies a fresh RGB-D estimate and additional measured history while shortening the horizon.

| New prediction before | Remaining pushes | V139 | V142 | V142 below 10° | V142 above 30° | V142 reduction from the initial forecast [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Push 2 | 4 | 15.77° | 14.93° | 14 | 5 | — |
| Push 3 | 3 | 7.96° | 7.94° | 21 | 1 | 6.99° [+1.68, +12.29] |
| Push 4 | 2 | 5.20° | 5.20° | 26 | 0 | 9.72° [+5.14, +14.89] |
| Push 5 | 1 | 2.58° | 2.58° | 30 | 0 | 12.34° [+7.92, +17.20] |

The first refresh improved 20 forecasts and removed all five original misses above 30°. It also introduced one new miss. [West 024](../reference/brake/paired/west/full-024.json) went from 1.39° to 32.00°, then fell to 0.45° with the next observation. In [High 015](../reference/brake/paired/high/full-015.json) the error fell from 44.13° to 7.87° on the first refresh.

## Which components helped?

The [inference controls](../brake_lab/spin_replay.py) keep the recorded actions and V139 predictions fixed. Removing the direct V142 history weights leaves the independent regime classifier and inherited history available. Replacing the regime estimate with a constant uses its prevalence on the fitting data.

| Forecast | One step | Two | Three | Four |
|---|---:|---:|---:|---:|
| V142 | 6.38° | 9.06° | 12.74° | 14.93° |
| Zero the direct V142 history weights | 6.38° | 9.07° | 12.75° | 14.98° |
| Use the training frequency for High | 6.40° | 8.93° | 12.86° | 15.19° |
| Set reversal probability to zero | 6.40° | 8.89° | 12.95° | 15.82° |
| Set switch probability to zero | 6.38° | 9.06° | 12.74° | 14.93° |
| Omit the cumulative damping term | 6.40° | 8.89° | 12.95° | 15.82° |

Damping helped the nine complete sequences with measured final reversals. Disabling it raised their mean from 9.45° to 12.24°, with a paired increase of 2.79° [0.34, 5.66]. Across all 31 the increase was 0.90° [−0.31, +2.10]. Damping worsened the two-step mean by 0.18°. The separate recoil estimate also remained weak. Its four-step absolute error was 0.43°, against 0.35° from always predicting zero. These small subgroups are exploratory.

## Large errors and planner decisions

V142 anticipated 5.48 four-step errors above 30° and incurred five. At one step it anticipated only 5.64 and incurred ten. The nominal 90% angular radius at four steps averaged 41.00° and covered 27 of 31 endpoints. A constant 38.27° development radius covered 28.

| Steps | Brier score, V139 → V142 | Log loss, V139 → V142 | Calibration gap, V139 → V142 |
|---:|---:|---:|---:|
| 1 | 0.0294 → 0.0315 | 0.1164 → 0.1254 | 2.69% → 2.04% |
| 2 | 0.0530 → 0.0459 | 0.1919 → 0.1779 | 2.87% → 2.55% |
| 3 | 0.0931 → 0.0993 | 0.3157 → 0.3289 | 8.25% → 6.08% |
| 4 | 0.1601 → 0.1359 | 0.5137 → 0.4252 | 17.12% → 10.33% |

The table scores each predictor on its own large-error labels. The calibration gap averages absolute differences between predicted and observed rates in fixed bins, weighted by bin size. On identical V142 labels, four-step Brier scores were 0.1290 for V139 and 0.1359 for V142. The paired reduction interval [−0.0288, +0.0145] includes zero.

We repriced 1,083 physically feasible candidate sequences in 289 searches. In 270 searches at least two candidates passed all vetoes. V142 changed the first-step yaw by more than 0.000001° and the angular fee by more than 10⁻¹² m on all 1,083 candidates. Across 287 issued commands the absolute yaw change averaged 0.171°.

Holding drift, utility, recovery costs and vetoes fixed changed one proposal when substituting V139 angular prices. On [Low 015, push two](../reference/brake/paired/low/full-015.json), V142 proposed and issued the second candidate. V139 would have proposed the first. The starting contact points were 11.00 mm apart. V142 also cleared 30 caution warnings, reducing the total from 143 to 113. The fixed pool can show that the ranking changed. Later replanning and the eventual outcome require a separate physical test.

The recorded probability and angular radius matched the replay for all 722 issued post-probe commands. The main study contributed 277 V140 commands and 287 V144 commands. The five ablation arms contributed another 158. The V140 comparator and the `nospin` arm use V139. All other arms use V142.

## Reproduce

Use the [repository setup](../CONTRIBUTING.md), CPU PyTorch, native solver and published V144 recordings and scores. These commands verify both published JSON files. The last command accepts `--figure path/to/chart.png` to redraw the chart.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_brake_spin*.py'
python -B -m brake_lab.spin_rollout reference/brake
python -B -m brake_lab.spin_audit --root reference/brake
```
