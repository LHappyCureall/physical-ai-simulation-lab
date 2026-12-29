# V128 · Four replacement pushes, thirteen fewer passes

[Explore the study](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html) · [Videos](DESCENT_VIDEO.md) · [Controller](DESCENT_CONTROL.md) · [Policy learning](DESCENT_LEARNING.md) · [Rotation and tilt](DESCENT_WORLD.md) · [Offline review](#recount-the-trials)

**Franka passed 60 of 108 new layouts with V128 (55.56%) and 73 with V124 (67.59%).** The arm withdrew four times during descent and executed a replacement push each time. Three of those layouts passed. Across the full panel, V128 missed the goal more often, disturbed more neighbors and took longer to plan. The deployment policy stays at **V46**.

| Target | V128 result | Distance to target |
|---|---:|---:|
| Joint success above 75% | 60/108 | 22 more passes needed |
| Planning P95 below 80 ms | 89.62 ms | 9.62 ms over |
| Stable four-step rotation error below 10° | 18.89° mean over 33 sequences | Upper 95% bound of 26.11° |

## What counted as a pass?

Each trial had a five-push budget, including the initial probe. The yellow target had to finish within **10 mm** of its goal. Each neighbor had to stay within **20 mm** of its starting center throughout the trial. The [scorer](../descent_lab/score_trace.py) measures horizontal displacements on every 240 Hz physics tick, including approaches, withdrawals, lift and settling. A neighbor returning to its starting point cannot erase a breach. All tests use unrounded distances.

The four scene families combine familiar objects in new layouts. V124 ran first on every start. Each controller acquired its own RGB-D observations and experienced its own contact history. These V124 scores come from new executions. The earlier [V124 report](GUARD_RESULTS.md) used different layouts.

## How the outcomes changed

| Measure | V124 | V128 |
|---|---:|---:|
| Joint passes | 73 | 60 |
| Pass rate with 95% Wilson interval | 67.59% [58.29, 75.68] | 55.56% [46.15, 64.58] |
| Goal missed only | 23 | 30 |
| Neighbor limit exceeded only | 0 | 3 |
| Both conditions failed | 12 | 15 |
| Mean final target error | 11.45 mm | 12.36 mm |
| Mean absolute error along the goal direction | 6.51 mm | 7.60 mm |
| Mean absolute error across the goal direction | 8.04 mm | 8.15 mm |
| Mean peak neighbor drift | 13.80 mm | 14.39 mm |

![One square per layout, separate ablations and pooled planning time](../reference/descent/franka.png)

V128 gained **3** layouts and lost **16**. Both controllers passed 57 and failed 32. The paired change was **−12.04 percentage points** with a 95% bootstrap interval of [−19.47, −4.63] points. An exact two-sided McNemar test on the 19 discordant layouts gives *p* = 0.00443. The [analysis](../descent_lab/score.py) resampled entire pairs within each scene family 5,000 times with seed 15137. The interval describes layout variation under this fixed execution order.

| Scene | V124 passes / 27 | V128 passes / 27 | Gained | Lost | V124 breaches | V128 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 18 | 14 | 0 | 4 | 2 | 5 |
| High | 20 | 18 | 1 | 3 | 3 | 1 |
| West | 22 | 20 | 1 | 3 | 3 | 3 |
| East | 13 | 8 | 1 | 6 | 4 | 9 |

**The largest drop came on East.** Its nine V128 breaches accounted for half of all V128 layouts over the drift limit. Across the four families, V128 first crossed the limit seven times on push two, six times on push three and five times on push four. Fifteen crossings happened during horizontal pushing and three during lift. Neither controller recorded a descent contact above 10⁻⁷ N·s per body per tick or an inclination of 45° on this panel. The [controlled contact experiment](DESCENT_CONTROL.md#a-controlled-scan-around-the-missed-descent) tests this hazard separately.

## Why Franka withdrew

The controller took 293 RGB-D images partway down. No image arrived after a measured hand contact on its approach. It recovered all three poses in 86 images, two in 117, one in 69 and none in 21. **All four withdrawals occurred with zero new poses.** Franka used the earlier positions, the measured arm joints and a larger 4 mm clearance requirement for missing poses. No measured object shift exceeded the separate 4 mm trigger.

![Clearance at each check and measured paddle height through a withdrawal on Low 021](../reference/descent/descent.png)

On [Low 021](https://lhappycureall.github.io/physical-ai-simulation-lab/descent.html?layout=low-21&push=3#vision), the first clearance estimate fell 2.11 mm short of the required margin at tick 1481. The paddle rose 37.30 mm over the next 72 ticks. Franka returned to park and tried another contact. At tick 1909 the new approach cleared the margin by 12.81 mm. The target finished 8.96 mm from its goal and peak drift reached 12.03 mm. The retry added 428 ticks, or 1.78 seconds of simulated motion, to the same decision.

Of the four layouts with withdrawals, V124 and V128 both passed Low 021 and High 026. Only V128 passed East 003 and both failed East 010. These outcomes cannot establish what the withdrawn strokes would have done. The [per-approach audit](DESCENT_CONTROL.md#four-withdrawals-in-108-independent-starts) records the checks and robot motion.

## Which decisions actually changed?

The inherited verifier admitted 1,103 candidates across 290 decisions on V128 histories. Clearance blocked seven and predicted tilt blocked eleven. Two triggered both rules, leaving **16 distinct rejections** and one decision with no candidate left. On the remaining decisions, V128 changed 12 initial proposals relative to the inherited ranking. After the camera checks, **15 issued first commands** differed from the inherited choice.

| Example | What V128 changed | Observed outcome |
|---|---|---|
| West 018, push 2 | Both rules rejected the inherited choice with 0.86 mm clearance and 40.04% predicted tilt risk at 45°. The replacement had 6.68 mm clearance. | V128 passed with a 7.65 mm miss and 9.23 mm peak drift. V124 breached on push four. |
| High 024, push 5 | Both choices passed the hard limits. The clearance cost favored a 5.69 mm gap over 2.31 mm. | V128 missed by 15.06 mm. V124 passed with a 9.59 mm miss. |
| East 001, push 4 | The tilt veto left no viable approach. | V128 stopped before descent. Both controllers failed this layout. |

High 024 was the **only** one of the 16 losses where the V128 controller changed the inherited first command on its own shortlist. The [paired execution audit](DESCENT_CONTROL.md#where-the-paired-runs-diverged) shows why that comparison differs from rerunning V124. Even the shared probe rule receives separate images. By push two, the median distance between the two commanded starting positions was 0.55 mm and five pairs chose different objects. One execution per controller leaves run-to-run variation hard to separate from changes in the controller.

## Where the time went

V128 took **89.62 ms P95** [85.95, 93.54] over all 472 decisions. V124 took 73.20 ms [70.64, 78.25] over 475. The paired increase was 16.42 ms [11.93, 20.48]. These are wall times for planning, including probes, stop decisions, encoder checks and replanning. Rendering, RGB-D registration and physical motion are separate. Registration during descent took 12.93 ms at the median and 20.62 ms P95.

| Decision | V124 P95 | V128 P95 | V128 calls | V128 calls ≥80 ms |
|---|---:|---:|---:|---:|
| Probe | 41.10 ms | 41.75 ms | 108 | 0 |
| 2 | 86.16 ms | 100.58 ms | 108 | 41 |
| 3 | 74.57 ms | 93.36 ms | 108 | 17 |
| 4 | 66.74 ms | 83.38 ms | 95 | 6 |
| 5 | 65.33 ms | 77.70 ms | 53 | 2 |

**Decision two accounts for 41 of the 66 slow calls.** Only one of the four withdrawal decisions reached 80 ms. Profiling the common second decision is a higher priority than shortening the rare retreat path.

## Independent ablations

Six controllers ran on the same **12 additional layouts**, three per scene family. All retained the original V124 safeguards. The table counts physical executions. The last column uses a separate calculation on the 290 primary V128 shortlists, removing one cost and its veto while holding the other scores fixed. This counts changes to a proposed index or stop, before the camera check.

| Controller | Passes / 12 | Breaches | Retreats | P95 | Changed proposals / 290 |
|---|---:|---:|---:|---:|---:|
| Without sweep veto or fee | 6 | 3 | 1 | 94.24 ms | 3 |
| Without descent image or retreat | 6 | 3 | 0 | 83.53 ms | — |
| Without new tilt cost, veto or faster feedback | 4 | 5 | 1 | 84.03 ms | 3 |
| Without learned policy correction | 6 | 3 | 0 | 93.06 ms | 6 |
| Previous rotation model | 5 | 3 | 0 | 81.24 ms | 0 |
| Full V128 | 5 | 4 | 0 | 85.33 ms | — |

For the previous rotation model, the last column removes the new angular cost only. The physical ablation also restores the previous angular estimate and uncertainty radius. No physical ablation differed from full V128 by more than one net pass. Twelve layouts give little precision for ranking these components. See the [raw ablations](../reference/descent/scores/ablate.json) and [policy analysis](DESCENT_LEARNING.md).

## What moves forward?

The [rotation model](DESCENT_WORLD.md) reduced four-step orientation error from 20.05° to 18.89° on identical V128 commands. Only 33 layouts executed four actions after the probe. The 95th percentile error was 62.29°. The [separate qualification panel](../reference/descent/gate/results.json) also missed the planning threshold, with six passes each and P95 of 85.61 ms for V124 and 94.70 ms for V128. The [promotion rule](../descent_lab/criteria.py) keeps V46 active.

A useful next experiment would repeat the 19 discordant layouts with counterbalanced order, identical saved post-probe states and fresh camera draws. A matched comparison at both the original reset and the post-probe state would help isolate sensitivity to the probe. A second view during descent could test whether the larger missing-pose margin still triggers withdrawals when the objects become visible.

## Recount the trials

Run the [offline package](../examples/v128-review.zip) with Python 3.10 or newer. The command writes a new CSV with one row per pair. Choose an unused filename. To compare paddle height, neighbor drift, inclination and camera decisions, extract `inspect.html` and open it in a browser.

```bash
python -I -S examples/v128-review.zip --csv v128-pairs.csv
```

This short check recomputes the V128 pass count and the distribution of slow decisions from the CSV.

```python
import csv

with open("v128-pairs.csv", encoding="utf8", newline="") as stream:
    rows = list(csv.DictReader(stream))

passed = sum(float(r["full_final_mm"]) <= 10 and float(r["full_peak_mm"]) <= 20
             for r in rows)
slow = [sum(float(r[f"full_call{i}_ms"] or 0) >= 80 for r in rows)
        for i in range(1, 6)]
print(passed, len(rows), slow)  # 60 108 [0, 41, 17, 6, 2]
```

The [portable recount](../descent_lab/score_report.py) checks recorded intervals, selection rules, paired counts, timing and forecast coverage. The [full sensor replay](../reference/descent/scores/replay.json) separately reconstructed 1,242 decisions from 288 primary and ablation trials with 1,048 executed pushes, 7,480 servo frames and 440 descent checks. The [physical audit](../reference/descent/scores/summary.json) covered 661,806 simulation ticks. Training, qualification, historical examples and controlled contact trials stay separate.

[Paired records](../reference/descent/scores/paired.json) · [Raw file digests](../reference/descent/scores/sources.json) · [Reproduce in Isaac Sim](DESCENT_CONTROL.md#reproduce)
