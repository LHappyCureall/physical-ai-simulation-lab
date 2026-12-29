# V140 · Can Franka keep both neighbors inside the limit?

[Project page](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html) · [Reproduce in Isaac Sim](PHASE_CONTROL.md) · [Films](PHASE_VIDEO.md) · [Offline review](#recount-the-trials)

**V140 passed 69 of 108 layouts (63.89%), five more than V136 (59.26%).** Ten layouts improved and five regressed. The paired 95% interval includes zero, so a gain on future layouts remains uncertain. Exceeding 75% would require 13 more passes.

Neighbor breaches fell from 13 to 10. Planning P95 increased from 62.84 to **67.46 ms**, within the 80 ms budget. Mean four-step rotation error was **16.53°**. The controller missed the success and rotation goals and failed a separate qualification safety check. **V46 remains the default.**

## What does a pair measure?

On each of 108 new layouts, V136 and V140 independently propose the same probe from the same RGB-D observation. Franka performs it once. The simulator records the body poses, velocities, arm state, drive targets and camera burst, then restores this measured checkpoint for each controller. From the second push onward the controllers see their own observations. The comparison measures complete policies, including the states their early choices create.

A pass requires the target to finish within **10 mm** of its goal. Both neighbors must stay within **20 mm** of their reset centers throughout all motion, including descent, any retreat, lift and settling. The [scorer](../phase_lab/score.py) checks unrounded XY distances at 240 Hz. The five-action budget includes the probe.

The [schedule](../phase_lab/robot.py) uses 27 independent pairs per family. Each family changes several factors together, including object combinations, friction and lane orientation. V136 runs first in every pair. A fresh physics reset can change solver caches. The [frozen models](../reference/phase/freeze.json) remain unchanged throughout qualification, paired trials and controls. The 12 qualification layouts and 12 ablation layouts are separate from the 108 pairs.

The [qualification panel](../reference/phase/gate/results.json) gave eight passes to each controller. Planning P95 fell from 62.16 to 56.31 ms. V140 had one neighbor breach where the qualification limit was zero, so it failed the [promotion check](../phase_lab/criteria.py). The independent trials still test the frozen policy. The default stays at V46.

The [East 002 qualification trace](../reference/phase/gate/east/full-002.json) shows why the lift matters. On push three the model estimated a peak of 13.26 mm and a 5.71% breach probability. The larger [measured displacement](../reference/phase/gate/east/full-002.npz) reached 19.48 mm during the push. At tick 1,625 the red neighbor crossed the limit on lift, peaking at **20.078 mm**. No tolerance is added after rounding.

## Where did V140 help?

| Family | V136 passes / 27 | V140 passes / 27 | Gained | Lost | V136 breaches | V140 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 18 | 17 | 2 | 3 | 4 | 2 |
| High | 10 | 13 | 4 | 1 | 3 | 2 |
| West | 17 | 18 | 2 | 1 | 2 | 4 |
| East | 19 | 21 | 2 | 0 | 4 | 2 |

Both controllers passed 59 layouts and failed 34. The paired gain was **4.63 percentage points** with a 95% interval of [−1.85, +12.04] points. Each of 5,000 bootstrap draws resampled 27 complete pairs within each family using seed 15137. The exact two-sided McNemar test on the 15 disagreements gave *p* = 0.302.

![Paired outcomes by layout, physical controls and planning time by push](../reference/phase/franka.png)

V136 reached the goal in 69 trials, five of which failed the neighbor check. V140 reached it in 72, losing three to drift. On the other 29 V140 trials that stayed within the drift limit but missed the goal, the dominant error was lateral in 16 cases and insufficient forward travel in 13.

* **[High 007](../reference/phase/action-pair.mp4).** V140 moved the red neighbor on push two, leaving the target 104.21 mm from the goal. The next three pushes brought it to **4.77 mm**. V136 went straight for the target and finished 41.62 mm away. Omitting the return adjustment changed V140’s proposed second contact on that same candidate list. A separate physical continuation would be needed to measure the effect of changing that one choice.
* **[Low 011](../reference/phase/regression-pair.mp4).** On the fifth approach, the overhead view lost all three poses and the oblique view recovered two. V140 withdrew and stopped **11.72 mm** from the goal. V136 finished 5.13 mm away. The withdrawal counts toward drift and planning time. It contributes no executed fifth push to the prediction comparison.

## What did the models change?

On 274 post-probe searches V140 reviewed 986 feasible candidates. Repricing the [same candidates](PHASE_EFFECTS.md) without the [next-stroke risk adjustment](PHASE_RISK.md) changed nine proposed first contacts. Removing the [return adjustment](PHASE_POLICY.md) changed 23. Removing both changed 27. Some of these searches overlap, and the controller can still withdraw after a visual safety check. None of the 986 candidates reached the direct 70% risk veto. The continuous charge affected choices even though that veto never fired.

![Push and lift displacement forecasts, tracking errors and proposal sensitivity](../reference/phase/overview.png)

Across the **271 executed actions** after the probe, the [stroke model](PHASE_CONTACT.md) estimated peak neighbor displacement with a mean absolute error of 2.50 mm. On the ten strokes that exceeded the limit, the error was **13.47 mm**. The [nominal trajectory](../reference/phase/effects.json) had lower average error across all strokes (2.37 mm) but higher error on those ten (15.19 mm). Each forecast starts at the planning boundary. Registration errors and later servo corrections can contribute to the final discrepancy.

| Phase | Mean absolute error of peak neighbor displacement |
|---|---:|
| Approach and descent | 0.06 mm |
| Forward push | 2.47 mm |
| Lift | 2.62 mm |
| Park and settle | 2.63 mm |

The scorer takes the maximum over both neighbors and every 240 Hz sample in each phase. Adjacent phases share a boundary sample. A single episode of drift can therefore affect several phase errors. The separate XY measurements in the figure compare three body centers at five times. Five samples alone would miss some transient peaks.

## Where did risk estimates fail?

Summing the predicted probabilities gave 13.40 expected breaches across the 271 executed actions, compared with ten observed. The Brier score was 0.0346. Yet the point estimate of peak drift was below 20 mm on **all ten** breaches. A useful total event count can coexist with large errors on the particular actions that need intervention.

Five first crossings occurred on push two, two on push three, two on push four and one on push five. Nine began during forward motion and one during lift. On [West 002](../reference/phase/peak-pair.mp4) Franka reached **7.33 mm** from the goal on push two. The model estimated a peak displacement of 11.70 mm and a breach probability of 10.51%. The measured peak was **36.96 mm**. [Inspect that contact](https://lhappycureall.github.io/physical-ai-simulation-lab/phase.html?contact=west-2-2&moment=3#drift).

## How much time did planning take?

| Decision | V136 calls | V140 calls | V136 P95 | V140 P95 |
|---|---:|---:|---:|---:|
| Probe | 108 | 108 | 38.17 ms | 39.91 ms |
| Second | 108 | 108 | 65.51 ms | 69.65 ms |
| Third | 108 | 108 | 64.50 ms | 71.73 ms |
| Fourth | 80 | 81 | 61.74 ms | 59.72 ms |
| Fifth | 47 | 50 | 60.75 ms | 60.98 ms |
| All calls | 451 | 455 | 62.84 ms | 67.46 ms |

The [search rule](../phase_lab/fast.py) makes V140 more selective about when to stop expanding a two-push route. At decision two the final search reached depth three on 58 layouts, up from 21 under V136. The mean candidate count rose from 77.23 to 83.31. Pooled P95 rose by 4.62 ms [1.12, 6.91] in the paired bootstrap. Three V140 calls and one V136 call took at least 80 ms.

The timer includes stops, physical checks, selection, forward kinematics and approach decisions. Rendering, registration, servo execution and travel are separate. Image processing during V140 feedback alone took 40.80 ms at P95. Fixed execution order and system load can affect these wall times.

## What did the physical controls show?

Each removal changes one component and reruns Franka from the same post-probe checkpoint on 12 additional layouts.

| Controller | Passes / 12 | Breaches | Second P95 | All-call P95 |
|---|---:|---:|---:|---:|
| No direct risk fee or veto | 9 | 0 | 94.21 ms | 77.45 ms |
| No return adjustment | 9 | 0 | 69.40 ms | 63.09 ms |
| V135 angular forecasts | 9 | 1 | 69.81 ms | 67.79 ms |
| V136 search depth rule | 10 | 0 | 62.38 ms | 62.63 ms |
| **Full V140** | **9** | **1** | **75.37 ms** | **70.11 ms** |

All five policies passed the same nine layouts. Restoring the V136 search depth rule added [Low 001](../reference/phase/ablate/low/nodepth-001.json), finishing 5.20 mm from the goal with 13.94 mm peak drift. [Full V140](../reference/phase/ablate/low/full-001.json) crossed 20 mm on push three. With a single changed pass, the small panel cannot establish which search depth generalizes better.

## Did visual updates improve the rotation forecast?

Thirty-two layouts reached all four post-probe pushes under V140. For those same commands, V135 predicted the final orientation with 17.54° mean error and [V139](PHASE_SPIN.md) with **16.53°**. The estimated decrease was 1.01° [−0.48°, +2.56°]. Only 14 errors were below 10°. The upper end of the 95% interval for mean error was 22.28°, missing the promotion limit.

When the [matched evaluation](PHASE_WORLD.md) refreshed the initial estimate with a new RGB-D observation before push three, the error on those same endpoints fell to **7.84°** with three pushes remaining. Starting before push four gave 5.20° and before push five gave 2.44°. These shorter forecasts receive extra observations. The four-step open-loop goal remains unmet.

A useful next experiment would replay the second push on matched near-limit and failure states with an earlier visual interruption. Count how often the robot can brake before the first crossing, and how often that intervention leaves the target short.

## Recount the trials

Download the [portable review](../examples/v140-review.zip). Use Python 3.10 or newer and choose a fresh name for the CSV file.

```bash
python -I -S v140-review.zip --csv v140-pairs.csv
```

Each row contains both controllers on one start. This example recounts the passes, shared probes and absolute errors for the largest displacement of either neighbor during pushing and lifting.

```python
import csv
from statistics import mean

with open("v140-pairs.csv", encoding="utf8", newline="") as stream:
    trials = list(csv.DictReader(stream))

assert len(trials) == len({r["full_probe_sha256"] for r in trials}) == 108
assert all(r["v136_probe_sha256"] == r["full_probe_sha256"] for r in trials)
for m in ("v136", "full"):
    passed = sum(float(r[m+"_final_mm"]) <= 10 and float(r[m+"_peak_mm"]) <= 20
                 for r in trials)
    print(m, passed)

for stage in ("push", "lift"):
    errors = []
    for r in trials:
        for i in range(2, 6):
            key = f"full_push{i}_{stage}_"
            if r[key+"predicted_mm"]:
                errors.append(abs(float(r[key+"predicted_mm"]) - float(r[key+"actual_mm"])))
    print(stage, len(errors), mean(errors))
```

The [sensor replay](../reference/phase/scores/replay.json) reproduced 1,166 planning decisions across 216 paired and 60 component trials, including stops. It checked 6,948 servo updates, 701 approach checks and 4,100 oblique views. These records contain 969 pushes and 613,639 physics ticks. Counting each physical probe only once yields **813 executed pushes and 514,151 ticks**. Qualification is separate.

The archive checks the published tables, including the matched forecast population, decision charges, safety vetoes, camera coverage and exact paired test. [Physical replay](PHASE_CONTROL.md) additionally requires the original camera frames, 240 Hz traces, model weights and solver. Rebuild the two plots with `python -B -m phase_lab.score_figure reference/phase`.

[Paired scores](../reference/phase/scores/paired.json) · [Ablations](../reference/phase/scores/ablate.json) · [Summary](../reference/phase/scores/summary.json) · [Capture digests](../reference/phase/scores/sources.json) · [Replay](../reference/phase/scores/replay.json) · [Promotion](../reference/phase/promotion.json)
