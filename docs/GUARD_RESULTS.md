# V124 · An early warning missed 12 of 13 drift breaches

[Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html#trials) · [Films](GUARD_VIDEO.md) · [Controller](GUARD_CONTROL.md) · [Scores](../reference/guard/scores/summary.json) · [Recount](#recount-the-trials)

**Franka passed 70 of 108 new layouts with V124 (64.81%) and 67 with V120 (62.04%).** The new policy met the 80 ms planning target with 71.87 ms P95. The result was 12 passes short of the 82 needed to exceed 75%. The four-step rotation error averaged 14.52°, above the 10° target. Two failures illustrate the control problem. The warning system flagged only one of 13 actions that exceeded the neighbor limit during pushes two and three. On another layout a neighbor tipped during descent, before the pushing motion began.

## Placement and drift on the same starts

A joint pass requires the target to finish within **10 mm** and each neighbor to stay within **20 mm** of its reset center. The [scorer](../guard_lab/score.py) measures horizontal displacement on all 240 Hz physics ticks from approach through settling. These four families use familiar shapes in new combinations. Both controllers received separate RGB-D observations and up to five pushes including a probe. V120 ran first on each start. The V120 results below come from this panel, which differs from the [previous publication](FINALE_RESULTS.md).

| Measure | V120 | V124 |
|---|---:|---:|
| Joint passes | 67 | 70 |
| Pass rate with 95% Wilson interval | 62.04% [52.62, 70.63] | 64.81% [55.44, 73.17] |
| Goal missed with neighbors within bounds | 23 | 19 |
| Goal reached but drift exceeded 20 mm | 3 | 5 |
| Both conditions failed | 15 | 14 |
| Mean target error | 11.55 mm | 10.92 mm |
| Mean absolute error across the goal line of travel | 7.48 mm | 6.97 mm |
| Mean absolute error along the line | 7.24 mm | 6.98 mm |
| Mean peak neighbor drift | 14.27 mm | 14.19 mm |

![Paired placements, independent controls and planner timing](../reference/guard/franka.png)

**Twelve layouts improved and nine regressed.** Both policies succeeded on 58 starts and failed on 29. The 2.78 percentage point difference has a paired 95% bootstrap interval of [−5.56, +11.11] points. An exact two-sided McNemar test on the 21 discordant pairs gives *p* = 0.664. This comparison leaves the direction of the underlying effect uncertain.

| Scene | V120 / 27 | V124 / 27 | Gained | Lost | V120 breaches | V124 breaches |
|---|---:|---:|---:|---:|---:|---:|
| Low | 22 | 18 | 1 | 5 | 0 | 3 |
| High | 14 | 17 | 5 | 2 | 7 | 8 |
| West | 14 | 17 | 3 | 0 | 7 | 5 |
| East | 17 | 18 | 3 | 2 | 4 | 3 |

A post hoc tolerance check shows why raw precision matters. On [Low 005](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?layout=low-5&push=2#trials) V124 drifted 20.0024 mm and missed the goal by 51.83 mm. Rounding drift to two decimal places would conceal this breach. Changing only the drift threshold to 19 mm would give 64 and 69 passes, respectively. Changing it to 21 mm would give 67 and 71. All primary counts use the original limits and unrounded measurements.

## When did the first breach happen?

| Controller | Probe | Push 2 | Push 3 | Push 4 | Push 5 | Total |
|---|---:|---:|---:|---:|---:|---:|
| V120 | 0 | 9 | 5 | 2 | 2 | 18 |
| V124 | 0 | 9 | 4 | 5 | 1 | 19 |

Through push three, seven layouts breached under both policies, seven under V120 alone and six under V124 alone. The early breach rate fell by 0.93 percentage points, with a paired 95% interval of [−5.56, +7.41] points and exact *p* = 1.00. Every initial layout enters this comparison, including those that stopped early. Later first breaches increased from four to six. Different numbers of trials reached the fourth and fifth actions.

![Forecast and measured displacement on each early action, with alerts marked](../reference/guard/guard.png)

### Did the warning arrive in time?

A warning requires at least 20% predicted breach risk or 17 mm predicted peak drift. This decision precedes execution. A breach label refers to any 240 Hz sample during the issued stroke, relative to reset. The following counts are actions. Success, breach and interval comparisons above use whole layouts.

| V124 | Actions | Alerts | Actions over 20 mm | Flagged breaches | Peak drift MAE |
|---|---:|---:|---:|---:|---:|
| Push 2 | 108 | 7 | 9 | 1 | 3.56 mm |
| Push 3 | 93 | 9 | 4 | 0 | 2.36 mm |
| Combined | 201 | 16 | 13 | 1 | 3.01 mm |

The [learning audit](GUARD_LEARNING.md) found that all 12 missed breaches fell in the 5% to below 20% risk range. Of the ten actions with predicted risk at or above 20%, only one exceeded the limit. These counts come from actions the controller chose and then monitored. An alert without a measured breach could reflect either an inaccurate forecast or successful intervention.

**All 13 early first breaches occurred on strokes running at 30 Hz.** Ten occurred during horizontal motion and three during lift. The last recorded servo frame before each crossing was 1–7 ticks earlier, or 4.2–29.2 ms of simulated time. This difference measures sampling alignment. It says nothing about end-to-end processing latency or whether each object was visible. [Recompute these gaps](#check-the-last-camera-frame) from the 240 Hz event ticks and the per-stroke feedback log.

All 16 alerted strokes already qualified for 30 Hz imaging under the older rule. The new brake did change six requested offsets across four strokes. The [frame comparison](../guard_lab/score.py) feeds the same images, timestamps and previous applied offset to both the new brake and the original 30 Hz guard. It measures the additional backward component at that frame. It cannot show what a second execution without braking would have done.

- [High 010](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?layout=high-10&push=2#trials) received a 5.01 mm additional retreat request 10 physics ticks (42 ms) before crossing the limit. Drift reached 26.29 mm.
- [West 013](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?layout=west-13&push=3#trials) received two additional retreats, up to 2.39 mm. V124 finished 7.16 mm from the goal with 17.36 mm peak drift. Both controllers passed.
- [High 012](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?layout=high-12&push=5#trials) received a brake correction on push two. The first breach happened on push five.

### A failure before the next camera update

On [High 001](https://lhappycureall.github.io/physical-ai-simulation-lab/guard.html?layout=high-1&push=4#trials), two brake corrections on push three left peak drift at 19.82 mm. Franka then selected a fourth stroke on the red neighbor. The verifier estimated 19.86 mm of drift and the tilt warning score was 0.608. The arm descended, crossing the displacement limit at tick 2107. At tick 2119 the red body tilted past 45°. The scheduled push began at tick 2149, **125 ms after the tilt threshold was crossed**. The body reached 90.15°, drift reached 52.54 mm, and the controller stopped after losing its pose.

This was the only 45° event in the paired study. A tilt score is a soft penalty. It cannot veto the sole remaining feasible command. A future experiment could check the swept volume of the descending paddle and reserve a clearance margin before approach. Adjusting feedback during the push alone would start too late for this case.

## Which learned terms changed the selected motion?

The [ranking audit](../reference/guard/early.json) holds the evaluated queues, physical feasibility and later corrections fixed. Removing the whole early contact cost would switch **20 of 201 commands** across 18 layouts. Twelve of these 18 layouts passed with the actual policy. Removing only the paired actor adjustment while keeping the shared critic would switch **eight commands**. Four switches occurred on push two and four on push three. The audit cannot evaluate the return of an unexecuted command.

The inherited terminal planner searched 56 times at push four and selected 18 two-contact plans. Eleven of those layouts passed. Fourteen reached a fifth command. Two repeated the earlier proposal exactly. The others changed after a fresh observation. The terminal planner selected its own subset of layouts, so these counts cannot establish how much the planner added to the overall success rate.


## Physical ablations on 12 separate starts

The [controls](../reference/guard/scores/ablate.json) ran independently on three additional layouts per family. Layout numbers in this table refer to the ablation panel only.

| Policy | Joint passes | Breaches | Alarms | Frames with extra braking | Calls | Planning P95 |
|---|---:|---:|---:|---:|---:|---:|
| `noearly` removes early ranking, alerts and braking | 6 | 3 | 0 | 0 | 52 | 85.44 ms |
| `nopair` drops the paired policy adjustment | 6 | 3 | 3 | 1 | 52 | 72.95 ms |
| `nospin` restores V119 rotation forecasts | 6 | 1 | 3 | 2 | 54 | 67.81 ms |
| `fixed` keeps the base shortlist at 40 | 6 | 4 | 1 | 1 | 49 | 85.89 ms |
| `full` runs V124 | 6 | 1 | 3 | 3 | 52 | 81.12 ms |

Only the fixed shortlist changed which six layouts passed. It missed Low 000 by 11.86 mm and reached West 001 within 6.58 mm. Full V124 ended 3.21 and 14.80 mm from the goal on those two starts, respectively. On High 001 of this panel, V124 kept drift to 19.58 mm but missed the goal by 32.26 mm. Without early ranking and braking, drift reached 23.49 mm and the target finished 17.26 mm away. These 12 trials per arm provide little evidence of a gain in joint success. V124 also **exceeded the 80 ms P95 limit** on this small panel.

## Can the model predict four more pushes?

[The forecast audit](../reference/guard/rollout.json) gives V119 and V123 the same initial RGB-D pose, history up to that point and sequence of recorded V124 commands. A prediction uses no later images or measurements. The controller that issued these commands could replan using new images. Only 12 of the 287 starting queues matched the next two commands. None matched three. These are open-loop predictions conditional on a known action sequence.

| Horizon | Windows | Distinct layouts | Mean V119 error | Mean V123 error | V123 P95 | V123 errors below 10° |
|---|---:|---:|---:|---:|---:|---:|
| One push | 287 | 108 | 7.38° | 7.27° | 29.08° | 226 |
| Two pushes | 179 | 93 | 9.86° | 9.71° | 35.54° | 124 |
| Three pushes | 86 | 56 | 11.92° | 12.05° | 43.24° | 55 |
| Four pushes | 30 | 30 | 14.04° | 14.52° | 41.25° | 16 |

![Mean target rotation error over one to four pushes, with the complete trajectories shown separately](../reference/guard/rollout.png)

**The 10° target remains open.** Four-step target orientation error on SO(3) averaged 14.52° [9.68°, 19.50°]. V123 increased the mean by 0.47° relative to V119 on these commands, with a paired interval of [−1.77°, +2.76°]. Of the 30 complete sequences, 28 contained at least two strokes with contact. Their V123 mean was 14.97°. The [rotation study](GUARD_WORLD.md) examines errors and uncertainty in detail.

The actions matter. On 32 complete sequences from V120, V119 averaged 16.14° and V123 averaged 14.91°. Comparing V120's 16.14° with V124's 14.52° directly would mix the forecast change with different action sequences and different subsets reaching the final push.

## Planning time and uncertainty

| [Paired trials](../reference/guard/scores/paired.json) | Calls | P95 | 95% interval for P95 |
|---|---:|---:|---:|
| V120 | 466 | 69.93 ms | 67.55–74.57 ms |
| V124 | 472 | 71.87 ms | 68.35–74.14 ms |

V124 finished 464 of 472 calls in under 80 ms. The longest took 127.14 ms. Each arm pools the wall time of all planning calls, including the probe, synchronized GPU screening, CPU verification, retries within a decision, rejected searches and stops. These times exclude model loading, rendering, camera registration, servo control and arm motion. Runs used an RTX 4090 and up to 12 CPU workers. The fixed V120-first order limits conclusions about small differences in speed.

The [bootstrap](../refine_lab/score_metrics.py) draws whole layouts with replacement within each family, preserving its size and pairing across controllers. Each sampled layout carries all calls and overlapping prediction windows. P95 uses linear interpolation across the pooled calls for each draw. Forecast means weight each eligible window equally, omitting draws with no eligible windows. Intervals use the 2.5th and 97.5th percentiles of 5,000 draws with seed 15137, except for the two Wilson intervals above. Family comparisons and smaller subsets are exploratory.

## Promotion and evidence

The [qualification run](../reference/guard/gate/results.json) used 12 other layouts. Both arms passed nine with no drift breaches. Planning P95 fell from 83.02 to 70.70 ms. **The [deployment selector](../reference/guard/promotion.json) retains V46.** The primary test fell short of 82 passes and added one drift breach. Four-step uncertainty also exceeded the 10° limit. V120 served as the experimental comparator.

The [source manifest](../reference/guard/scores/sources.json) covers 216 primary and 60 ablation runs. The [sensor replay](../reference/guard/scores/replay.json) checked 1,197 planner decisions, 1,004 executed strokes, 632,249 physics ticks and 7,219 visual feedback updates. It rebuilds the decisions using the recorded RGB-D frames and hand impulses. Qualification, training branches and film captures are separate.

## Recount the trials

Run the [offline review](../examples/v124-review.zip) with Python 3.10 or newer from the repository root. Choose an unused CSV filename.

```sh
python -I -S examples/v124-review.zip --csv v124-pairs.csv
```

Extract `inspect.html` from the ZIP and open it locally to see the two executions together. Filter for missed early breaches or contacts with brake corrections. In the CSV, `full_push2_guard_alarm` and `full_push3_guard_alarm` are empty for an unissued push. The value `False` means the controller executed the push without a warning.

```python
import csv
from statistics import quantiles

with open("v124-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108

for arm in ("v120", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and
                 float(r[arm+"_peak_mm"]) <= 20 for r in rows)
    calls = [float(r[key]) for r in rows for key in r
             if key.startswith(arm+"_call") and key.endswith("_ms") and r[key]]
    p95 = quantiles(calls, n=20, method="inclusive")[-1]
    print(arm, passes, "passes over 108 layouts,", len(calls), "calls, P95", round(p95, 2))

alarms = breaches = detected = frames = 0
for r in rows:
    for k in (2, 3):
        prefix = f"full_push{k}_guard_"
        if r[prefix+"alarm"]:
            alarm = r[prefix+"alarm"] == "True"
            breach = float(r[prefix+"observed_mm"]) > 20
            alarms += alarm
            breaches += breach
            detected += alarm and breach
            frames += int(r[prefix+"brake_frames"] or 0)
print(alarms, "alerts,", detected, "of", breaches, "breaches caught,", frames, "brake frames")
```

The ZIP recounts stored scores using the Python standard library. [Full reproduction](GUARD_CONTROL.md#reproduction) also checks the source data, camera registration, physics verification, action selection, matched forecasts and bootstrap intervals.

### Check the last camera frame

The [paired record](../reference/guard/scores/paired.json) stores the first crossing on the physics clock. Pushes start at one in `crossing` and at zero in `servo`. From a checkout of the repository, run the following code to find the last update strictly before each early crossing.

```python
import json
from collections import Counter
from pathlib import Path

rows = json.loads(Path("reference/guard/scores/paired.json").read_bytes())["cases"]
gaps = []
phases = Counter()
for case in rows:
    run = case["full"]
    event = run["crossing"]
    if event and event["push"] in (2, 3):
        frames = [f for f in run["servo"]
                  if f["stroke"] + 1 == event["push"] and f["tick"] < event["tick"]]
        assert frames and all(f["hz"] == 30 for f in frames)
        gaps.append(event["tick"] - max(f["tick"] for f in frames))
        phases[event["phase"]] += 1
print(len(gaps), min(gaps), max(gaps), phases)
```
