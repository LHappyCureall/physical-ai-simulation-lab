# V112 · More successful placements, two extra drift breaches

[Explore the trials](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html#trials) · [Films](RESCUE_VIDEO.md) · [Controller](RESCUE_CONTROL.md) · [Scores](../reference/rescue/scores/summary.json) · [Recount the trials](#recount-the-trials)

**V112 passed 76 of 108 paired layouts (70.37%)**, clearing the 70% target by the narrowest possible margin. V46 passed 65 (60.19%). The P95 time for a planning decision fell from 90.57 to 74.08 ms. The new controller nevertheless exceeded the neighbor drift limit on 15 layouts compared with 13 for V46. The promotion rule allows no additional breaches, so **V46 remains the default**.

The largest gains came from West and East. Together they account for 12 additional passes, offset by one loss in High. The new recovery search kept Franka moving on four layouts, but none ended in a joint pass. In three cases the controller first needed a recovery push on the last available action.

## Joint outcomes on 108 matched starts

A pass requires a final target distance of at most 10 mm and peak displacement of at most 20 mm for each neighbor. Both controllers passed 59 layouts and both failed 26. V112 gained 17 passes and lost six, a difference of **+10.19 percentage points** [1.85, 18.52]. The two-sided exact McNemar test gives *p* = 0.0347. The Wilson interval for the V112 pass rate still extends below 70%. This panel meets the observed target, with uncertainty about the rate on future layouts.

| Outcome | V46 | V112 |
|---|---:|---:|
| Joint success with 95% Wilson interval | 60.19% [50.76, 68.91] | 70.37% [61.18, 78.16] |
| Target ended within 10 mm | 71 | 82 |
| Target within 10 mm, drift breach | 6 | 6 |
| Either neighbor beyond 20 mm at any tick | 13 | 15 |
| Stopped early within drift limit and missed | 6 | 3 |
| Used all five pushes within drift limit and missed | 24 | 14 |
| Mean final target distance | 14.39 mm | 10.66 mm |
| Mean absolute longitudinal error | 9.72 mm | 6.79 mm |
| Mean absolute lateral error | 8.27 mm | 6.59 mm |
| Mean peak neighbor drift | 15.17 mm | 15.16 mm |

![Paired placement outcomes, fifth-push results, ablations and recorded planning times](../reference/rescue/franka.png)

“Pass on 5” in the figure counts layouts that reached a joint pass on their fifth push. Each controller had 12 such passes. The separate recovery search below concerns a rejected plan at any stage.

Mean final target distance fell by 3.73 mm [0.44, 7.43]. The lateral error reduction was 1.68 mm [0.42, 2.97]. The estimated longitudinal reduction of 2.92 mm [−0.57, 6.83] was less certain. On [West 006](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=west-6&push=2&term=base#trials) V112 used a learned second push and finished 2.49 mm from the goal with 11.94 mm peak drift. V46 missed by 74.72 mm.

### Why the safety check failed

Six layouts breached under both controllers, nine only under V112 and seven only under V46. Ten of V112’s first crossings occurred during a push and five during the lift. Seven peak displacements were above 20 mm but no more than 22 mm. Three of the six lost passes reached the goal and failed solely on drift, including [West 018](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=west-18&push=4#trials) at 20.02 mm.

A fixed margin alone would miss some large errors. On [West 000](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=west-0&push=2#trials), the selected plan predicted 6.22 mm peak drift. The actual trajectory crossed the limit during push two and reached 32.87 mm. A useful next test would predict peak drift through the lift and check that prediction against high-rate visual measurements.

## Could Franka recover after rejecting every candidate?

[Short-contact search](../rescue_lab/planner.py) tried a second set of target contacts whenever the primary search found no safe queue. It applied the same five material checks and the same 20 mm drift limit. The [scorer](../rescue_lab/score.py) also rechecks the discarded primary candidates. The retry runs inside one decision. Franka still has at most five pushes, including the probe.

| Layout | Push | Distance before | After this push | Final distance | Peak drift | Decision time |
|---|---:|---:|---:|---:|---:|---:|
| [High 010](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=high-10&push=2#trials) | 2 | 111.79 mm | 85.76 mm | 3.29 mm | 22.75 mm | 109.48 ms |
| [High 013](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=high-13&push=5#trials) | 5 | 40.47 mm | 39.30 mm | 39.30 mm | 17.34 mm | 91.07 ms |
| [East 013](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=east-13&push=5#trials) | 5 | 63.40 mm | 57.22 mm | 57.22 mm | 19.64 mm | 64.79 ms |
| [East 026](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=east-26&push=5#trials) | 5 | 29.28 mm | 27.15 mm | 27.15 mm | 17.67 mm | 64.37 ms |

All four retries produced a verified action and reduced the immediate distance. High 010 later breached on push four. The three last-push retries reduced the remaining distance by just 1.17–6.18 mm. V46 also failed all four starts. This evidence supports testing earlier estimates of how far Franka can safely move the target in the remaining actions.

![Recovery layout map and counts of short contacts proposed, retained and executed](../reference/rescue/recovery.png)

## Which decisions changed?

The [learned proposal model](RESCUE_LEARNING.md) offered 16 second contacts per layout. The planner retained 1,228 of 1,728 proposals after a GPU screen. A total of 190 reviewed sequences started with one of those contacts, and 142 passed verification. Multiple sequences can share the same first command. The [audit](../rescue_lab/score.py) matches the body, endpoints and duration after refinement to identify the contact Franka executed.

| Family | V46 passes / 27 | V112 passes / 27 | V112 only | V46 only | Expanded for low support | Learned contact issued |
|---|---:|---:|---:|---:|---:|---:|
| Low | 23 | 23 | 1 | 1 | 1 | 12 |
| High | 17 | 16 | 2 | 3 | 2 | 17 |
| West | 10 | 18 | 9 | 1 | 9 | 14 |
| East | 15 | 19 | 5 | 1 | 5 | 8 |
| All | 65 | 76 | 17 | 6 | 17 | 51 |

Support estimates whether at least one verified sequence can start with a learned contact. A prediction below 0.70983 expanded the second search by eight candidates. The policy retained all previously admitted proposals. Eleven of the 17 expanded searches and 58 of the other 91 searches had a feasible learned option. The realized fractions were close. They were measured after expansion and cannot establish how the same candidates would have performed at the smaller budget.

Franka executed a generated second contact on **51 layouts**. On those layouts V112 passed 39 and V46 passed 33, with nine gains and three losses. The group depends on V112’s observed state and decision. It cannot isolate the generator’s effect.

Of the 107 starts where both controllers issued a second command, 85 differed by at least 1 mm at either endpoint or by one physics tick of duration. On the same V112 pool, removing every correction to the original ranking changed four second commands. Across all 282 post-probe decisions, removing only the angular cost changed three first commands, all at push five. The two controllers both passed those three layouts. These local comparisons leave the search pool and earlier measurements fixed.

## Planning time and workload

**467 of 469 V112 calls** finished in under 100 ms. The two longer calls took 109.48 ms on High 010 and 107.15 ms on West 024. V46 crossed 100 ms on nine of 473 calls. The P95 reduction was 16.49 ms [11.44, 19.78]. This measures the whole planner, including GPU synchronization, recovery and physics verification. It excludes image acquisition, arm movement, initialization and warm-up.

| Planning P95 | V46 | V112 |
|---|---:|---:|
| All calls with 95% interval | 90.57 ms [87.04, 94.20] | 74.08 ms [71.91, 78.34] |
| Push-two searches | 102.88 ms | 81.70 ms |
| Push-three searches | 87.63 ms | 74.13 ms |
| Push-four searches | 70.06 ms | 66.41 ms |
| Push-five searches | 86.42 ms | 84.61 ms |

V112 made 108 probe decisions, 282 searches after the probe and 79 early stops. The four decisions that needed recovery took 64.37–109.48 ms, with an observed P95 of 106.72 ms. Four calls provide little information about the typical tail latency of a retry.

The 282 primary searches screened 18,871 candidates using [CUDA](../vector_lab/sweep.py) and retained 10,079. Of these, 136 came from the low-support expansion and 536 from a reserve triggered by angular risk on the preceding command. The four retries screened another 675 candidates, retained 64 and reviewed 15 across all five material settings.

The contact solver evaluated 1,366,020 simulated search ticks including 18,720 for the discarded primary searches and 8,340 for replacement searches. These are planning computations, separate from the ticks that measure physical execution.

### Angular risk and visual feedback

V111 scored alternative plans on 134 decisions. On another 134 the ranking margin already fixed the winner, and 14 had just one feasible plan. The controller still estimated angular risk for the chosen command in all 282 searches. It raised 127 warnings, including **82** from decisions that needed no angular ranking.

A warning on the preceding action raised the candidate cap on 98 subsequent searches across 83 layouts. Applying the [previous feedback rule](../passage_lab/servo.py) to the exact same plans shows that warning and recovery logic raised 69 requests from 7.5 to 15 Hz. This measures a change in sensing decisions. Assessing how that changed placement requires independently executed trajectories.

## Independent ablations

The [ablation panel](../reference/rescue/scores/ablate.json) used 12 additional layouts, three per family. Each variant ran a separate RGB-D control loop. The final two columns count starts where only one of the two compared controllers passed.

| Controller | Passes / 12 | Breaches | Planning P95 | Variant alone | Full alone |
|---|---:|---:|---:|---:|---:|
| Full V112 | 7 | 0 | 76.00 ms | — | — |
| No recovery search | 7 | 1 | 77.80 ms | 1 | 1 |
| Previous proposal model, no support expansion | 8 | 1 | 71.85 ms | 2 | 1 |
| No angular ranking or warnings | 8 | 1 | 57.54 ms | 1 | 0 |
| Fixed ordinary budget | 7 | 2 | 79.17 ms | 1 | 1 |

The full controller recorded the fewest breaches. Two reduced variants each passed one more layout. These small samples provide little evidence for an individual component’s effect on joint success. The full controller never triggered recovery on these 12 starts. Its comparison with the no-recovery variant therefore cannot establish whether the retry improves outcomes. The [restored trials](RESCUE_CONTROL.md#physical-restarts) separately investigate previously rejected searches.

## How much did the angular model improve?

The [open-loop audit](../reference/rescue/rollout.json) starts V106 and V111 from the same RGB-D pose. V111 receives only the pose history, commands and hand impulses available up to that decision. Both models then predict the same recorded action sequence without further measurements. Six of 117 comparable two-command prefixes matched what Franka eventually executed. None of the 21 comparable three-command prefixes matched. These forecasts test dynamics along executed commands.

| Horizon | Available windows | V111 on all | V106 on 29 complete sequences | V111 on those 29 | V106 minus V111 on those 29 |
|---|---:|---:|---:|---:|---:|
| 1 | 282 | 5.92° | 6.73° | 6.79° | −0.057° [−0.149, +0.017] |
| 2 | 174 | 8.04° | 8.56° | 8.61° | −0.044° [−0.345, +0.263] |
| 3 | 83 | 10.63° | 13.17° | 13.26° | −0.094° [−0.576, +0.404] |
| 4 | 29 | 12.70° | 12.90° | 12.70° | +0.207° [−0.420, +0.861] |

![SO(3) orientation errors for V106 and V111 on matched commands with bootstrap intervals](../reference/rescue/rollout.png)

The four-step mean was **12.70° [7.49, 19.52]**. All 29 complete windows included contact during at least two pushes. The mean reduction of 0.21° remains uncertain. The sample missed the requirement of 30 windows and the upper confidence limit remained above 10°.

Nineteen errors fell below 10°. The median was 7.72° and P95 was 41.43°. [East 005](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=east-5&push=5&term=noworld#trials) at 81.71° and [High 013](https://lhappycureall.github.io/physical-ai-simulation-lab/rescue.html?layout=high-13&push=5&term=noworld#trials) at 51.08° accounted for 36.1% of the sum of four-step errors.

Both models covered 27 of 29 errors with their nominal 90% angular intervals. Mean radius grew from 39.50° to 52.22°. The [angular analysis](RESCUE_WORLD.md) examines the role of feedback. All 282 first-step risk estimates matched the independent reconstruction within 10⁻⁶. The nominal trajectory solver completed 34,080 ticks without fallback or unconverged steps.

## What the comparison measures

The [test schedule](RESCUE_CONTROL.md#test-design) uses new combinations of familiar shapes. Object geometry, approach direction and friction vary together. The [paired panel](../reference/rescue/scores/paired.json) tests transfer across these scene configurations. It cannot isolate a material effect or establish generalization to unseen shapes.

V46 ran first. V112 received the same assigned reset and goal with independent RGB-D measurements. The scorer keeps every assigned trial and checks both neighbors against their own starting centers at **every 240 Hz physics tick**. The [analysis](../rescue_lab/score.py) resamples layouts within each family 5,000 times with seed 15137, keeping each pair and its overlapping forecast windows together. Intervals are 95% bootstrap intervals unless labeled Wilson. Family-level and decision-level comparisons are exploratory.

On the 12 separate [qualification starts](../reference/rescue/gate/results.json), V112 passed seven with three breaches and planning P95 of 73.47 ms. V46 passed four with four breaches and P95 of 84.80 ms. The [automatic promotion rule](RESCUE_CONTROL.md#automatic-promotion) also requires an independent safety check and stable four-step rotation accuracy. The [decision record](../reference/rescue/promotion.json) retains V46.

The [sensor replay](../reference/rescue/scores/replay.json) covers 216 primary executions and 60 ablations. The [source manifest](../reference/rescue/scores/sources.json) indexes 1,210 decisions, 1,026 executed pushes, 644,939 physics ticks and 2,130 servo frames. Training, qualification and restored trials are separate.

## Recount the trials

The [offline review](../examples/v112-review.zip) runs with Python 3.10 or newer. Choose a fresh filename for the CSV.

```sh
python -S examples/v112-review.zip
python -S examples/v112-review.zip --csv v112-pairs.csv
```

Extract `inspect.html` and open it locally. Select the recovery filter to examine each retry and the risk filter to see when an uncertain forecast affected the next search. Each pair shows separate physical executions. Removing one cost in the viewer reranks only the candidates that V112 reviewed.

This example recounts joint passes from measured distances and distinguishes recovery searches, commands and layouts.

```python
import csv

with open("v112-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108
for arm in ("v46", "full"):
    print(arm, sum(float(r[arm+"_final_mm"]) <= 10 and
                   float(r[arm+"_peak_mm"]) <= 20 for r in rows))

def count(row, key):
    return sum(row[f"full_push{k}_{key}"] == "True" for k in range(2, 6))

retry = [r for r in rows if count(r, "retry")]
moved = [r for r in retry if count(r, "retry_issued")]
print("Recovery searches", sum(count(r, "retry") for r in retry))
print("Recovery pushes", sum(count(r, "retry_issued") for r in retry))
print("Layouts with a retry", len(retry))
print("Layouts with a recovery push", len(moved))
print("Joint passes among them", sum(r["full_success"] == "True" for r in moved))
```

The ZIP checks the released tables using the Python standard library. The [full reproduction](RESCUE_CONTROL.md#reproduction) also recomputes RGB-D poses, GPU rankings, physics forecasts and confidence intervals.
