# V104 · Which learned contacts reached Franka?

[Explore the trials](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html#trials) · [Watch the films](VECTOR_VIDEO.md) · [Controller](VECTOR_CONTROL.md) · [Scores](../reference/vector/scores/summary.json) · [Recount the trials](#recount-the-trials)

**All 470 V104 planning calls finished in under 100 ms.** On the same 108 assigned starts, planning P95 fell from 90.10 ms with V46 to 68.03 ms with V104. Franka executed a learned contact on 46 second pushes. Joint success remained below the target. V104 passed 59/108 (54.63%) and V46 passed 64/108 (59.26%). V46 remains the default.

The largest observed safety difference came from a group where Franka used a standard contact. On 32 layouts the screen kept a learned proposal but no feasible reviewed queue started with one. V104 issued a second command on each of these starts. The controller predicted a 71.0% average chance of success, yet only 16 passed. Nine breached the drift limit, compared with two V46 breaches on the same starts. This result suggests testing a fallback when no learned contact survives verification.

## Joint outcomes on 108 paired layouts

Both controllers passed 46 layouts and both failed 31. V104 gained 13 passes and lost 18. The paired difference was −4.63 percentage points, with a 95% interval of [−14.81, +5.56] and two-sided exact McNemar *p* = 0.473. The observed difference is too uncertain to establish an improvement or a regression. Exceeding 70% required 76 passes.

| Measured outcome | V46 | V104 |
|---|---:|---:|
| Joint pass rate with Wilson interval | 59.26% [49.83, 68.05] | 54.63% [45.24, 63.70] |
| Target finished within 10 mm | 72 | 69 |
| Within 10 mm but breached drift limit | 8 | 10 |
| Either neighbor exceeded 20 mm at any tick | 16 | 22 |
| Stopped early within drift limit and missed | 7 | 9 |
| Used all five pushes within drift limit and missed | 21 | 18 |
| Mean final target distance | 13.41 mm | 16.36 mm |
| Mean absolute longitudinal error | 8.07 mm | 11.05 mm |
| Mean absolute lateral error | 8.26 mm | 8.41 mm |
| Mean peak neighbor drift | 15.32 mm | 16.05 mm |

![Matched passes, fifth-push outcomes, physical ablations and measured planning times](../reference/vector/franka.png)

The largest change in average target error was longitudinal. It increased by 2.98 mm [−1.80, +7.98], compared with a lateral increase of 0.15 mm [−1.29, +1.55]. Across 58 layouts, at least one of the two absolute goal errors and peak drift fell by 1 mm or more while another rose by that much.

## What survived the planner?

Every second-push search proposed 16 learned contacts. The [independent audit](../vector_lab/score.py) regenerates those contacts from the observed geometry, friction estimate and frozen generator. A command counts as generated if both its body and both contact endpoints and duration match a retained proposal after refinement.

Across the 108 starts, 1,215 of 1,728 proposals survived screening. A total of 226 reviewed queues started with one of these contacts and 161 were feasible. Several queues may share their first command. At least one feasible generated option was available in **75 layouts** and Franka executed one in **46**.

![Learned proposals from generation to placement, with measured candidate limits and planning times by push](../reference/vector/generator.png)

| Scene | V46 passes / 27 | V104 passes / 27 | Generated contact executed | Passes after that contact |
|---|---:|---:|---:|---:|
| Low | 15 | 17 | 13 | 9 |
| High | 17 | 14 | 11 | 5 |
| West | 13 | 11 | 12 | 4 |
| East | 19 | 17 | 10 | 7 |
| All | 64 | 59 | 46 | 25 |

The generator aimed 242 contacts at neighbors. The screen kept 80. Only five feasible queues began with one of those contacts and two reached the robot. Both [West 010](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=west-10&push=2&term=base#trials) and [West 011](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=west-11&push=2&term=base#trials) ended more than 100 mm from the goal. V104 also executed 19 standard neighbor pushes at that step.

### Which outcomes changed?

On the 46 layouts with a generated second command, V104 passed 25 and V46 passed 26. V104 gained seven and lost eight. In [Low 021](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=low-21&push=2&term=base#trials) V104 finished 5.48 mm from the goal with 16.30 mm peak drift. V46 missed by 35.93 mm and drift reached 20.65 mm. In [High 023](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=high-23&push=2&term=base#trials), V104 got closer to the goal, yet drift reached 20.14 mm. V46 passed.

| Second-push decision in V104 | Starts | Predicted pass rate | V104 passes | V46 passes | Breaches V104 / V46 |
|---|---:|---:|---:|---:|---:|
| Generated contact selected | 46 | 65.58% | 25 | 26 | 9 / 9 |
| Generated option feasible, standard contact selected | 29 | 61.88% | 18 | 16 | 4 / 5 |
| No feasible generated option, standard contact selected | 32 | 70.99% | 16 | 21 | 9 / 2 |
| No second command issued | 1 | — | 0 | 1 | 0 / 0 |

These groups depend on V104’s observations and choices. The harder starts can have fewer viable alternatives. The 32-start result is a diagnostic for a future fallback test on new layouts. Group differences alone cannot establish the effect of generating a contact.

Both runs executed a second push on 104 layouts. The commands differed on 85 by at least 1 mm at either endpoint or one tick of duration. On the same V104 candidate pool, removing all corrections to the original ranking changed four second-push queues but only **one first command**. In that case, [East 002](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=east-2&push=2&term=base#trials), both controllers missed.

Only 28 of the 46 selected generated contacts had an approved standard alternative in the same pool. Their median cost advantage over the best such alternative was 18.01 mm in score units. This is a local comparison. Removing the generator before the search changes which queues reach verification. The [learning audit](VECTOR_LEARNING.md) and [physical restarts](VECTOR_CONTROL.md#physical-restarts) examine the training updates and individual choices separately.

### Generated and standard commands from a restored state

In all 12 [held-out restart pairs](../reference/vector/forks/results.json), one branch forced a generated second command and the other forced a standard one. The subsequent controller was V104 in both branches. Each command source passed six of the 12 starts, including two where only that source passed. Generated branches breached once and standard branches breached four times. Their mean final target distances were 14.40 and 13.68 mm, respectively.

To reproduce this comparison, use each branch’s `index` in the [original V104 record](../reference/vector/paired/low/full-001.json) for its family and case. Read `plans[1].horizon.finalists[index].generated` to identify the source. The original choice was sometimes generated and sometimes standard. These deliberately selected starts are separate from the primary pass counts, and restoring a physical state leaves some solver history unrecovered.

## Planning time and GPU workload

V104's slowest primary planning call took **93.49 ms**. V46 recorded 13 calls of 100 ms or more among 481 calls. The measured P95 reduction was 22.07 ms [18.26, 25.42]. These timings include command generation, scoring and physics verification. They exclude camera acquisition and arm motion.

| P95 planning time | V46 | V104 |
|---|---:|---:|
| All calls with 95% interval | 90.10 ms [86.57, 92.88] | 68.03 ms [66.10, 71.67] |
| Push-two searches | 112.34 ms | 73.44 ms |
| Push-three searches | 85.20 ms | 73.42 ms |
| Push-four searches | 80.39 ms | 65.73 ms |
| Push-five searches | 86.96 ms | 62.53 ms |

The 470 V104 calls consisted of 108 probes, 283 accepted searches, seven rejected searches and 72 stop decisions. All 290 searches after the probe used CUDA. The [batched model](../vector_lab/sweep.py) screened 18,204 commands across five hypotheses each, or 91,020 approximate predictions. The planner retained 9,334 commands at the first search level. Subsequent physics verification still applied the drift limit.

The adaptive budget allowed 28 initial candidates on 60 calls, 36 on 227 and 44 on three. This measures actual work under different scene conditions. V46 and V104 use different proposal and verification strategies, so the matched P95 difference measures the entire planner change. A GPU-only speedup would require running the same workloads on both devices.

## Independent ablations

The [ablation study](../reference/vector/scores/ablate.json) used 12 additional starts, three per family. Each variant ran its own RGB-D control loop. The last two columns count starts where only one of the compared controllers passed.

| Variant | Passes / 12 | Breaches | Planning P95 | Variant alone | Full alone |
|---|---:|---:|---:|---:|---:|
| Full V104 | 8 | 1 | 65.88 ms | — | — |
| No generated contacts | 9 | 1 | 68.51 ms | 2 | 1 |
| No direct return gradient | 9 | 3 | 68.88 ms | 2 | 1 |
| No angular cost | 8 | 1 | 60.19 ms | 1 | 1 |
| Fixed limit of 40 candidates | 8 | 1 | 75.87 ms | 1 | 1 |

The two nine-pass controls each gained one net pass on this small sample. The training control retains reward-weighted replay while removing the direct gradient on paired branches. Fixing the search budget at 40 raised P95 by 9.99 ms, with one gain and one loss. These comparisons provide little evidence that any individual component improved success. All four reduced variants failed West 000 and passed West 001, the opposite of full V104.

## Does a second momentum hypothesis reduce angular error?

The [forecast audit](../reference/vector/rollout.json) gives V98 and V102 the same starting observation and the same actions recorded in the V104 executions. Neither model receives new images during a forecast. Of 114 windows with at least two planned and two executed commands, 12 preserved the original second command. None of the 26 comparable three-command prefixes matched. This measures dynamics along the actions Franka actually took.

| Horizon | Available windows | V102 mean on all | V98 on the same 29 complete sequences | V102 on those 29 | V98 minus V102 on those 29 |
|---|---:|---:|---:|---:|---:|
| 1 | 283 | 6.20° | 6.96° | 6.96° | 0.00° [0.00, 0.00] |
| 2 | 176 | 9.29° | 10.69° | 10.65° | +0.04° [−0.22, +0.29] |
| 3 | 88 | 11.93° | 13.63° | 13.61° | +0.02° [−0.19, +0.23] |
| 4 | 29 | 14.15° | 14.23° | 14.15° | +0.08° [−0.17, +0.33] |

![SO(3) prediction errors for V98 and V102 with the same commands and bootstrap intervals](../reference/vector/rollout.png)

The mean four-step orientation error was **14.15° [8.76, 20.94]**. The median was 8.09°, but P95 reached 51.53°. Sixteen of 29 errors fell below 10° and three exceeded 30°. The worst case was [West 004](https://lhappycureall.github.io/physical-ai-simulation-lab/vector.html?layout=west-4&push=5&term=noworld#trials) at 73.37°. For the 27 complete windows with contact on at least two pushes, mean error went from 14.44° to 14.38°. Neither the sample size nor the upper confidence limit met the stability requirements of at least 30 windows and an upper limit below 10°.

At step four both models covered 26 of 29 observed errors with their nominal 90% angular intervals. The mean radius decreased from 32.43° to 30.06°. The [momentum analysis](VECTOR_WORLD.md) examines the two hypotheses and extreme rotations. All 112 first-step radii and tail probabilities used in online decisions matched the rebuilt forecasts to within 10⁻⁶. The nominal trajectory solver completed 34,560 ticks without fallback or unconverged steps.

## How to interpret the experiments

The [primary benchmark](../vector_lab/robot.py) contains 108 fresh layouts, 27 each in Low, High, West and East. The object shapes are familiar. Their combinations, assigned friction and approach directions change together. These trials test transfer to new scene configurations. They cannot isolate the effect of any one material or establish generalization to entirely unseen shapes.

V46 ran first in each pair. V104 received the same assigned reset and goal, and acquired its own RGB-D measurements. Each controller had five actions including a common probe. A joint pass requires the target to end at most 10 mm from the goal and **both neighbors to stay within 20 mm of their respective reset centers at every 240 Hz physics tick**. We retain stopped trials, and a neighbor that returns inside the limit still counts as a breach.

The [analysis](../vector_lab/score.py) resamples whole layouts within each family 5,000 times with seed 15137. It keeps both controllers and overlapping prediction windows together. Intervals are 95% bootstrap intervals unless labeled Wilson. Subgroup analyses are exploratory.

The [qualification trials](../reference/vector/gate/results.json) used 12 other layouts. V104 passed six with two breaches and a planning P95 of 76.14 ms. V46 passed seven with two breaches and a P95 of 113.42 ms. The [automatic promotion rule](VECTOR_CONTROL.md#automatic-promotion) requires the candidate to match or exceed the baseline on qualification. V104 fell one pass short. We retained the frozen candidate for the independent benchmark. The [selection record](../reference/vector/promotion.json) keeps V46 active.

The [sensor replay](../reference/vector/scores/replay.json) covers 216 primary executions and 60 ablations. The [source manifest](../reference/vector/scores/sources.json) indexes the recordings for 1,195 decisions, 994 pushes, 625,554 physics ticks and 1,823 visual corrections. Qualification, training and restored continuations are separate.

## Recount the trials

Download the [offline review](../examples/v104-review.zip) and run it with Python 3.10 or newer. Use a fresh filename for the CSV.

```sh
python -S examples/v104-review.zip
python -S examples/v104-review.zip --csv v104-pairs.csv
```

Extract `inspect.html` and open it locally. Filter by generated contacts retained, approved or executed. The camera measurements and arm actions belong to separate physical executions for V46 and V104. Filters that remove a cost use the single set of reviewed candidates in V104.

Use this example to recount successes from measured distances and follow the generated proposals from screening to execution.

```python
import csv
from collections import Counter

with open("v104-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108
for arm in ("v46", "full"):
    print(arm, sum(float(r[arm+"_final_mm"]) <= 10 and
                   float(r[arm+"_peak_mm"]) <= 20 for r in rows))

def count(field):
    return sum(int(r["full_push2_"+field] or 0) for r in rows)

selected = [r for r in rows if r["full_push2_selected"] == "True"]
print("Generated and retained", count("generated"), count("kept"))
print("Executed and passed", len(selected), sum(r["full_success"] == "True" for r in selected))
print(Counter(r["generator_outcome"] for r in rows))
```

The ZIP verifies the released tables with the Python standard library. Recomputing RGB-D poses, regenerating the GPU rankings, running the physical solver and rebuilding confidence intervals require the [full reproduction](VECTOR_CONTROL.md#reproduction).
