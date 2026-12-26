# V96 · Can Franka correct a lateral miss without disturbing its neighbors?

[Explore the trials](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html#trials) · [Watch the films](LATERAL_VIDEO.md) · [Controller](LATERAL_CONTROL.md) · [Score tables](../reference/lateral/scores/summary.json) · [Recount the trials](#recount-the-trials)

**V96 cut mean absolute lateral error by 2.10 mm across 108 paired layouts.** Franka passed 71 layouts (65.74%) with V96 and 66 (61.11%) with V46. Each controller breached the neighbor limit 16 times. The 95th percentile of V96 planning time was 89.99 ms. The mean four-step orientation error was 12.57°. V96 fell five passes short of the 76 needed to exceed 70%. **V46 remains the default in Isaac Sim.**

The [matched executions](../reference/lateral/scores/paired.json) yielded 59 passes for both controllers and 30 misses for both. Only V96 passed on 12 layouts and only V46 on seven. The paired difference was +4.63 percentage points, with a 95% interval from −2.78 to +12.04 points and two-sided exact McNemar *p* = 0.359. The data leave the direction of the success-rate change uncertain.

| Across 108 matched layouts | V46 | V96 |
|---|---:|---:|
| Joint pass rate with Wilson interval | 61.11% [51.69, 69.77] | 65.74% [56.39, 74.01] |
| Neighbor drift above 20 mm | 16 | 16 |
| Stopped early within drift limit and missed | 4 | 4 |
| Used five pushes within drift limit and missed | 22 | 17 |
| Mean absolute lateral error | 9.35 mm | 7.26 mm |
| Mean absolute longitudinal error | 6.47 mm | 7.24 mm |
| Mean final target distance | 12.51 mm | 11.49 mm |
| Calls at or above 100 ms | 2 of 488 | 10 of 477 |
| P95 with bootstrap interval | 83.24 ms [79.57, 86.32] | 89.99 ms [84.85, 93.18] |

![Joint success with Wilson intervals, fourth and fifth pushes by family, five physical ablations and planner times](../reference/lateral/franka.png)

The net gain came from West (+2) and East (+3). Both controllers passed 22 of 27 starts in Low and 17 in High. Panel B counts placements completed on push five as rescued. V96 entered the last decision with 56 passes and added 15. V46 went from 52 to 66. Among the 27 starts with both arms still outside the goal after four pushes and neither in breach, V96 added 11 passes and V46 added ten.

**Timing includes all planner calls.** For V96 these comprised 108 probes, 299 accepted searches, four rejected searches and 66 early stops. The timer includes candidate generation, verification and ranking. It excludes sensor acquisition and robot motion. V96 added 6.75 ms to P95 [2.39, 10.60]. The 98 third-push searches had a P95 of **101.60 ms**. That stage exceeded the budget even though the full distribution met it.

## How much lateral error did Franka remove?

Lateral error is the signed perpendicular distance from the line through the target’s reset center and the goal. The planner uses RGB-D poses. The audit uses physical states from the simulator. A pass requires a final planar distance at most 10 mm, with **each neighbor within 20 mm of its own reset center at every 240 Hz tick**.

Across all pairs, the 2.10 mm reduction in absolute lateral error had a paired interval of [0.57, 4.00] mm. The median fell from 6.22 to 5.99 mm, and 20 V96 placements ended over 10 mm off line, compared with 29 under V46. Mean absolute longitudinal error increased by 0.77 mm [−1.39, +3.23]. The mean final distance fell by 1.03 mm [−1.28, +3.18]. The strongest evidence concerns the sideways component.

![Absolute lateral error after the second push and at the final state for each controller. Diamonds show where a new directional contact was executed.](../reference/lateral/lateral.png)

**The same 60 layouts** had both targets more than 10 mm off line after push two, with both arms still within the drift limit. We retain all 60 through the final state, including later breaches. Positive reductions mean the target moved closer to the line.

| Among these 60 layouts | V46 | V96 |
|---|---:|---:|
| Mean absolute lateral error after push two | 26.07 mm | 26.25 mm |
| Mean reduction by the end of push three | 7.67 mm | 10.97 mm |
| Mean reduction by the final state | 14.77 mm | 17.99 mm |
| Within 10 mm laterally by push three | 18 | 24 |
| Within 10 mm laterally at the end | 39 | 45 |
| Joint passes | 30 | 36 |
| Drift breaches | 10 | 10 |

V96 removed an additional 3.30 mm [0.09, 6.75] by the third push and 3.22 mm [0.34, 6.27] by the end. This is an exploratory comparison conditional on both initial trajectories. The cameras and contact dynamics evolve independently. The median absolute difference in signed lateral position after push two was 0.52 mm, yet ten pairs differed by over 10 mm. Among the 36 pairs within 1 mm of each other laterally, V96 passed 21 and V46 passed 18.

## Which choices changed?

The [V94 generator](../lateral_lab/actions.py) offered 1,740 extra contacts across 148 searches after screening. Of 98 reviewed queues beginning with one of those contacts, 86 passed verification. Several queues can share a first command. Franka executed **28 commands from the new generator in 26 layouts**. Of these, 25 brought the target closer to the line. Mean reduction across all 28 was 18.34 mm. Of the 26 layouts, 21 passed and two breached the drift limit. The controller selected these contacts within the original five-push budget.

| Push | Added commands executed | Reduced lateral error | Mean reduction |
|---|---:|---:|---:|
| 3 | 20 | 18 | 18.71 mm |
| 4 | 7 | 6 | 16.72 mm |
| 5 | 1 | 1 | 22.43 mm |

Two cases show why this metric needs the drift check. In [West 002](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?layout=west-2&push=3&term=base#trials), the two arms were about 40 mm off line after push two. V96 used two added contacts, then finished at 9.29 mm with 17.93 mm peak drift. V46 stopped at 11.96 mm. In [High 011](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?layout=high-11&push=4&term=base#trials), two such contacts brought the target to 4.36 mm, but a neighbor moved 31.31 mm. V46 passed by approaching from a different state.

On the 192 commands executed after push two, the [learned lateral estimate](LATERAL_LEARNING.md) had a mean absolute prediction error of 1.874 mm, against 1.869 mm for the nominal trajectory. This provides little indication that improved lateral prediction explains the smaller final offset.

| Remove a cost on the same verified pool | Changed queue | Changed first command | Switched body |
|---|---:|---:|---:|
| All three new costs | 12 | 11 | 2 |
| Lateral | 11 | 11 | 2 |
| Rotation and uncertainty | 4 | 3 | 0 |
| Execution return | 2 | 1 | 0 |

The rows overlap. The reordering test holds observations and available queues fixed. All 12 V96-only successes had extra proposals available during the trial. In nine of those layouts Franka only executed commands from the original generator and rescoring never changed the first command. The same held for five of the seven V46-only successes. Extra candidates can affect beam pruning, and V96 also changes the single-step refinement budget from push three. Matching layouts cannot isolate these effects. The [physical restart experiment](LATERAL_CONTROL.md#restoring-a-decision) tests different actions at a saved decision state.

## Independent ablations

The [physical controls](../reference/lateral/scores/ablate.json) used 12 other layouts, three per family. Every variant ran its own RGB-D feedback loop on each start. The last columns compare each variant against the full controller on this panel.

| Controller | Passes / 12 | Breaches | Planning P95 | Only variant passed | Only full passed |
|---|---:|---:|---:|---:|---:|
| Full V96 | 5 | 5 | 103.13 ms | — | — |
| Without added contacts | 4 | 4 | 85.19 ms | 1 | 2 |
| Without lateral cost | 4 | 4 | 99.79 ms | 0 | 1 |
| Without rotation cost | 3 | 6 | 94.75 ms | 0 | 2 |
| Without return cost | 5 | 4 | 92.38 ms | 1 | 1 |

Full V96 missed 100 ms on this smaller panel, with 50 planner calls. Removing the return term produced the same total passes with one fewer breach, but on different layouts. Disabling added contacts lowered P95 by 17.94 ms and cost one net pass. The largest success difference against full V96 involved two layouts. These comparisons are too small to choose a production policy.

## Four pushes without new observations

In the [open-loop audit](../reference/lateral/rollout.json), V90 and V95 start at the same observed pose and receive the same executed commands. Later commands come from the closed-loop trajectory. Of 299 starting points, 146 had at least two planned commands and two executed pushes. Franka kept the originally planned second command in only 13 of those 146 cases. None of the 34 comparable three-command sequences matched all three. This measures forecasting conditional on the actions Franka took.

| Horizon | All windows | V95 mean on all | V90 on 37 complete windows | V95 on the same 37 | V90 minus V95 on the same 37 |
|---|---:|---:|---:|---:|---:|
| 1 | 299 | 6.70° | 8.49° | 8.18° | +0.31° [−0.04, +0.66] |
| 2 | 192 | 9.59° | 12.81° | 13.02° | −0.21° [−0.62, +0.41] |
| 3 | 95 | 11.66° | 11.86° | 11.78° | +0.08° [−0.42, +0.59] |
| 4 | 37 | 12.57° | 12.64° | 12.57° | +0.07° [−0.53, +0.67] |

![Mean SO(3) errors, comparing all available forecasts and a fixed set of 37 complete four-push sequences](../reference/lateral/rollout.png)

At step four V95 had a median error of 9.35°, P95 of 36.27° and mean of **12.57° [8.66, 16.65]**. Of 37 windows, 21 fell below 10° and five exceeded 30°. The worst was [West 010](https://lhappycureall.github.io/physical-ai-simulation-lab/lateral.html?layout=west-10&push=5&term=noworld#trials) at 50.86°. For the 34 windows with contact on at least two separate pushes the mean changed from 11.30° to 11.26°. Reconstructing the nominal trajectories required 37,380 solver ticks, with zero fallback or unconverged ticks.

The [uncertainty estimates](LATERAL_WORLD.md) target 90% coverage. The measured fractions inside the angular radius were 289/299, 187/192, 94/95 and **27/37 (73.0%)** at horizons one through four. The radius was too narrow for ten of the 37 fourth-step errors. Four of the five errors above 30° occurred in just eight sequences that began with a neighbor push. This exploratory subset is small, and its layouts differ from the others. For all 190 executed commands where ranking used the angular model, the recorded first-step radius and extreme-error probability agreed with the independent forecast to within 10⁻⁶.

## Evaluation design and promotion

The [frozen protocol](../lateral_lab/robot.py) assigns 27 independent layouts to each of four previously unseen target shapes. Friction, geometry and approach direction vary together. These runs measure performance on the four families as configured. V46 ran first in each primary pair. Both controllers receive the same reset and goal, with their own observations. All comparisons use simulated Franka executions in Isaac Sim.

The [paired statistics](../lateral_lab/score.py) resample whole layouts within each family 5,000 times using seed 15137. This preserves paired actions and overlapping windows. For the common offset comparison we reapply the same membership rule in each draw. Intervals are 95% bootstrap intervals unless marked Wilson. Secondary comparisons are exploratory and do not adjust for multiple testing.

The [qualification trials](../reference/lateral/gate/results.json) used 12 separate starts on familiar shapes. Both arms passed 5/12. V96 had two breaches and V46 had three. Planning P95 was 89.80 ms for V96 and 83.54 ms for V46. V96 needed six passes to clear qualification.

The [promotion rule](LATERAL_CONTROL.md#automatic-promotion) requires all checks to pass. The candidate missed qualification, the independent 70% threshold and stable rotation, which needs at least 30 complete windows and an upper confidence limit below 10°. The [selection record](../reference/lateral/promotion.json) keeps V46 active.

## Recount the trials

The [sensor replay](../reference/lateral/scores/replay.json) covers 216 primary executions and 60 ablations. It rebuilds 1,210 decisions and 1,892 visual corrections from RGB-D frames and hand impulses. The [source manifest](../reference/lateral/scores/sources.json) covers 1,024 pushes and 644,410 physics ticks. The qualification and [physical restarts](LATERAL_CONTROL.md#restoring-a-decision) are separate.

Download the [portable review](../examples/v96-review.zip) and run these commands with Python 3.10 or newer. Use a new filename for CSV export.

```sh
python -S examples/v96-review.zip
python -S examples/v96-review.zip --csv v96-pairs.csv
```

Extract `inspect.html` from the ZIP and open it locally. The [viewer](../reference/lateral/inspect.html) can filter layouts by extra contacts offered or executed, recovery from lateral error, planner disagreement, and the terms that changed a command. The orange line follows the nominal planned trajectory.

To reproduce the mean final absolute lateral errors in millimeters from the CSV, select the last **executed** push for each arm. An early stop leaves later columns empty.

```python
import csv
from statistics import mean

with open("v96-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108
for mode in ("v46", "full"):
    errors = [abs(float(r[f"{mode}_push{r[mode+'_strokes']}_transverse_mm"])) for r in rows]
    print(mode, mean(errors))
```

The ZIP recounts outcomes, timing, conditional lateral corrections, feasible choices, forecast errors and coverage using the released tables. The [full reproduction](LATERAL_CONTROL.md#reproduction) also requires the sensor files, native solver and model checkpoints for independent estimation, action replay and interval reconstruction.
