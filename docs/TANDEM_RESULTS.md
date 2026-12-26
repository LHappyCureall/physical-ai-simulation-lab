# V100 · Did changing the second push help Franka?

[Explore the trials](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html#trials) · [Watch the films](TANDEM_VIDEO.md) · [Controller](TANDEM_CONTROL.md) · [Scores](../reference/tandem/scores/summary.json) · [Recount the trials](#recount-the-trials)

**V100 passed 65 of 108 independent layouts (60.19%). V46 passed 67 (62.04%).** The new controller reduced mean peak neighbor drift by 1.39 mm, but 22 placements still missed the goal after consuming the five-push budget within the drift limit. Planning P95 reached 103.58 ms. The [automatic promotion check](TANDEM_CONTROL.md#automatic-promotion) kept V46 active.

The new ranking changed the second command on just **four of 106 executed second pushes** when evaluated on the same set of candidates. All four had the same pass or fail outcome as their V46 partner. One change is particularly informative. In [East 010](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=east-10&push=2&term=nojoint#trials) the planner switched from the target to a neighbor. Peak drift fell from 27.64 to 17.78 mm, but the target still finished 25.19 mm from the goal. The model had assigned that command only a 14.5% chance of success. In the [recorded decision](../reference/tandem/second-push.json), removing the drift reserve alone restores the target push. Removing the learned second-push terms alone keeps the neighbor push.

## Joint outcomes on the same starts

Both controllers passed 57 layouts and both failed 33. V100 alone passed eight and V46 alone passed ten. The paired difference was −1.85 percentage points, with a 95% interval of [−9.26, +5.56] and two-sided exact McNemar *p* = 0.815. The data leave the direction of the success-rate change uncertain. Crossing 70% required 76 successes.

| Measured outcome | V46 | V100 |
|---|---:|---:|
| Pass rate with Wilson interval | 62.04% [52.62, 70.63] | 60.19% [50.76, 68.91] |
| Target ended within 10 mm | 69 | 67 |
| Within 10 mm but breached neighbor limit | 2 | 2 |
| Any neighbor exceeded 20 mm | 21 | 18 |
| Stopped early within drift limit and missed | 2 | 3 |
| All five pushes used within drift limit and missed | 18 | 22 |

![V100 and V46 on 108 matched layouts, with fifth-push outcomes, separate controls and measured planning times](../reference/tandem/franka.png)

Each family contributed 27 starts. V100 gained four net passes in Low (20 → 24), lost two in High (22 → 20), lost one in West (11 → 10) and lost three in East (14 → 11). In Low, drift breaches fell from five to one. In High they rose from four to six.

| Means in mm | V46 | V100 | Reduction with 95% interval |
|---|---:|---:|---:|
| Peak drift across neighbors | 16.69 | 15.29 | +1.39 [0.06, 2.88] |
| Absolute longitudinal error | 8.89 | 8.84 | +0.05 [−3.08, 3.36] |
| Absolute lateral error | 8.27 | 8.19 | +0.08 [−1.34, 1.41] |
| Final target distance | 13.89 | 13.58 | +0.30 [−2.72, 3.50] |

![Final target errors in both axes, all-tick drift failures and evidence of second-command changes](../reference/tandem/joint.png)

To check whether the three errors tended to fall together, we counted changes of at least 1 mm in either absolute goal error or peak drift. On 23 layouts one or more fell and none rose by that much. On 21 the reverse occurred. On **52 layouts some improved while others worsened**. All three changes were under 1 mm on 12 starts. The 1 mm threshold is a descriptive comparison. The physical pass criterion uses the full 10 mm target disk and each neighbor’s 20 mm path limit.

## Which actions did the model change?

The [decision audit](../tandem_lab/score.py) repeats the scoring on every feasible queue from the exact observation seen by V100. Two queues can start with the same command, so counting changed queue indices overstates changes in executed actions.

| Costs removed on that fixed pool | Changed queues at push two | Changed commands at push two | Changed commands across all 307 issued searches |
|---|---:|---:|---:|
| All adjustments to the original cost | 9 | 4 | 24 |
| V100 joint and new return costs together | 10 | 4 | 18 |
| Joint probability, geometry and drift terms | 8 | 2 | 16 |
| V98 rotation risk | 0 | 0 | 4 |
| New return term | 2 | 1 | 1 |

**Why only four changes?** Of 106 second pushes, 99 had at least two distinct feasible first commands. Only 16 offered a choice between the target and a neighbor. On the 99 with alternatives, the median original cost gap to the cheapest different command was 10.31 mm. The median range of the recorded adjustments across feasible queues was 4.41 mm. On 72 of the 99, even moving the largest observed cost advantage to the runner-up could not close the original gap.

The [cost bounds](../tandem_lab/planner.py) also set an absolute limit. Across two proposals the joint head can contribute at most 6 mm of separation, the return head 4 mm and angular risk 2 mm. Geometry and drift can add 5 and 6 mm respectively. In 31 pools the original gap exceeded the resulting **23 mm** bound. All four switches occurred at gaps below 0.90 mm. These are scores in equivalent millimeters. They do not measure actual target motion.

Rows overlap because terms interact. The four push-two changes include [High 006](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=high-6&push=2&term=nojoint#trials), where removing the joint terms reverses the first command. Both controllers passed. The final target error was 4.77 mm under V46 and 2.89 mm under V100. In [High 018](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=high-18&push=2&term=nolearn#trials), removing only the new return term changes the command, and again both passed. The other cases were High 000 and East 010.

Of the 106 paired starts with a second push in both runs, the two controllers issued different second commands in **51 pairs** by a threshold of 1 mm at either endpoint or one physics tick of duration. All four local changes above were among those 51. Independent observations can alter the candidate pool even with identical cost weights. None of the eight V100-only successes changed the selected command by rescoring at any stage. Two used an added V94 contact. Of the ten V46-only successes, one had a reranked command in V100, on push four after the trajectories had diverged on push two. These comparisons cannot separate a cost change from a difference in available actions. The [physical restarts](TANDEM_CONTROL.md#physical-restarts) test individual alternatives from a shared saved state.

### Predicting the outcome at push two

V100 executed a second command in 106 of 108 trials. High 005 and West 022 stopped after the probe. Both count as failures in the main result. On the 106 issued commands the model predicted an average pass probability of 62.38% and the measured fraction was 61.32%. The Brier score, the mean squared error of those probabilities, was 0.1541. The agreement of the two averages alone cannot establish calibration across difficulty levels.

The predicted final absolute longitudinal and lateral errors had mean absolute errors of 5.03 and 5.06 mm. The corresponding error for peak drift was 3.90 mm. The discounted return had a mean observed value of 0.356 and a prediction MAE of 0.505. These scores evaluate the actions selected by the planner. See the [learning audit](TANDEM_LEARNING.md) for comparisons with earlier training stages.

### Timing and the rotation-cost shortcut

| Planner calls | V46 | V100 |
|---|---:|---:|
| Total calls | 480 | 482 |
| Calls taking at least 100 ms | 21 | 30 |
| All-call P95 with 95% interval | 97.71 ms [93.34, 101.20] | 103.58 ms [98.37, 113.84] |
| Push-two search P95 | 104.81 ms | 118.00 ms |
| Push-three search P95 | 98.09 ms | 112.51 ms |
| Push-four search P95 | 85.94 ms | 94.08 ms |
| Push-five search P95 | 96.30 ms | 97.31 ms |

V100 used 108 probes, 307 accepted searches, three rejected searches and 64 stop decisions. All-call P95 rose by 5.87 ms [0.14, 14.87]. Seventeen of the 30 slow calls came from push two and 11 from push three.

Out of 295 decisions eligible for V98, the planner skipped 115 angular evaluations. The angular cost is capped at ±1 mm, so a gap above 2 mm between the cheapest two feasible queues guarantees the winner cannot flip. The [controller](../tandem_lab/planner.py) checks this for the complete ranking and each relevant reduced ranking. Of 102 eligible decisions on push two, 55 met this condition. The independent replay checks the shortcut on each pool. Its frequency does not establish how much wall time it saved.

## Independent ablations

The [control panel](../reference/tandem/scores/ablate.json) uses 12 further layouts, three per family, with fresh physical executions for each variant. The last two columns count exclusive successes relative to full V100 on the same 12 starts.

| Intervention | Passes / 12 | Breaches | Planning P95 | Variant alone | Full alone |
|---|---:|---:|---:|---:|---:|
| Full V100 | 5 | 1 | 92.91 ms | — | — |
| Original ranking on push two | 5 | 3 | 103.96 ms | 1 | 1 |
| Remove joint, geometry and drift costs | 7 | 1 | 108.74 ms | 2 | 0 |
| Remove angular cost | 6 | 1 | 104.75 ms | 1 | 0 |
| Remove new return cost | 6 | 1 | 119.37 ms | 1 | 0 |

The best count was seven with the joint costs removed. All four reduced variants passed the same East 000 ablation layout where full V100 failed. None of the corresponding cost removals changed the first command at any recorded decision on the full trajectory for that layout. On such a small panel, execution variability can dominate the apparent differences. These layouts are separate from the 108 primary pairs.

## Four steps without new measurements

The [forecast audit](../reference/tandem/rollout.json) gives V95 and V98 the same starting observation and the same subsequent actions from the V100 execution. The predictions use no intervening camera frames. Franka replanned during execution. Of 154 windows where both the initial plan and the trial contained at least two commands, 13 kept the original second command. None of 33 comparable three-command prefixes matched. These forecasts test the dynamics along the executed actions.

| Horizon | All windows | V98 mean on all | V95 on the same 41 complete windows | V98 on those 41 | V95 minus V98 on those 41 |
|---|---:|---:|---:|---:|---:|
| 1 | 307 | 6.05° | 9.24° | 9.27° | −0.03° [−0.16, +0.10] |
| 2 | 201 | 7.85° | 10.83° | 10.75° | +0.07° [−0.08, +0.22] |
| 3 | 106 | 9.87° | 11.94° | 11.96° | −0.01° [−0.17, +0.13] |
| 4 | 41 | 12.63° | 12.64° | 12.63° | +0.01° [−0.19, +0.20] |

![Mean target orientation error with bootstrap intervals for all available forecasts and the same 41 complete four-push sequences](../reference/tandem/rollout.png)

The four-step V98 mean was **12.63° [9.15, 16.44]**. The median was 7.72° and P95 reached 37.02°. Twenty-four of 41 errors fell below 10°, five exceeded 30°, and [Low 007](https://lhappycureall.github.io/physical-ai-simulation-lab/tandem.html?layout=low-7&push=5&term=noworld#trials) reached 61.61°. On the 37 complete sequences with contacts on at least two pushes, the mean went from 12.02° to 12.03°. The solver completed 39,300 ticks without fallback or convergence failures.

At step four the [nominal 90% angular intervals](TANDEM_WORLD.md) covered 34/41 V95 errors and 38/41 V98 errors. Mean radius increased from 23.08° to 32.54°. Wider intervals captured more errors while point accuracy barely moved. All 180 first-step radii and tail probabilities used online matched the independently rebuilt forecasts to within 10⁻⁶.

The [qualification trials](../reference/tandem/gate/results.json) had cleared the first check on 12 other starts, with seven passes per controller. On the independent panel, V100 missed the success threshold, the strict improvement over V46 and the planning deadline. The rotation test required a 95% upper limit below 10° with at least 30 complete windows. The [selection record](../reference/tandem/promotion.json) retains V46.

## How the tests were run

In each [paired layout](../reference/tandem/scores/paired.json), V46 ran first. V100 then started from the same assigned reset and goal. The two controllers acquired independent RGB-D measurements. Each had up to five actions including a common probe. The target had to end within 10 mm of its goal, and **neither neighbor could move more than 20 mm from its own reset center at any physics tick**. We measured the target in the plane and checked the neighbors at 240 Hz during the entire trial, including retraction and settling.

Each [test family](../tandem_lab/robot.py) contributed 27 primary layouts and three separate ablation layouts. The four target shapes were held out, including rotated and reflected equivalents. Shape, friction and approach direction vary together. Comparisons across families therefore mix several effects. A failed early stop remains a failure, and a neighbor that returns inside the limit still counts as a breach.

The [paired analysis](../tandem_lab/score.py) resamples whole layouts within families 5,000 times, using seed 15137. This keeps both executions and all overlapping prediction windows together. Intervals are 95% bootstrap intervals unless labeled Wilson. Subgroup comparisons are exploratory. The reported timings include proposal generation, solver verification and ranking, along with probes, rejected searches and stop decisions. They exclude sensor acquisition and arm movement.

The [sensor replay](../reference/tandem/scores/replay.json) covers 216 primary runs and 60 ablation runs, reconstructing 1,225 decisions and 1,978 visual corrections from recorded RGB-D and hand impulses. The [recordings](../reference/tandem/scores/sources.json) cover 1,045 pushes and 656,677 physics ticks. Qualification and the physical restarts are separate.

## Recount the trials

The [offline review](../examples/v100-review.zip) works with the Python standard library, version 3.10 or newer. For CSV export choose a new filename.

```sh
python -S examples/v100-review.zip
python -S examples/v100-review.zip --csv v100-pairs.csv
```

Extract `inspect.html` and open it locally to step through individual pushes. Filter on a changed second command, a change of contacted body or a breach after reaching the disk. Each filter that removes a cost reranks the recorded candidates on the same observation.

This example recounts joint passes from the distances, classifies paired changes and checks the second-push probability forecast from the exported CSV.

```python
from collections import Counter
import csv
from statistics import mean, median

with open("v100-pairs.csv", encoding="utf8", newline="") as source:
    rows = list(csv.DictReader(source))
assert len(rows) == len({(r["family"], r["case"]) for r in rows}) == 108
for arm in ("v46", "full"):
    passes = sum(float(r[arm+"_final_mm"]) <= 10 and float(r[arm+"_peak_mm"]) <= 20 for r in rows)
    print(arm, passes)
print(Counter(r["joint_change"] for r in rows))
issued = [r for r in rows if r["full_forecast_pass_probability"]]
print("Changed second command", sum(r["changed_second"] == "True" for r in issued))
print("Brier score", mean((float(r["full_forecast_pass_probability"]) -
                           (r["full_success"] == "True"))**2 for r in issued))
choices = [r for r in issued if r["full_second_base_gap_mm"]]
gaps = [float(r["full_second_base_gap_mm"]) for r in choices]
spans = [float(r["full_second_adjustment_span_mm"]) for r in choices]
print("Distinct alternatives", len(choices), median(gaps), median(spans))
print("Gap exceeds observed range", sum(a > b for a, b in zip(gaps, spans)))
```

The ZIP verifies released statistics from per-trial data. Rebuilding command rankings from raw observations, rerunning the solver and resampling intervals require the [full reproduction](TANDEM_CONTROL.md#reproduction).
