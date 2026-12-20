# V60 · Can a five-push planner leave enough room to finish?

[Scene schedule](../budget_lab/robot.py) · [Candidate search](../budget_lab/search.py) · [Online controller](../budget_lab/planner.py) · [Physical audit](../budget_lab/score.py) · [Timing and progress](../budget_lab/score_metrics.py) · [Sensor replay](../budget_lab/score_replay.py)

**V60 cleared the search-time target but missed the placement target by nine layouts.** It passed 62/108 (57.4%) versus 67/108 (62.0%) for the frozen V46 controller. The fourth push brought both policies to 51 passes. V46 recovered 16 more trials on the last push and V60 recovered 11. The largest difference appeared in the East family, where V60 lost five previously successful layouts and gained none.

![V46 and V60 paired outcomes, progress by scene, ablations and search time](../reference/budget/franka.png)

[Summary](../reference/budget/scores/summary.json) · [108 matched trials](../reference/budget/scores/paired.json) · [Eight ablation layouts](../reference/budget/scores/ablate.json) · [Offline viewer](../reference/budget/inspect.html)

## Primary comparison

| Measure | V46 | V60 |
|---|---:|---:|
| Joint passes | 67/108 | 62/108 |
| Wilson 95% interval | 52.6–70.6% | 48.0–66.3% |
| Mean final target error | 14.91 mm | 15.60 mm |
| More than 10 mm short at the end | 22 | 31 |
| Neighbor displacement breaches | 14 | 15 |
| Online search P95 | 109.54 ms | 79.75 ms |
| Bootstrap 95% interval for P95 | 104.85–113.78 ms | 77.72–82.12 ms |
| Searches taking at least 100 ms | 34/304 | 1/301 |

V60 gained seven passes and lost twelve. Both policies passed 55 layouts and both failed 34. The change in joint success was **−4.63 percentage points** (paired 95% interval −12.04 to +2.78, two-sided exact McNemar p = 0.359). This comparison leaves uncertainty about the direction and size of the success-rate change.

V60 reduced search P95 by **29.79 ms** (paired 95% interval 24.80 to 34.98), or 27.2%. It proposed 19,070 queues across the 108 layouts versus 29,485 for V46, and simulated 1,695,000 internal ticks versus 2,511,300. The average saving per layout was 96.4 proposals (77.2 to 114.8) and 7,558 ticks (5,987 to 9,089). Most V60 searches met the deadline, with one taking 102.55 ms. These measurements cover planning only.

### How the fourth and fifth pushes changed the result

Each cell lists the count for V46 followed by V60. Every scene family contains 27 paired layouts. A lower count in the last column means fewer underpushes.

| Family | Passing after push 3 | Passing after push 4 | Final passes | Finished short |
|---|---:|---:|---:|---:|
| Low | 10 / 10 | 13 / 15 | 17 / 17 | 4 / 4 |
| High | 7 / 8 | 11 / 12 | 15 / 14 | 6 / 8 |
| West | 8 / 7 | 10 / 10 | 15 / 16 | 8 / 8 |
| East | 12 / 9 | 17 / 14 | 20 / 15 | 4 / 11 |
| Total | 37 / 34 | 51 / 51 | 67 / 62 | 22 / 31 |

On push four, V60 added 17 passes and V46 added 14. Neither lost a pass on push four or five. The fourth-checkpoint totals hid different trajectories. Both passed 46 of the same layouts and each passed five others. V60 ran a joint search with two pushes left 62 times, expanded a second layer 59 times and selected a two-command queue eight times. Only the first command was committed.

| Opportunity after an executed fourth push | V46 | V60 |
|---|---:|---:|
| Within the neighbor limit and still outside the goal | 43 | 35 |
| Of these, had a feasible forecasted hit | 21 | 13 |
| Of these, eventually passed | 16 | 11 |
| Pending and more than 10 mm short | 25 | 20 |
| Passes from those short positions | 10 | 3 |
| Still short after the last push from those positions | 9 | 13 |

There were 29 layouts where **both** policies were still pending after four pushes. On this shared subset V46 and V60 found feasible predicted hits on 14 and nine layouts and recovered eight and seven, respectively. Ten of those layouts were still more than 10 mm short under both policies. All ten received a fifth push. V46 recovered three, V60 one. The larger gap in total recoveries reflects differences in which trials reached the last push as well as differences in execution.

The final underpush rate increased by 8.33 percentage points (paired 95% interval 0.00 to 17.59). V60 picked up five new neighbor breaches on push four and one on push five, versus zero and six for V46. Looking only at the last push would hide that shift in when breaches occurred.

In East, four of the five lost passes involved a neighbor breach and one ended without a verified safe queue. East accounted for seven of the nine additional underpushes. Across all four families, 19 of V60's 31 final underpushes and 13 of V46's 22 occurred without a displacement breach. That makes recovery from a short but safe position a useful follow-up test.

Both policies also encountered [premature contact during the opening probe](BUDGET_PROBE.md) on the same eight layouts, including Low 000. The arm touched the target while descending. All eight pairs remain in the scores. None belonged to East.

For two examples, open the [offline viewer](../reference/budget/inspect.html) and select **Low 000** and **West 017**. In Low 000, V60 improved its miss from 16.58 to 11.22 mm on the final push, just outside tolerance. In West 017, V60 recovered from 34.23 to 8.58 mm while V46 ended 11.34 mm from the goal. Solid lines show measured motion. Dashed lines show the queue forecast before the selected push.

### Forecasts on the commands V60 executed

The comparison below holds each of 270 target pushes from 106 layouts fixed. Both estimates use the same command and measured settled endpoint. One of these target pushes, the last stroke on [High 007](BUDGET_VIDEO.md), had no measured hand impulse above 10⁻⁷ N·s on the target and stays in the sample.

| Mean next-pose error | Before response correction | After correction | Increase and paired 95% interval |
|---|---:|---:|---:|
| Target XY | 4.106 mm | 4.201 mm | +0.095 [−0.051, +0.235] mm |
| Target SO(3) | 5.354° | 5.655° | +0.300 [0.053, 0.547]° |

The inherited response correction worsened the one-step orientation estimate on these commands. The position change is uncertain. The [V56 analysis](TERMINAL_RESULTS.md) recorded an average orientation improvement on its own actions. Both the scene families and the executed actions changed between experiments, so those results cannot isolate the effect of geometry alone.

On the 204 commands with at least two target–neighbor onsets, orientation error rose from 5.55° to 5.85° after correction (mean increase 0.31°, 95% interval 0.03° to 0.59°). A separate comparison examines any inter-object contact on successive pushes, including pushes aimed at a neighbor. Each controller executed 129 such follow-up commands. Mean target angle error on these was 3.06° for V46 and 3.79° for V60, a difference of +0.73° (−0.07° to +1.59°). Each policy chose its own commands. Neither comparison measures a long open-loop rollout.

| Measured onsets | Predicted 0 | Predicted 1 | Predicted 2+ |
|---|---:|---:|---:|
| 0 | 33 | 8 | 4 |
| 1 | 7 | 3 | 11 |
| 2+ | 60 | 43 | 101 |

The contact classifier identified 3/21 single-onset events. Overall accuracy was 50.7% and balanced accuracy was 45.7% (95% interval 39.9% to 52.0%). Always predicting the majority class would yield 75.6% overall accuracy. The classifier often missed repeated contacts, predicting zero in 60 of the 204 cases.

## Physical ablations

Each variant ran on the same eight additional layouts. Each run included sensing, replanning and physical execution. The proposal counts cover every search in that row.

| Variant | Passes after push 4 | Final passes | Finished short | Breaches | Proposals | Search P95 |
|---|---:|---:|---:|---:|---:|---:|
| `nobudget` | 5 | 6/8 | 2 | 1 | 1,441 | 89.84 ms |
| `nopolicy` | 5 | 5/8 | 2 | 1 | 1,462 | 93.34 ms |
| `noadapt` | 4 | 5/8 | 2 | 0 | 1,443 | 92.81 ms |
| `nospeed` | 4 | 4/8 | 3 | 1 | 1,838 | 116.24 ms |
| `full` | 3 | 4/8 | 3 | 2 | 1,221 | 75.59 ms |

The full and untrimmed searches passed exactly the same four layouts. Trimming reduced pooled P95 by 40.65 ms (paired 95% interval 19.16 to 52.33), across 21 searches for `full` and 20 for `nospeed`. The outcomes still differed in detail. On ablation High 000, untrimmed search reached 3.85 mm but displaced a neighbor by 22.25 mm. Full search ended 22.65 mm from the goal with 17.03 mm peak drift.

Removing the budget term gained Low 001 and High 000 without losing a pass (exact p = 0.50). Removing the policy term or using the seed model gained only High 000. These eight trials per variant provide no clear evidence of a placement benefit from the learned terms. They are too few to rank the variants reliably. The [fixed-candidate comparison](BUDGET_CONTROL.md) asks how often each term changed a command on the primary layouts.

## Next test

Keep V46 as the active controller. Test a clearance check during probe descent on fresh layouts, then compare the same terminal planner with and without extra short-range contact options. Track how often the fourth push leaves a safe predicted finish, how often a chosen push misses contact entirely, and how often either neighbor first breaches its limit on push four. Keep the timing budget and the joint pass criterion fixed. This would separate missing contact opportunities from errors in ranking the options already present.

## Test design

In [V56](TERMINAL_RESULTS.md), both policies passed 43 layouts after four pushes, but the challenger recovered five fewer cases with its last push. V60 tests whether accounting for the remaining pushes helps on new target shapes while reducing search time.

The frozen V46 baseline and the V60 challenger get the same scheduled object poses, masses, material settings and goal on each primary layout. Each receives its own camera observations and hand impulses. The first probe counts against a five-push limit. A **joint pass** requires final target XY error at most 10 mm and displacement of both neighbors at most 20 mm from their own settled reset centers throughout the 240 Hz trace. The audit includes approach, execution, lift, parking and settling. A brief breach is irreversible. Early stops and missing estimates remain in the denominator.

Primary goals are **at least 71 joint passes on 108 layouts** (at least 65%) and **pooled search P95 strictly below 100 ms** for V60. The qualification block and the exploratory ablations are separate from the primary comparison.

| Block | Families | Layouts per family | Order on each layout | Executions |
|---|---|---:|---|---:|
| Qualification | Low, high | 4 | `v46`, `full` | 16 |
| Primary | All four | 27 | `v46`, `full` | 216 |
| Ablations | All four | 2 | `nobudget`, `nopolicy`, `noadapt`, `nospeed`, `full` | 40 |

The [qualification decision](../reference/budget/qualify/promotion.json) kept V46 active. It passed seven of eight qualification layouts versus six for the challenger. Neither breached the neighbor limit. Search P95 was 99.998 ms for V46 and 76.170 ms for the challenger. The [promotion rule](../budget_lab/promotion.py) requires a strict gain in passes as well as no additional breaches and search P95 below 100 ms. The four-family test ran both policies regardless of that decision.

| Family | Primary seed | Ablation seed | Target, near and far footprint IDs | Target friction | Lane rotation |
|---|---:|---:|---|---:|---:|
| Low | 60062 | 60072 | 71, 2, 10 | 0.182 | 0 |
| High | 60063 | 60073 | 72, 4, 54 | 0.482 | 0 |
| West | 60064 | 60074 | 73, 9, 2 | 0.262 | −0.115 rad |
| East | 60065 | 60075 | 74, 11, 4 | 0.396 | +0.115 rad |

The four target footprints lie outside the original 71-shape library up to grid rotations and reflections. The simulator supplies separate canonical RGB-D views of the three upright pieces before each group. The controller estimates their geometry from those images. The audit checks the estimates against the scheduled footprints. The known tile pitch, colors and upright tabletop setup limit the scope of shape generalization. Geometry, friction and sometimes lane angle vary together, so comparisons across groups cannot isolate one factor.

The schedule check covers 988 distinct initial center and goal combinations across the V38–V60 protocols, including 24 acquisition layouts, eight qualification layouts, 108 primary layouts and eight ablation layouts for V59–V60. It rounds XY coordinates to seven decimals in meters. A separate test checks for initial overlap between every pair of rotated tiles in the 148 new layouts.

## Interpretation

**Search and controls.** V60 trims candidate lists, scores action values and policy logits, accounts for the opportunity cost of moving a neighbor with two pushes left and proposes extra drive on the last push. It keeps five physical hypotheses for each reviewed queue. Only the first action executes before sensing again. The 20 mm acceptance criterion is measured from actual simulator states. Passing the model's forecast check cannot guarantee it.

| Controller | Intervention |
|---|---|
| `nobudget` | Remove the value-based budget term and its late obstacle penalty. Retain the separate underpush term. |
| `nopolicy` | Set the policy-logit contribution to zero. |
| `noadapt` | Use the initial learned checkpoint before the two acquisition rounds. |
| `nospeed` | Remove the V60 search trimming and use the larger review limits. |
| `full` | Apply all of the above components with the adapted checkpoint. |

**Progress.** Checkpoints after pushes three and four carry the last measured state forward for trials that stopped earlier. Gained passes minus lost passes measure the net change at each push. These changes sum to the final difference between policies. Pending trials have an executed fourth push, no prior breach and a target still outside tolerance. A final forecast counts as a possible hit when at least one reviewed, displacement-feasible candidate predicts the target within 10 mm. An absence of such forecasts does not prove physical impossibility.

**Underpush.** The longitudinal axis points from the measured reset target center toward the goal. Shortfall is the distance still to cover along that axis, set to zero for an overshoot. The underpush count requires more than 10 mm of shortfall. A lateral miss can still fail even when shortfall is zero. Shared pending subsets are descriptive because previous decisions affect membership.

**Forecasts.** Each selected target action provides a comparison of the original and corrected predictions against the same next settled pose. XY error uses millimeters. SO(3) error uses the quaternion-sign-invariant geodesic angle in degrees. These are one-step forecasts under feedback. Contact onsets count each target-neighbor channel rising above 10⁻⁷ N·s, including an active first sample in the stroke. The three onset scores classify zero, one and two or more onsets. They are cost-sensitive scores. The policy separately logs a deterministic choice over feasible finalists at evaluation time.

**Timing and uncertainty.** The primary clock covers candidate generation, model rollouts, learned inference, verification, selection and constructing the decision record. All post-probe searches count, including those rejecting every candidate. Loading, warmup, rendering, sensor processing, visual corrections and arm motion are excluded. All-call timing also includes probes and pre-search returns. Solver ticks count internal model work and differ from physical execution ticks. Workload and fixed controller order can affect timing.

Wilson intervals describe pass rates. The two-sided exact McNemar test compares discordant pairs. Paired 95% percentile intervals use 5,000 draws with seed 15137, resampling whole matched layouts **within each of the four families**, keeping 27 per family in the primary block. A statistic gets no interval if a draw lacks its required observations. The eight ablation layouts give exploratory, unadjusted comparisons.

## Audit coverage

The [recording hashes](../reference/budget/scores/sources.json) cover 528 files in the primary and ablation blocks. A second pass through the physical audit reproduced the complete summary. The [sensor replay](../reference/budget/scores/replay.json) matched all 1,121 decisions and 1,860 visual updates across 256 executions, 952 pushes and 598,420 physical ticks. A separate standard-library check reproduced the reported counts and timing percentiles from the per-layout results. Qualification is outside these totals.

All 3,624 settled object poses registered successfully. During pushes, only 3,048 of 5,580 attempted object registrations were valid, including 1,100 valid target registrations in 1,860 updates. Of 636 pushes sampled during execution, 387 received a correction. The largest correction was 9.66 mm. The combined registration and feedback time had a P95 of 24.86 ms. Replaying an update includes reproducing the decision to skip a correction if the estimate is missing.

The native contact solver recorded no fallbacks in 4,859,700 internal prediction ticks. It flagged four unconverged ticks across three searches. The V46 search on primary West 004, push two, logged two. The V60 search on primary West 020, push five, and the `nospeed` search on ablation East 000, push two, logged one each. The counters cover the whole search and do not identify which candidate triggered them. All three trials remain in the results.

## Reproduction

Python 3.10+ with its standard library can recount the published passes, transitions, underpush, workload, latency, onset confusion matrices and replay totals from the score files. The optional CSV contains one row per primary pair. Give it an unused filename.

```powershell
python -m budget_lab.score_report reference/budget
python -m budget_lab.score_report reference/budget --csv v60-pairs.csv
```

Full verification requires the captures, frozen checkpoints, numerical Python dependencies and native CPU verifier. The score checks calibration, pose registration, material readbacks, robot joints, contact impulses, solver counts, candidate costs and controller selection. The replay independently regenerates each action and adaptive visual update from the recorded observations. This cannot reproduce the original wall-clock timing.

```powershell
python -m unittest discover -s tests -p 'test_budget_score*.py'
python -m budget_lab.score reference/budget
python -m budget_lab.score_replay reference/budget
python -m budget_lab.score_figure reference/budget
```

For inspection of one layout, append `--block paired --split west --case 0` to the replay command. To score fresh recordings, point the score and replay commands to a separate root containing all eight primary and ablation folders, and use `--publish` once for each in that order. Both commands refuse to replace existing reports.

## Related evidence

* The [fixed-candidate ablation](BUDGET_CONTROL.md) removes individual score terms while keeping each reviewed pool fixed. It measures how often a ranking change alters the first command. The independently executed ablations above measure physical outcomes.
* The [shared probe audit](BUDGET_PROBE.md) examines the contact and clearance of the opening action common to both controllers. The primary score retains those trials, including failures before any learned action.
* The [camera and replay guide](BUDGET_VIDEO.md) identifies the recorded views and the visualizations reconstructed from state traces. The [reproduction guide](BUDGET_REPRODUCE.md) covers acquisition and the lightweight review package.
* The [physical branch study](BUDGET_BRANCH.md) and [learning report](BUDGET_LEARNING.md) document the prior execution experience and model updates that preceded this test.
