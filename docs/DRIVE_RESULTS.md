# V80 · Can Franka predict whether one more push will be enough?

[Controller](DRIVE_CONTROL.md) · [Dynamics](DRIVE_WORLD.md) · [Learning](DRIVE_LEARNING.md) · [Scoring](../drive_lab/score.py) · [Videos](DRIVE_VIDEO.md)

**Franka predicted that 39 of 40 unfinished placements were still within reach. It rescued 13.** The later physics review offered a sharper distinction. In 13 cases it identified a feasible final push predicted to finish inside the goal, and 12 of those passed.

| Primary test | V80 result | 95% interval | Target met? |
|---|---:|---:|---|
| Joint success | 54/108 (50.00%) | 40.73–59.27% | No. Reaching 65% required 17 more passes. |
| All-call planner P95 | 93.33 ms on 469 calls | 88.50–99.83 ms | Yes. One call lasted 4.04 seconds. |
| Mean four-step SO(3) error | 14.80° on 28 sequences | 9.08–21.88° | No. The target was below 10°. |

[Explore the paired runs](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) · [Offline viewer](../reference/drive/inspect.html) · [Summary](../reference/drive/scores/summary.json) · [Reproduce the study](DRIVE_REPRODUCE.md)

![Paired joint passes across the 108 main layouts, physical component tests and planning time distributions including the slowest call](../reference/drive/franka.png)

## Where did the passes go?

The [108 matched pairs](../reference/drive/scores/paired.json) gave 57 passes for the frozen V46 controller (52.78%, Wilson interval 43.43–61.94%). Both controllers passed 41 layouts and both failed 38. Only V80 passed 13, and only V46 passed 16. The difference of **−2.78 percentage points** had a 95% paired interval of −12.96 to +7.41 points and an exact McNemar p-value of 0.711. These data leave the direction of the effect uncertain.

| Placement checkpoint | V46 | V80 |
|---|---:|---:|
| Joint passes through push three | 31 | 22 |
| Joint passes through push four | 52 | 41 |
| Outside the goal after four pushes with no drift breach | 30 | 40 |
| Of these, a feasible fifth forecast inside the goal | 8 | 13 |
| Joint passes recovered on push five | 5 | 13 |
| Final passes | 57 | 54 |
| Layouts with a neighbor more than 20 mm from reset | 24 | 17 |
| Final forward shortfall over 10 mm without a breach | 14 | 29 |

V80 had 11 fewer passes by push four. It recovered eight more on the last push, leaving a gap of three. The largest remaining deficit came from East. V80 had seven fewer drift breaches overall, but more than twice as many targets finished more than 10 mm short without a breach. Both policies retained all earlier passes.

The 40 unfinished, unbreached V80 layouts and 30 V46 layouts overlap on 20 tasks. V80 recovered four of those 20 and V46 recovered two. Each arm reached its own state before the final decision, so this comparison cannot isolate final-push skill at a common pose.

### From predicted reach to an actual placement

V80 issued 61 fourth pushes. Recomputing the predicted remaining distance from the next RGB-D frame changed it by 0.48 mm on average in absolute value. The classification crossed 10 mm once, on [Low 000](../reference/drive/paired/low/full-000.json), from 9.35 to 20.71 mm. Even perfect agreement on this estimate would not guarantee that a safe command could be found.

Among the 40 layouts still pending, [East 012](../reference/drive/paired/east/full-012.json) was the only one predicted to be outside the travel limit. The controller stopped at the fifth call without an admissible contact. Of the other 39, the search returned no feasible command in 11, leaving **28 executed fifth pushes**. Of the 15 pushes that failed, 12 lacked a feasible forecast inside the goal, one missed despite such a forecast and two breached the neighbor limit.

[West 001](../reference/drive/paired/west/full-001.json) passed with 8.40 mm of error even though the closest forecast was 10.22 mm. [West 015](../reference/drive/paired/west/full-015.json) went the other way. Its fifth forecast was 5.83 mm from the goal and the target finished 23.49 mm away. A useful next experiment would train the fourth-push estimate to predict whether the fifth search can supply a safe, accurate command.

## Which terms changed a command?

![Counts of first-command changes after each intervention and mean change in orientation error from V74 to V78](../reference/drive/ranking.png)

Of 304 searches after the probe, 281 issued a command. The [offline reranking](../drive_lab/score_protocol.py) kept those candidate sets and feasibility flags fixed. The largest individual effect came from the V77 travel cost. Removing it changed 26 commands, including 13 changes to the intended body.

| Change to the recorded ranking | Different queues | Different first commands | Different intended bodies | Layouts with a different command |
|---|---:|---:|---:|---:|
| Remove V77 travel cost | 26 | 26 | 13 | 25 |
| Remove the complete world update | 24 | 20 | 4 | 19 |
| Remove travel cost and world update together | 38 | 34 | 13 | 33 |
| Replace V78 spin update with V74 | 0 | 0 | 0 | 0 |
| Remove V79 costs | 10 | 9 | 1 | 9 |
| Remove risk cost | 17 | 17 | 3 | 17 |

**Switching back to V74 preserved all 281 commands.** The full world update includes a position correction inherited from V74. The V78 addition changes orientation while preserving position. Comparing these rows distinguishes the effect of the full pose model from the additional spin estimate. The interventions overlap, and their counts cannot be added to predict the joint effect.

V77 generated 3,618 inverse-travel proposals. A reviewed command matched one of them in 27 searches, with a feasible match in 18. Franka issued a matching command 11 times. In the High family, none of the 828 proposals matched the first command of a reviewed queue. Matching requires identical command values and the same intended body. It does not track candidates modified during local refinement.

The [interactive review](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) lets you inspect how the first command changes. Only the original winner was executed in the main study. The separate component tests below include physical executions under altered policies.

## Contact and planning time

The 108 opening probes under V80 had no recorded early contact. The frozen comparator had 17. The two controllers each contacted a neighbor once while descending on a later push.

* In [V46 High 010](../reference/drive/paired/high/v46-010.json), the fourth push made contact with the first neighbor before the sweep and accumulated 2.516 N·s during descent.
* In [V80 West 018](../reference/drive/paired/west/full-018.json), the fourth push targeted the second neighbor. The gap estimated from the previous image was 6.584 mm, above the 6 mm screening threshold. Descent still produced 0.199 N·s.

These impulses are measurements in simulation. A positive clearance estimate cannot guarantee a contact-free descent.

The new filter removed 458 of 20,635 raw candidates before GPU screening. The GPU retained 6,902 of the 20,177 survivors. All 281 executed post-probe V80 commands had estimated gaps of at least 6 mm, with a minimum of 6.062 mm. V46 had ten below that threshold among 285 later pushes. Its one descent contact came at a predicted gap of 3.478 mm.

V80 changed 24 opening probes. Each of the 17 V46 early contacts occurred on descent with an accumulated opening impulse above 5 N·s. The largest was 143.34 N·s in [High 021](../reference/drive/paired/high/v46-021.json), compared with a V80 maximum of 0.504 N·s. Excluding those 17 matched pairs as a sensitivity check leaves 48/91 V46 passes and 47/91 V80 passes. The primary result includes every pair.

| Family | V46 passes | V80 passes | V46 all-call P95 | V80 all-call P95 |
|---|---:|---:|---:|---:|
| Low | 12 | 14 | 95.97 ms | 92.03 ms |
| High | 12 | 11 | 95.59 ms | 71.77 ms |
| West | 18 | 17 | 96.77 ms | 87.83 ms |
| East | 15 | 12 | 97.16 ms | 102.86 ms |
| All | 57 | 54 | 96.88 ms | 93.33 ms |

The full controller met the 100 ms target when pooling every call. The East family exceeded that threshold. Search-only P95 was 100.52 ms across 304 V80 searches and 100.44 ms across 290 V46 searches. The 39 fifth searches under V80 had a P95 of 84.14 ms. Their V46 counterparts had a P95 of 96.61 ms across 32 searches.

The V80 call count includes 108 probes, 57 stops before search, 23 rejected searches and 281 accepted searches. The reduction in overall P95 was 3.55 ms (95% paired interval −3.47 to +9.06 ms). Sixteen V80 calls lasted at least 100 ms, including 15 on the third or fourth push. The longest took **4,036.06 ms** on push three of [West 009](../reference/drive/paired/west/full-009.json). The recording does not identify a cause. The graph shows the full range with a logarithmic scale above 150 ms. All timing statistics include the outlier.

## Did the spin correction help?

![SO(3) errors over all available command sequences and the same 28 four-push sequences, with paired bootstrap intervals](../reference/drive/rollout.png)

The [open-loop replay](../reference/drive/rollout.json) compares three estimates for the same commands. The nominal estimate uses the earlier corrected verifier. V74 adds its pose update. V78 preserves V74 translation and changes the predicted spin. The figure compares the nominal and V78 paths. The table also shows the frozen V74 control.

| Pushes ahead | Windows | Layouts | SO(3) nominal → V74 → V78 | Yaw nominal → V78 | XY nominal → V78 |
|---:|---:|---:|---:|---:|---:|
| 1 | 281 | 106 | 4.77° → 4.78° → 4.80° | 4.76° → 4.80° | 3.63 → 3.99 mm |
| 2 | 175 | 86 | 7.42° → 7.31° → 7.16° | 7.42° → 7.16° | 5.99 → 6.21 mm |
| 3 | 89 | 61 | 11.41° → 11.27° → 10.98° | 11.41° → 10.98° | 8.64 → 8.71 mm |
| 4 | 28 | 28 | 15.11° → 15.10° → 14.80° | 15.11° → 14.80° | 11.09 → 10.78 mm |

V78 reduced mean angular error relative to V74 by 0.15° after two pushes (95% interval 0.02–0.28°) and 0.28° after three (0.08–0.48°). At four pushes the reduction was 0.30° (−0.05 to +0.65°). The one-step estimate worsened by 0.02°. These are separate exploratory intervals. The four-step result remains uncertain, and no revised first command resulted from the spin update alone.

On the same 28 complete sequences, every one included contact with a neighbor on at least two pushes. V78 mean SO(3) error rose from 5.53° after the first push to 8.67°, 12.98° and 14.80°. The four-step median was 10.96°, P95 was 48.21°, and 13 of 28 endpoints were below 10°. The largest error was 81.39° on West 015. Even omitting it would leave a mean of 12.34°.

Every window matched its stored plan on the first command. Fourteen matched through the second, and none through the third. In [West 026](../reference/drive/paired/west/full-026.json) the four-step angular error was 39.20°, yet closed-loop control placed the target 8.59 mm from the goal with 16.94 mm of peak drift.

## Physical component tests

The [five controllers](../reference/drive/scores/ablate.json) ran on 12 separate matched layouts, three per family. The risk intervention changes both the initial filter and later penalty. All modes kept the original physics veto.

| Intervention | Joint passes | Breaches | Calls | All-call P95 | Search P95 |
|---|---:|---:|---:|---:|---:|
| No V77 travel | 6/12 | 2 | 51 | 99.36 ms | 102.29 ms |
| No world update | 7/12 | 0 | 49 | 96.99 ms | 99.91 ms |
| No V79 costs | 6/12 | 0 | 48 | 90.03 ms | 96.54 ms |
| No V80 guard | 5/12 | 1 | 51 | 103.59 ms | 108.33 ms |
| Full | 6/12 | 3 | 51 | 106.98 ms | 108.08 ms |

Removing V77 travel or V79 costs preserved exactly the same six passes. Removing the world update gained [High 000](../reference/drive/ablate/high/noworld-000.json). Disabling the guard also gained that layout, while losing High 002 and West 000. No mode recorded a post-probe descent contact here. Every exact McNemar comparison with the full controller gave p = 1. With at most three discordant pairs per comparison, the study cannot establish a reliable gain or equivalence.

## Study design

Each [layout](../drive_lab/robot.py) starts with one target and two neighbors. The arm has five pushes including the opening probe. **A pass requires both** a final target XY error at most 10 mm and a displacement of at most 20 mm for each neighbor at every physics tick. The displacement is measured from that neighbor's settled starting center, including descent, sweep, retraction, parking and settling at 240 Hz. A return inside the limit cannot erase an earlier breach.

| Primary measurement | Target | Population |
|---|---:|---|
| Joint success | At least 65%, with a 70% stretch goal | 108 matched layouts, requiring 71 and 76 passes respectively |
| Planner P95 | Below 100 ms | Every V80 call, including probes, rejected queues and stops before search |
| Mean four-step SO(3) error | Below 10° | All V80 executions with four issued post-probe actions |

The planner clock covers candidate generation, GPU screening and transfers, physics verification, model inference and selection. Warm-up, RGB-D acquisition, registration, servo feedback and arm motion sit outside that clock. The measured wall times depend on hardware, run order and concurrent load. The threshold for a missed deadline is 100 ms or more.

### What was held out?

Two rounds of [exploration](DRIVE_LEARNING.md) each used 16 new layouts. A further 12 layouts supported qualification before the main study. The [registry](../drive_lab/robot.py) checks 1,806 layouts from V38 through V80 for repeated starting XY centers and goals at seven decimal places in meters. The [reset tests](../tests/test_drive_score.py) check that all rotated object pairs start without overlap on each of the 164 new layouts.

| Family | Primary seed | Component seed | Target and neighbor IDs | Target friction | Lane angle |
|---|---:|---:|---|---:|---:|
| Low | 80062 | 80072 | 91, 2, 10 | 0.198 | 0 |
| High | 80063 | 80073 | 92, 4, 54 | 0.462 | 0 |
| West | 80064 | 80074 | 93, 9, 2 | 0.278 | −0.130 rad |
| East | 80065 | 80075 | 94, 11, 4 | 0.392 | +0.130 rad |

Each family contributes 27 primary pairs and three separate component layouts. All four target footprints differ from the earlier 91 shapes even under grid rotations and reflections. Material, shape and direction vary together across families. The test therefore cannot isolate friction alone. A calibrated RGB-D scan before each family, colored objects, known tile sizes and a level support surface limit generalization to real objects.

V46 runs first and V80 second. Each execution gets its own reset, camera measurements and hand impulses. Within each pair, scheduled poses, physical properties and goals match. The component experiment uses the first five rows of the table below, in order, on separate resets.

### Why V46 stayed active

The [qualification test](../reference/drive/qualify/promotion.json) used 12 separate layouts. V46 passed eight. V80 passed seven, lost the only discordant pair and had two neighbor breaches against one for V46. Under the [promotion rule](../drive_lab/promotion.py), the uniform-prior posterior probability that V80 wins more than half of discordant pairs was 25%, below the required 80%.

V80 cleared the opening-probe and overall timing checks. Its two fifth searches had a P95 of 60.60 ms, below the deadline but short of the minimum of three searches. The probability, success, drift and sample-size checks kept **V46 active** before the independent study. Both frozen controllers still ran on all 108 new layouts.

### What does each intervention change?

| Intervention | Closed-loop experiment | Ranking on the same candidates |
|---|---|---|
| `noreach` | Disable V77 inverse proposals and travel cost. Keep the V79 probability estimate. | Remove the travel cost. All reviewed proposals stay in the pool. |
| `noworld` | Disable the full V78 correction including its frozen V74 core. Retain the earlier corrected verifier. | Recompute every dependent term from those earlier poses. |
| `nolearn` | Remove the V79 return, policy and success-probability charges, including a hand-coded obstacle cost. | Remove the same three charges. |
| `norisk` | Remove the new descent filter and final risk cost. Keep the original physics veto. | Remove the final risk cost. The earlier screening still determines the candidate pool. |
| `full` | Run the complete V80 controller. | Reconstruct the original queue scores and winner. |
| `bare` | Offline only | Disable both V77 and the complete V78 update. |
| `v74` | Offline only | Replace only the V78 spin correction with the frozen V74 checkpoint, preserving target translation. |

For each [reranking](../drive_lab/score.py), the audit restores the path and costs after the earlier response correction. It recomputes all later predictions, learned values and charges, keeping the recorded commands, physics feasibility and candidate order fixed. The lowest cost among feasible queues wins, with ties broken by review order. Two queues can begin with an identical first command and then diverge. We report first-command changes separately because only the first command is issued before replanning. A different offline winner supplies no measurement of that alternative's outcome.

### Can the fifth push still succeed?

A layout is **pending** after four executed pushes when the target remains outside its goal and neither neighbor has breached. The first forecast of final travel comes before push four. V77 uses the predicted first settled pose to trace candidate follow-up directions and estimates the smallest residual using its [learned travel law](../drive_lab/backward.py). A residual of at most 10 mm counts as within reach. After execution, the audit repeats the estimate using the next valid RGB-D pose and the same material hypothesis. This second estimate checks sensitivity to pose error. It does not establish physical feasibility.

A separate forecast uses the candidates actually verified during the fifth search. A predicted hit requires a feasible queue ending within 10 mm. Actual recovery requires the measured joint pass. This distinction separates the earlier reach estimate, later command availability and final execution.

### Contact and orientation

An early contact is a hand impulse above 10⁻⁷ N·s on any body before horizontal motion starts. For each later descent the checker measures contact directly during that phase and independently computes the hand's smallest separating-axis gap to any scanned tile from the preceding RGB-D pose. The new 6 mm filter applies to initial candidates. If every candidate falls short, the controller keeps the largest gap. Refinement can add commands later. The recorded gap is a geometric estimate in simulation.

The [forecast replay](../drive_lab/score_rollout.py) starts from each recorded RGB-D pose after the probe and holds the initial material estimate and previous hand impulse fixed. It supplies the commands Franka actually received without feeding later observations into the prediction. Those later commands were chosen under feedback in the original run. The comparison measures dynamics conditional on those commands. It does not evaluate an open-loop policy.

Both [V74 and V78](DRIVE_WORLD.md) receive identical nominal predictions, scanned geometry and commands. The audit checks the embedded V74 parameters against the original checkpoint. The reference is the measured settled pose at each stroke boundary. SO(3) error is the shortest geodesic angle and ignores quaternion sign. Yaw uses the shorter rotation about the vertical. A repeated-contact window has target–neighbor contact onset on at least two distinct pushes.

Wilson intervals describe pass rates. An exact two-sided McNemar test compares discordant outcomes. The 95% percentile intervals use 5,000 bootstrap samples with seed 15137. Each sample resamples whole layouts within family, preserving matched arms, calls and overlapping forecast windows. P95 is computed from the pooled calls in each draw. Empty subsets have no estimate.

## Audit coverage

The [input inventory](../reference/drive/scores/sources.json) binds 568 files. The [sensor replay](../reference/drive/scores/replay.json) checked 276 executions, including 216 primary runs and 60 component runs. They cover 1,189 planning decisions, 990 pushes and 622,901 physics ticks.

All 3,798 settled object poses registered. During motion the target registered in 1,113 of 1,842 updates. Feedback changed 378 of 613 sampled strokes. One of 359 updates at 7.5 Hz exceeded its nominal period. All 1,483 updates at 15 Hz stayed within theirs.

The online verifier took 4,206,720 internal ticks. V46 recorded one unconverged evaluation at Low 008 and three at West 012, all on push two. Fallback occurred at V46 East 020 push five and in the component test without V77 travel at High 002 push four. These counts cover candidates and do not identify the executed command. The separate open-loop replay on V80 primary runs recorded 34,380 nominal ticks without fallback or convergence failure.

## Recheck the study

The first command uses Python 3.10 or newer with its standard library. Full physical and sensor checks require the [analysis environment](../CONTRIBUTING.md), the native verifier and PyTorch. CUDA is required to reproduce the recorded GPU screening path.

```sh
python -m drive_lab.score_report reference/drive
python -m drive_lab.score reference/drive
python -m drive_lab.score_replay reference/drive
python -m drive_lab.score_rollout reference/drive
python -m unittest discover -s tests -p "test_drive_score.py"
```

Use `--csv pairs.csv` on the first command to export a new file with the 108 paired rows. Columns ending in `call_1_ms` through `call_5_ms` include calls that issued no action. The push-specific `gap_mm`, `descent` and `residual_mm` fields separate estimated clearance, measured contact and predicted remaining distance. A blank intervention result means no command was issued at that step.

For one recorded decision sequence, append `--block paired --split west --case 0 --mode full` to the sensor replay command. For a fresh dataset, run the physical audit with `--publish` before publishing the two replays. They refuse to overwrite prior evidence. Generate the figures and offline page with `python -m drive_lab.score_figure ROOT`.
