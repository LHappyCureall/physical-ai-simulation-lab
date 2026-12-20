# V56 · Can the fourth push leave a better fifth push?

[Scene schedule](../terminal_lab/robot.py) · [Backward search](../terminal_lab/backward.py) · [Controller](../terminal_lab/planner.py) · [Evaluation](../terminal_lab/score.py) · [Terminal statistics](../terminal_lab/score_terminal.py) · [Replay](../terminal_lab/score_replay.py)

**V56 met the latency target and finished two passes short of the placement target.** It passed 58/108 layouts (53.7%) against 63/108 (58.3%) for the frozen V46 policy. The two controllers had the same pass count after four pushes. On the fifth, V46 recovered 20 cases and V56 recovered 15. Neither lost a previous pass. The experiment supports retaining V46 while investigating which fourth-push contacts leave enough room to finish.

[Primary scores](../reference/terminal/scores/paired.json) · [Ablations](../reference/terminal/scores/ablate.json) · [Summary](../reference/terminal/scores/summary.json) · [Recording hashes](../reference/terminal/scores/sources.json) · [Offline viewer](../reference/terminal/inspect.html)

![Paired success, fifth-push recoveries, independent ablations and online search latency](../reference/terminal/franka.png)

[Watch the four films](TERMINAL_VIDEO.md) · [Contact score interventions](TERMINAL_CONTRIBUTION.md) · [Friction exchange](TERMINAL_TRANSFER.md) · [Training and promotion](TERMINAL_LEARNING.md) · [Reproduction guide](TERMINAL_REPRODUCE.md)

**Scope of transfer.** The six evaluation footprints are outside the V55 training and validation scenes. Target IDs 9 and 13 belong to the historical held-out catalog and differ from the earlier V38–V52 placement target. This is a transfer test within the same family of connected tile solids. Each scene provides a canonical RGB-D shape scan before control. The planner receives estimated poses and inferred footprints, with mass and friction hidden. Both scene families use the same tabletop, camera setup and robot. The [crossed experiment](TERMINAL_TRANSFER.md) reuses 16 layouts and varies only the assigned target friction.

## Primary comparison

| Measure | V46 | V56 |
|---|---:|---:|
| Joint passes | 63/108 | 58/108 |
| Wilson 95% interval | 48.9–67.2% | 44.3–62.8% |
| Low / high scene passes out of 54 each | 28 / 35 | 27 / 31 |
| Final target within 10 mm | 65 | 59 |
| Neighbor limit breaches | 12 | 15 |
| Mean final goal error | 16.35 mm | 16.75 mm |
| Final target more than 10 mm short along the goal line | 18 | 26 |
| Pooled search P95 | 108.36 ms | 112.48 ms |
| Layout-bootstrap 95% interval for P95 | 105.03–119.00 ms | 107.30–119.22 ms |
| Searches at or above 120 ms | 8/308 | 9/308 |

V56 gained six layouts and lost eleven. Both policies passed 52 layouts and both failed 39. The change in joint success was **−4.63 percentage points** (paired 95% interval −12.04 to +2.78, exact McNemar p = 0.332). This interval includes both a decline and a small gain. Search P95 rose by 4.12 ms (−5.05 to +8.25 ms).

### Where the last push helped

| Stage | V46 | V56 |
|---|---:|---:|
| Passing at the fourth checkpoint, including early stops | 43/108 | 43/108 |
| Executed a fourth push, safe and still outside the goal | 47 | 45 |
| Of these, a feasible forecast reached the goal on push five | 23 | 20 |
| Of these, recovered by the end | 20 | 15 |
| Of these pending trials, more than 10 mm short along the goal line | 21 | 22 |
| Passes from those short positions | 11 | 6 |
| New neighbor breaches on push five across all trials | 2 | 3 |

The fourth-checkpoint totals conceal different trajectories. At that checkpoint, 34 layouts passed under both policies and nine more passed only under each policy. There were also 34 layouts on which both policies executed the fourth push and remained safe but outside the goal. Among those same 34 layouts, V46 and V56 found feasible predicted hits in 15 and 14 cases and recovered 13 and 11, respectively. Across all 108 layouts, the change in the fraction rescued on push five was −4.63 points (95% interval −12.96 to +2.78).

V56 started 63 joint searches with two pushes left. Of these, 61 expanded a second layer and 21 selected a two-command queue. The second command could change after sensing. Across the 11 passes lost relative to V46, five involved a neighbor breach, four ended without a feasible predicted hit, and two missed after a predicted hit. The largest recovery gap appeared in the high scene family. Among pending trials more than 10 mm short, V56 recovered 1/9 and V46 recovered 5/8. These small subsets motivate a test of final-push reachability from short positions.

In the [offline viewer](../reference/terminal/inspect.html), **Low 013** shows V56 recovering from a fourth-checkpoint miss of 29.55 mm to finish 1.19 mm from the goal. **High 028** shows why both constraints matter. V56 finished closer to the goal than V46 (6.49 versus 7.35 mm) but displaced a neighbor by 20.31 mm, failing the trial. Download and open the file locally to compare every push. The solid path follows measured motion and the dashed line shows the proposed queue.

### Forecast quality on the same actions

The learned score changed the winning queue on 54 searches and the first command on 44. To isolate the forecast correction from action selection, the table below compares the two predictions for each of 269 target pushes actually executed by V56 over 103 layouts. All registered a hand impulse on the target.

| Mean error | Before correction | After correction | Reduction and paired 95% interval |
|---|---:|---:|---:|
| Target XY | 4.297 mm | 4.358 mm | −0.061 [−0.205, +0.090] mm |
| Target SO(3) | 7.283° | 6.980° | +0.303 [0.029, 0.594]° |
| Target SO(3) on 191 pushes with 2+ onsets | 7.814° | 7.499° | +0.314 [0.029, 0.627]° |

The corrected one-step rotation forecast improved on these executed pushes. The XY change is uncertain. This comparison concerns the next settled pose under visual feedback. When each policy executed its own sequence, the mean target rotation error on consecutive-contact pushes was 3.679° for V46 (135 pushes) and 3.988° for V56 (132 pushes). The estimated change of +0.308° had a paired 95% interval from −0.914° to +1.778°. These two tests answer different questions because the policies can choose different actions.

| Measured onsets | Predicted 0 | Predicted 1 | Predicted 2+ | Recall |
|---|---:|---:|---:|---:|
| 0 | 35 | 4 | 1 | 87.5% |
| 1 | 17 | 12 | 9 | 31.6% |
| 2+ | 63 | 42 | 86 | 45.0% |

Balanced accuracy was 54.7% (95% interval 48.0–61.4%). Overall accuracy was 49.4%, below the 71.0% obtained by always choosing the majority class, 2+. The model identified 12 of 38 single-onset pushes and made 58 single-onset predictions, yielding 20.7% precision. Of 191 pushes with repeated onsets, 63 received the highest score for zero onsets. These cases are useful for checking whether the controller underestimated collision costs near the neighbor displacement limit.

### Separate ablations

| Controller | Passing through push 4 | Final passes | Neighbor breaches | Search P95 |
|---|---:|---:|---:|---:|
| No backward search | 1 | 2/8 | 3 | 113.55 ms |
| No onset cost | 2 | 3/8 | 2 | 105.91 ms |
| Uniform onset training | 1 | 2/8 | 1 | 108.24 ms |
| Frozen V51 response | 2 | 2/8 | 1 | 105.09 ms |
| V56 full | 1 | 2/8 | 2 | 107.75 ms |

Removing the onset cost added one pass on these eight layouts. The full and frozen-response variants tied in total passes but traded one success each. Every comparison against full had exact paired p = 1.00. This small block cannot establish which component is preferable.

## Test design

V52 had six more passes than V46 at the fourth checkpoint, then recovered eight fewer cases on the final push. [That experiment](CONTINUAL_RESULTS.md) motivates the V56 question. Here, the frozen V46 policy and the V56 challenger each start with the same scheduled poses, goal and material settings on every paired layout. Both receive their own RGB-D observations and hand impulses. Both have at most five pushes, including the initial probe.

**Joint success** requires a final target center within 10 mm of the goal in XY and both neighbors within 20 mm of their own settled reset centers at every 240 Hz tick. Approach, pushing, lift, parking and settling all count. A breach is irreversible. Early stops and lost poses stay in the denominator. The primary targets are at least **60/108 passes** (at least 55%) and pooled search P95 **strictly below 120 ms** for V56.

| Block | Low / high seeds | Layouts per scene family | Order at each reset | Trials |
|---|---|---:|---|---:|
| Qualification | 55092 / 55093 | 4 | `v46`, `full` | 16 |
| Primary | 56062 / 56063 | 54 | `v46`, `full` | 216 |
| Separate ablations | 56072 / 56073 | 4 | `noback`, `noonset`, `uniform`, `noupdate`, `full` | 40 |

The [qualification rule](../terminal_lab/promotion.py) uses eight separate layouts with validation geometries. It requires more joint passes, no additional breaches and search P95 below 120 ms. V56 passed 2/8 with no breaches and a P95 of 109.72 ms. V46 passed 4/8 with one breach and a P95 of 121.89 ms. The [recorded decision](../reference/terminal/qualify/promotion.json) kept V46 active because V56 did not improve the pass count. The primary comparison evaluates both policies regardless of this earlier decision. The published primary and ablation scores cover 256 executions and exclude qualification.

The primary and ablation blocks use two scene families. The target friction is 0.173 in the low group and 0.493 in the high group. The respective target, near-neighbor and far-neighbor [footprint IDs](../unified_lab/shapes.py) are (9, 54, 10) and (13, 2, 4). These targets differ from the target in the V38–V52 placement tables. Geometry and friction change together, so group differences cannot isolate a friction effect. The layout audit compares 840 combinations of scheduled initial XY centers and goals across V38–V56, rounded to seven decimals in meters. It includes exploration, validation and qualification.

## How to interpret the measurements

**Terminal control.** With two strokes left, the controller samples candidate target positions from which a final contact could reach the goal. The forward search checks a second stroke at the predicted orientation and neighbor locations. The controller reviews shortlisted queues under five material hypotheses, preserves their physical neighbor veto, executes only the first command and observes again. The backward proposal supplies a planning heuristic. A missing reviewed hit cannot prove that a task is physically impossible.

**Checkpoints.** After a stop, the last measured state carries forward. Passes at four plus recoveries on push five minus lost passes give the final total. This identity holds for both controllers over all layouts. A separate pending subset includes only trials with an executed fourth push, no breach through that push and a target still outside tolerance. A possible hit means at least one feasible finalist predicts the next settled target inside 10 mm. The overlap of pending layouts for both policies is descriptive because both policies have already acted.

**Contact events.** On a selected target push, each target-neighbor channel registers a new onset when its recorded impulse magnitude rises above 10⁻⁷ N·s. An active first sample counts once in that stroke. Two neighbors activating simultaneously count twice. The classes are zero, one and two or more onsets. The [classifier](../terminal_lab/onset.py) produces cost-sensitive scores. A score of 0.8 cannot be interpreted as a calibrated 80% probability. The confusion matrix uses the highest score. Balanced accuracy averages recall across all three classes. The squared score loss sums squared deviations from the one-hot outcome before averaging over selected target pushes.

**Motion estimates.** The same-action comparison holds each executed V56 target command fixed and compares the original forecast and its learned correction against the next settled simulator state. It includes actions that did not touch the target. XY error is Euclidean distance in millimeters and rotation error is the quaternion-sign-invariant SO(3) geodesic angle in degrees. Consecutive-contact results concern any inter-object contact on both the current push and the previous push. This differs from multiple onsets during a single push.

**Ablations.** The `noback` controller disables the terminal search strategy. The `noonset` controller records onset scores while setting their cost to zero. The `uniform` controller uses an onset ensemble trained without class balancing. The `noupdate` controller uses the frozen V51 response weights. All use the same [visual feedback rule](../passage_lab/servo.py). Results from eight ablation layouts are exploratory and comparisons are unadjusted.

**Uncertainty and timing.** Wilson intervals describe individual pass rates. A two-sided exact McNemar test compares discordant passes. The paired 95% percentile intervals use 5,000 bootstrap draws with seed 15137, resampling complete layouts within scene family. Every draw retains the variable number of pushes in both trials. An interval is omitted if any draw has no applicable observations. The planner clock includes search, inference, verification and logging, including searches that reject all candidates. It excludes loading, warmup, pre-search returns, probing, image capture, visual servo corrections and arm movement. The all-call series includes probes and pre-search returns. Machine load and controller order can affect timing.

## Audit coverage

The [RGB-D replay](../reference/terminal/scores/replay.json) reproduced **1,124 planner decisions and 1,807 visual updates** from 256 test executions. The telemetry covered 982 pushes and 617,663 physics ticks. All four canonical scans matched the scheduled tile positions. At the settled decision frames, registration returned all 3,714 object poses. During motion the estimator returned a valid target pose in 1,119 of 1,807 updates. The replay also checked the controller's responses to missing estimates.

Across the prediction model's 6,201,720 internal solver ticks, three recorded nonconvergence and none triggered fallback. These counters refer to model calculations within searches. All physical trials remain in the results. A second full scoring run reproduced the published summary exactly. An independent standard-library check confirmed the paired counts, last-push transitions, classification totals, P95 and replay coverage.

## Reproduction

The standard-library check uses Python 3.10+ to recount paired passes, fourth-to-fifth transitions, contact classification, search latency and replay totals directly from the score tables. An optional CSV contains one record per layout on the primary block. Choose an unused filename.

```powershell
python -m terminal_lab.score_report reference/terminal
python -m terminal_lab.score_report reference/terminal --csv v56-pairs.csv
```

The full audit uses the recorded captures, frozen checkpoints, native CPU verifier and numerical Python environment. It validates the scene schedule, canonical RGB-D scans, checkpoint hashes, material readbacks, joint and tool telemetry, contacts, pose registration, proposal counts, candidate selection and adaptive sampling. The controller replay receives calibrated scans, RGB-D observations, the goal and previous hand impulses. Recorded simulator states provide physical outcomes. The replay checks planning and visual updates independently of the original wall clock.

```powershell
python -m unittest discover -s tests -p 'test_terminal_score*.py'
python -m terminal_lab.score reference/terminal
python -m terminal_lab.score_replay reference/terminal
python -m terminal_lab.score_figure reference/terminal
```

For a single pair, append `--block paired --split low --case 0` to the replay command. For new recordings use a separate root, complete both scene families in both test blocks and run the score and replay commands with `--publish` once each, in that order. Publication refuses to overwrite the existing reports.
