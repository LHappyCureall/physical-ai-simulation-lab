# V68 · Can a different fourth push make the last one easier?

[Schedule](../fork_lab/robot.py) · [Search](../fork_lab/search.py) · [Franka controller](../fork_lab/planner.py) · [Physical audit](../fork_lab/score.py) · [Open-loop replay](../fork_lab/score_rollout.py) · [Films](FORK_VIDEO.md)

**V68 passed 63 of 108 layouts (58.33%).** It finished eight passes short of the 65% goal. All 49 fifth-push searches took less than 100 ms. The fourth push now accounts for every deadline miss.

[Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v68-review.zip) · [Summary](../reference/fork/scores/summary.json) · [Reproduce the study](FORK_REPRODUCE.md)

![Franka joint success, passes after four pushes, ablation outcomes and fifth-push search latency](../reference/fork/franka.png)

## The last push recovered more layouts

| Primary test | V46 | V68 |
|---|---:|---:|
| Joint passes after three pushes | 25 | 19 |
| Joint passes after four pushes | 47 | 38 |
| Still outside the goal after four pushes without a breach | 45 | 47 |
| Of these, a feasible candidate predicted a hit | 16 | 27 |
| Recovered on push five | 13 | 25 |
| Final joint passes | 60/108 | 63/108 |
| Final shortfall above 10 mm along the goal direction | 29 | 27 |
| Neighbor drift exceeded 20 mm at any time | 14 | 20 |
| Contact before the opening sweep | 4 | 0 |

The [paired results](../reference/fork/scores/paired.json) include 51 layouts both controllers passed, 36 both failed, 12 V68 alone passed and nine V46 alone passed. Success rose from 55.56% (95% Wilson interval 46.15–64.58%) to 58.33% (48.91–67.19%). The paired gain of **2.78 percentage points** has a 95% interval of −5.56 to +11.11 points (exact McNemar p = 0.664). The evidence remains compatible with both an improvement and a decline.

**Why 25 recoveries yielded only three additional passes.** V68 had nine fewer passes at push four. All earlier passes survived, so the 12 extra recoveries offset that deficit. V68 recovered 23 of the 27 pending cases with a predicted hit and two of the remaining 20. Among the 28 layouts where both controllers still needed help after four pushes, V46 recovered nine and V68 ten. The robots reached different poses even on these matched layouts. The aggregate recovery counts alone cannot identify the effect of the final action.

**What failed.** V68 revised 22 opening probes and avoided all four early contacts seen under V46. Of its 45 failures, 19 had already breached the drift limit by push four and four had stopped before completing it without a breach. The remaining 22 consisted of 16 misses without a predicted hit, three misses despite one, two searches with no feasible action and one new drift breach. Improving the final contact alone cannot repair an earlier breach.

## Where the computation went

| Search | V46 calls | V46 P95, ms | V68 calls | V68 P95, ms |
|---|---:|---:|---:|---:|
| Push four | 70 | 99.34 | 73 | 125.54 |
| Push five | 44 | 117.84 | 49 | **70.77** |
| All post-probe searches | 319 | 118.65 | 323 | 109.39 |

The fifth-push P95 fell by 47.07 ms (paired 95% interval 32.54–63.37 ms). The V68 estimate had a 95% interval of 64.27–84.15 ms. The slowest fifth search took 85.04 ms. V68 reviewed 185 terminal plans and spent 236,340 verifier ticks across these searches. V46 reviewed 259 plans and spent 415,740 ticks. V68 exceeded 100 ms on **28 of 73 fourth-push searches**. The pooled P95 still exceeded the budget.

The 49 V68 searches produced 47 executed fifth pushes. Two pending searches found no feasible command. Two other searches began outside the 47 pending cases. In [Low 000](../reference/fork/paired/low/full-000.json), the target already lay 9.99 mm from its goal. In [High 007](../reference/fork/paired/high/full-007.json), a neighbor had already crossed the limit on push three. The online controller uses sensed poses. The scorer records the entire simulated trajectory.

### Three layouts to inspect

Use **Scene** and **Pair** in the [offline viewer](../reference/fork/inspect.html), then move the slider from push four to five.

| Layout | What the final search saw | What happened |
|---|---|---|
| [High 017](../reference/fork/paired/high/full-017.json) | Best predicted miss of 5.65 mm | Franka reduced a 14.42 mm miss to 6.68 mm. Peak neighbor drift stayed at 14.49 mm. |
| [West 005](../reference/fork/paired/west/full-005.json) | Best predicted miss of 12.11 mm | The robot passed by a narrow margin, finishing 9.69 mm from the goal with 19.52 mm peak drift. |
| [East 018](../reference/fork/paired/east/full-018.json) | Best predicted miss of 6.41 mm | The last push reduced the miss from 41.98 to 12.17 mm but drove neighbor drift to 21.35 mm. |

## Which scores changed a command?

Holding the observed state, reviewed candidates, forecasts and feasibility mask fixed, removing the access charge changed **10 of 71** executed fourth commands. All ten layouts passed with V68 and eight also passed with V46. This is a selected subset. The alternate commands were never executed in this comparison.

Removing the V67 return, policy and reachability network contributions while keeping the hand-coded charge for moving an obstacle changed 10 of 317 executed post-probe commands. Removing the reachability score alone changed two. These counts need not add up because several terms can favor the same action. See the [controller analysis](FORK_CONTROL.md) and [learning audit](FORK_LEARNING.md) for how the scores enter the planner.

## Component tests on 12 new layouts

| Intervention | Joint passes | Breaches | Fifth searches | Fifth P95, ms | All-search P95, ms |
|---|---:|---:|---:|---:|---:|
| Prior branch search, no access charge | 7 | 2 | 4 | 67.78 | 94.34 |
| No V66 yaw update | 6 | 4 | 6 | 67.97 | 105.17 |
| No V67 learned cost terms | 6 | 2 | 5 | 70.89 | 112.68 |
| Seed checkpoint | 5 | 1 | 7 | 71.20 | 117.37 |
| V68 full | 4 | 2 | 6 | 62.83 | 109.96 |

The [component tests](../reference/fork/scores/ablate.json) gave every alternative more passes than the full controller. On each comparison the full controller had zero exclusive wins. The largest difference came from reverting to the earlier branch search. The three discordant pairs all favored `nofork` (exact paired p = 0.25). On Low 000, High 001 and High 002 the runs had already diverged **before push four**. The respective target errors after push three were 63.72, 58.82 and 57.15 mm for `full` versus 61.39, 46.81 and 94.57 mm for `nofork`. These separate executions cannot isolate the fourth-push intervention.

## Open-loop yaw error

![Yaw error before and after the correction for all available windows and the 47 complete four-step windows](../reference/fork/rollout.png)

The [action replay](../reference/fork/rollout.json) found little one-step benefit from the [V66 correction](FORK_ROTATION.md). Mean yaw error went from 5.44° to 5.40° over 317 post-probe windows. Across 47 four-step windows the correction **increased** mean error from 13.40° to 14.20° (increase 0.80°, paired 95% interval 0.36–1.24°). Among the 41 with contact on at least two pushes, mean four-step error rose from 12.01° to 12.83°. These findings favor testing a correction trained on consecutive actions before promoting this model.

Only 14 recorded commands were followed by exactly the same next command as their original plan. No plan matched the actual sequence for three consecutive commands. The replay therefore supplies the later issued actions and keeps the model state independent of subsequent feedback.

## Study design

In [V64](CLEARANCE_RESULTS.md), all 35 fifth-push searches found a contact that satisfied the predicted neighbor constraint. Only 11 found one predicted to reach the goal. The fifth-push search P95 was 109.37 ms. V68 spends more work on the fourth push, where the arm can still choose a different approach, and shortens the search on the final push.

**A joint pass** requires the target center to finish within 10 mm of its goal in XY. Both neighboring objects must stay within 20 mm of their own settled starting centers at every 240 Hz tick, including approach, lift and settling. The first probe is one of at most five pushes. Every scheduled trial counts, including perception failures and early stops. At least 71 of 108 layouts must pass to reach 65%. Reaching 70% requires 76.

| Stage | Layouts | Policies per layout | Executions |
|---|---:|---:|---:|
| [Alternative fourth pushes](FORK_BRANCH.md) on older failures | 13 prior histories | 2 | 26 |
| Exploration round 1 | 16 | 1 | 16 |
| Exploration round 2 | 16 | 1 | 16 |
| Qualification | 12 | 2 | 24 |
| Primary test | 108 | 2 | 216 |
| Component tests | 12 | 5 | 60 |

The [independence check](../fork_lab/robot.py) compares the three initial XY centers and target goal across the V38–V68 protocols at seven decimal places in meters. All 1,314 layouts are distinct. The [reset tests](../tests/test_fork_score.py) also check each pair of rotated footprints in the 164 new layouts for initial overlap. Forks of earlier failures add no new independent layouts. Neither the primary test nor the component tests supply training examples or determine promotion.

| Family | Primary seed | Component seed | Target and neighbor IDs | Target friction | Lane rotation |
|---|---:|---:|---|---:|---:|
| Low | 68062 | 68072 | 79, 2, 10 | 0.193 | 0 |
| High | 68063 | 68073 | 80, 4, 54 | 0.471 | 0 |
| West | 68064 | 68074 | 81, 9, 2 | 0.272 | −0.135 rad |
| East | 68065 | 68075 | 82, 11, 4 | 0.394 | +0.135 rad |

Each family has 27 primary pairs and three additional layouts for component tests. The target shapes differ from the previous 79 even under grid rotations and reflections. A separate RGB-D scan supplies each footprint before a family begins. Object cues, known tile dimensions and upright tabletop poses limit generalization. The families vary geometry, friction and sometimes lane direction together. They cannot isolate an individual material or shape effect.

### How selection was frozen

Both V67 exploration updates passed the retention checks ([round one](../reference/fork/learning/round1/training.json), [round two](../reference/fork/learning/round2/training.json)). The controller faced an additional [qualification test](../reference/fork/qualify/promotion.json) before primary evaluation. V46 passed 7/12 and V68 passed 8/12. Both had one breach. Early contacts fell from three to zero. Each ran four fifth searches, with P95 of 112.02 ms for V46 and 65.12 ms for V68.

Only three pairs had different outcomes. V68 won two and lost one. Under the [gate's uniform prior](../fork_lab/promotion.py), the posterior probability that V68 would win more than half the discordant pairs was 68.75%. That fell below the 80% threshold. **V46 remained active.** The primary test still ran both policies on separate resets of the same scheduled scene, always V46 first. Each run used its own images, visual feedback and contact readings.

The five component runs execute in a fixed order on each separate layout.

| Mode | Intervention |
|---|---|
| `nofork` | Keep the earlier V64 fourth-push search and remove the new charge for access to a fifth contact. |
| `norotation` | Disable the V66 yaw update while retaining the earlier V56 pose correction. |
| `nolearn` | Remove the V67 budget, policy and reachability cost terms. The budget term includes a hand-coded charge for moving a neighbor. Earlier learned models remain active. |
| `noadapt` | Use the seed network from before both exploration rounds. |
| `full` | Run the new planner and the retained round-two network. |

### How to read the timing and uncertainty

* The **fifth-push P95** uses every horizon search with one push left, including rejections. Calls that returned before search, probes, startup, warm-up, rendering, image processing, visual servo work and arm motion are outside this clock. A layout without a fifth search contributes no timing sample. A search at exactly 100 ms misses the deadline.
* Pooled P95 uses all post-probe searches, so its denominator is larger. The latencies describe this machine and workload. Fixed run order and concurrent jobs can affect wall time.
* Wilson intervals describe pass rates. The paired success test is two-sided exact McNemar. Percentile intervals use 5,000 paired bootstrap draws with seed 15137, sampling whole layouts within families and keeping every associated search or window. Timing differences use V46 minus V68. Pass-rate differences use V68 minus V46. Draws containing no qualifying search or window cannot estimate its statistic, so the archive records their exclusion through the count of valid draws.
* A pending layout is outside the goal after four executed pushes with no breach. A predicted hit means at least one retained feasible path ends within 10 mm. Feasibility requires the predicted peak displacement to satisfy the guard across five material hypotheses. The controller executes only the first command of a queue before sensing again.

### Replaying consecutive actions

Each [open-loop window](../fork_lab/score_rollout.py) starts at a decision after the opening probe. Starting from the recorded RGB-D estimate and initial scan, the verifier uses the central lane of the current material posterior and the previous push's hand impulse. Both forecasts receive the same sequence of commands actually issued in the recording. No subsequent observation, contact measurement or simulator pose updates the model inside the window.

The original run chose later commands using feedback. This makes the exercise a test of **dynamics conditional on a known action sequence**. It cannot measure how well a planner would have chosen those actions at the beginning of the window. The checker compares every shared command prefix against the recorded prediction. It then scores each simulated endpoint against the measured settled pose, including any effect of within-push servo adjustments.

Yaw error uses the shorter angle around the vertical axis. The accompanying SO(3) error measures the full orientation difference. The comparison retains the V56 correction in both forecasts and adds only the [V66 angular update](../fork_lab/rotation.py) to the second. The repeated-contact subset requires target–neighbor contact onsets in at least two different pushes within the window. A second analysis follows the same complete four-push sequences at every horizon to separate changing sample composition from error growth.

## Audit coverage

The [recording hashes](../reference/fork/scores/sources.json) identify 568 input files. The [sensor replay](../reference/fork/scores/replay.json) reproduced 1,240 planner decisions across all 276 primary and component executions. These covered 1,080 pushes and 678,731 physics ticks. All 4,068 settled object registrations were valid. During motion, 1,298 of 2,127 visual updates returned a valid target pose. Servo corrections changed 464 of 727 sampled pushes.

The online verifier recorded 5,808,000 internal prediction ticks with no fallback. One numerical solve missed convergence while reviewing the second push of [West 002 under V68](../reference/fork/paired/west/full-002.json). The audit retained this execution. The independent open-loop replay of the primary V68 trajectories recorded no convergence failures over 41,520 prediction ticks.

## Recheck the study

From a full checkout, the first command only requires Python 3.10 or newer. The physical audit and replays use the [analysis environment](../CONTRIBUTING.md) and the native C++ verifier.

```sh
python -m fork_lab.score_report reference/fork
python -m fork_lab.score reference/fork
python -m fork_lab.score_replay reference/fork
python -m fork_lab.score_rollout reference/fork
python -m unittest discover -s tests -p "test_fork_score.py"
```

Use `--csv pairs.csv` with a fresh filename on the first command to export one row per layout. The columns ending in `fifth_ms`, `fifth_feasible` and `best_fifth_mm` distinguish a missing search, a search with no feasible candidate and a search with a feasible forecast outside the goal. Use `--block paired --split west --case 0 --mode full` on the sensor replay to inspect one recording.

For a new study in a fresh root, append `--publish` once to the physical scorer and then to each replay. Publication refuses to overwrite existing score files. Run `python -m fork_lab.score_figure ROOT` afterward to create both figures and the offline pair viewer.
