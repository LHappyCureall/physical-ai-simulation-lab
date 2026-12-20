# V64 · From a clear approach to the last push

[Scene schedule](../clearance_lab/robot.py) · [Probe](../clearance_lab/probe.py) · [Adaptive search](../clearance_lab/search.py) · [Policy](../clearance_lab/planner.py) · [Physical audit](../clearance_lab/score.py) · [Sensor replay](../clearance_lab/score_replay.py)

**V64 met the planning deadline and finished seven successes short of the task goal.** In Isaac Sim, the Franka completed 64 of 108 layouts with each controller. V64 avoided all six premature probe contacts seen with V46 and led by five successes after push four. V46 made up the difference on push five.

[Explore all 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/#clearance) · [Offline viewer](../reference/clearance/inspect.html) · [Videos](CLEARANCE_VIDEO.md) · [Reproduction guide](CLEARANCE_REPRODUCE.md) · [Score summary](../reference/clearance/scores/summary.json)

![Paired success, early contacts, fifth-push recoveries, five ablation arms and search latency](../reference/clearance/franka.png)

## Where the controllers differed

| Main test | V46 | V64 |
|---|---:|---:|
| Joint passes after three pushes | 31 | 33 |
| Joint passes after four pushes | 49 | 54 |
| Recovered on push five | 15 | 10 |
| Final joint passes | 64/108 | 64/108 |
| Neighbor limit exceeded at any time | 19 | 18 |
| Final shortfall over 10 mm along the goal direction | 30 | 30 |
| Search calls | 291 | 306 |
| Search P95, ms (95% interval) | 121.33 (115.26–124.28) | 93.33 (88.22–98.96) |

The [matched outcomes](../reference/clearance/scores/paired.json) include 55 joint passes by both controllers, 35 failures by both and nine wins each. Both rates were **59.26%** (Wilson 95% interval 49.83–68.05%). The paired difference was 0 percentage points (95% interval −7.41 to +7.41, exact McNemar p = 1.00). The experiment does not establish equivalence.

### The opening and the finish tell different stories

* **Opening.** V64 changed 25 of 108 probes. The six layouts with early V46 contact were among those 25. On these six layouts V46 passed five and V64 passed four. Clearing the approach solves a local problem. The rest of the episode still depends on how far the objects move.
* **Fifth-push options.** Among layouts still outside the goal with no breach after four executed pushes, a feasible plan predicted a hit on **20/34** with V46 and **11/35** with V64. V64 recovered nine of those eleven, plus one of the other 24. The controller would need better fifth-push options or earlier moves that leave the arm a better approach.
* **Different starting states.** The two policies both needed a fifth push on 20 matched layouts. Each recovered six. In the remaining pending cases, V46 recovered 9/14 and V64 recovered 4/15. These subsets are determined by prior actions. Even on the same layout the robots can enter push five in different poses.

Two follow-up checks help interpret these counts. In a [paired stress test](CLEARANCE_STRESS.md) on eight historical failures, all eight unguarded probes made early contact and all eight guarded probes reached the target without early contact. In a [last-push crossover](CLEARANCE_CONTROL.md), the planners agreed on whether a predicted hit was available on 69 of 70 recorded four-push histories. The crossover measured forecasts only. Neither check adds new layouts to the primary score.

Open the viewer and select any of these [recorded pairs](../reference/clearance/paired) to inspect the final approach.

| Layout | Observation |
|---|---|
| [High 026](../reference/clearance/paired/high/full-026.json) | V64 extended the initial clearance from 4.61 to 8.58 mm. The final push reduced the miss from 14.61 to 9.95 mm, with peak neighbor drift of 15.22 mm. |
| [East 002](../reference/clearance/paired/east/full-002.json) | V64 raised the estimated clearance from 0.77 to 8.77 mm and avoided early contact. The best final prediction still missed by 20.25 mm. The target finished 19.78 mm away. V46 passed. |
| [East 008](../reference/clearance/paired/east/full-008.json) | The best V64 forecast was 10.22 mm. Franka reached 9.74 mm. This is the one V64 recovery without a predicted hit. |

### Why more contacts did not secure more finishes

The 35 V64 searches on push five generated 3,499 proposals. The [controller](CLEARANCE_CONTROL.md) reviewed 234 plans and retained 215 within the predicted neighbor limit. **All 35 searches found a feasible action.** In 24 searches even the most accurate feasible forecast put the target outside the goal. Whenever a feasible finalist did predict a hit, the controller selected one. The challenge here was finding an effective action while respecting the drift limit. Among the 25 unrecovered cases, 20 missed without a predicted hit, four crossed the neighbor limit and one missed despite a predicted hit.

The [probe audit](CLEARANCE_PROBE.md) provides a separate check of contact timing and geometry. Across the whole first push, the number of target impulses of at least 1 N·s dropped from six to zero, and the number of target displacements below 10 mm dropped from two to zero. Later, V64 still finished more than 10 mm short on **17 of the 26** goal misses that stayed within the neighbor limit.

### What the learned model changed

| V64 push | Searches | Extra contact rays | Executed | Mean predicted success | Actual final passes | Brier score | Search P95, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 108 | 0 | 107 | 56.7% | 64/107 | 0.152 | 77.78 |
| 3 | 100 | 0 | 99 | 57.3% | 62/99 | 0.097 | 82.74 |
| 4 | 63 | 580 | 60 | 48.8% | 33/60 | 0.104 | 92.80 |
| 5 | 35 | 704 | 35 | 23.5% | 10/35 | 0.072 | 109.37 |

**The reachability term changed zero first commands.** The [ranking audit](../clearance_lab/score_shadow.py) held observations, feasible candidates, physics forecasts and all unrelated costs fixed at each of 301 executed post-probe decisions. Removing the value term changed two commands. Removing the policy term changed five. Removing all three learned terms together changed eight. Replacing the deployed weights with the rejected second-round candidate changed four commands across four layouts. None of those four changed the body contacted. The [per-action comparison](../reference/clearance/ranking.json) records the selected indices. These changes say nothing about the outcome of an unexecuted action.

For 280 target-directed actions in 107 layouts, mean orientation error rose from 5.26° to 5.63° when applying the learned pose correction to the same action. The increase was 0.37° (paired 95% interval 0.06–0.68°). For the 212 actions with multiple contact onsets the change was 4.73° to 5.15°. This isolates a weakness of the correction on the sampled actions. A cross-controller comparison would confound the predictor with the distribution of actions each controller chose.

**Latency depends on the push.** Pooled search P95 dropped by 28.00 ms (95% interval 19.85–33.45 ms). V64 used 1.81 million verifier ticks compared with V46's 2.48 million. Nine V64 searches reached or exceeded 100 ms. Seven of those occurred on the last push. The last push alone exceeded the P95 budget. Including all 482 V64 planner calls gave a P95 of 88.23 ms.

### Component tests on 12 separate layouts

| Intervention | Joint passes | Breaches | Early contacts | Full only / alternate only | Search P95, ms |
|---|---:|---:|---:|---:|---:|
| Original probe | 6 | 3 | 3 | 4 / 3 | 90.30 |
| No expansion | 5 | 2 | 0 | 2 / 0 | 75.27 |
| No reachability score | 6 | 1 | 0 | 2 / 1 | 82.28 |
| Seed checkpoint | 7 | 2 | 0 | 2 / 2 | 73.50 |
| V64 full | 7 | 4 | 0 | — | 76.24 |

The [ablation traces](../reference/clearance/scores/ablate.json) show two extra passes and two extra breaches with expansion. The exact paired success test against no expansion gives p = 0.50. The identical seed and full checkpoints disagreed on four layouts. This variability and the small sample preclude attributing the one-pass difference against the no-reach controller to its score. On the 35 post-probe actions executed by the full controller in this block, all five fixed-candidate interventions in the ranking audit preserved every first command.

## Study design

In [V60](BUDGET_CONTROL.md) both controllers had 51 joint passes after four pushes. The challenger rescued 11 more and V46 rescued 16. The [V60 probe audit](BUDGET_PROBE.md) also found premature contact in both runs of eight matched layouts. V64 tests whether a geometry check on the opening probe, a broader set of terminal contacts and an estimate of eventual success help on new shapes.

**A joint pass** requires the target center to end within 10 mm of the goal in XY. Both neighbors must stay within 20 mm of their own settled starting centers at **every** physics tick, including descent, push, lift, parking and settling. A temporary breach cannot be undone. Franka gets five pushes at most. The opening probe counts as the first push. Early stops and failures to register a pose stay in the denominator. The primary targets are **at least 71 passes out of 108** (65% or better) and **search P95 below 100 ms**.

| Stage | Families | Layouts per family | Policies per layout | Runs |
|---|---|---:|---:|---:|
| Exploration round 1 | Low, high | 8 | 1 | 16 |
| Exploration round 2 | Low, high | 8 | 1 | 16 |
| Qualification | Low, high | 5 | 2 | 20 |
| Main comparison | All four | 27 | 2 | 216 |
| Component tests | All four | 3 | 5 | 60 |

The schedule check compares initial XY centers and goals rounded to seven decimals in meters across the V38–V64 protocols. All 1,150 are distinct. The [reset tests](../tests/test_clearance_score.py) also check every pair of rotated rigid footprints in each of the 162 new layouts for initial overlap. Restarts of historical failures are development data and add no new layouts to this count.

| Scene | Primary seed | Ablation seed | Target and neighbor IDs | Target friction | Lane rotation |
|---|---:|---:|---|---:|---:|
| Low | 64062 | 64072 | 75, 2, 10 | 0.185 | 0 |
| High | 64063 | 64073 | 76, 4, 54 | 0.479 | 0 |
| West | 64064 | 64074 | 77, 9, 2 | 0.265 | −0.115 rad |
| East | 64065 | 64075 | 78, 11, 4 | 0.399 | +0.115 rad |

The target silhouettes differ from all 75 previous shapes even after grid rotations and reflections. Each pair shares scheduled poses, goal, material and mass. Each policy uses its own RGB-D observations and impulse readings. Separate canonical scans supply the controller with estimated footprints before the group begins. The scorer compares them with the scheduled tile centers. Known tile dimensions, color cues and an upright tabletop setup limit generalization. Shape, friction and sometimes lane direction vary together, so differences across groups cannot isolate their individual effects.

## Controllers and qualification

V46 runs first on every primary layout. V64 then controls a separate reset of the same scene. On each of 12 other layouts, five controllers run in the following order.

| Mode | Intervention |
|---|---|
| `noprobe` | Keep the original probe without the extra 8 mm geometry check. |
| `noexpand` | Omit the additional contact rays on pushes four and five and retain the previous last-push review count. |
| `noreach` | Set the reachability cost to zero, preserving the value and policy scores. |
| `noadapt` | Load the checkpoint from before the two exploration rounds. |
| `full` | Use the deployed checkpoint and all V64 planning components. |

The [learning gate](CLEARANCE_LEARNING.md) rolled back both updates because of increased policy loss on retained actions. The selected checkpoint and the original V63 seed file are byte-identical. Consequently, `noadapt` and `full` repeat the same network under different mode labels. Their differences show repeatability under simulation and sensing variability. They cannot establish an adaptation effect. A [separate execution study](CLEARANCE_SHADOW.md) compares the rejected candidate on these 12 layouts outside the main and ablation totals.

The [qualification gate](../reference/clearance/qualify/promotion.json) requires V64 to beat V46, pass at least seven of ten separate layouts, avoid increasing the number of breaches, complete all ten probes without early contact and keep search P95 below 100 ms. V46 passed 6/10 with one breach, two early contacts and search P95 of 125.32 ms. V64 passed 5/10 with three breaches, zero early contacts and P95 of 86.77 ms. **V46 remained active**. The main comparison still runs both policies and has no role in that decision.

## What the audit measures

* **Opening contact.** The scorer reconstructs the commanded descent gap and target-first sweep from the recorded initial RGB-D observation and scan. It checks the 8 mm guard where enabled. An early contact is a measured paddle impulse above 10⁻⁷ N·s on any body during approach or descent of the probe. The tables also separate target contact during descent, target impulse of at least 1 N·s across the whole probe and target motion below 10 mm. Each flag uses its own measurement.
* **Terminal options.** Each reviewed queue faces five material hypotheses. The controller executes one command and senses again. Push-three and push-four counts carry a stopped trial's final measurement forward. A layout is pending when the robot executed push four without a breach but remains outside the goal. A predicted hit requires a retained feasible finalist whose predicted center is within 10 mm. Other physically possible contacts may exist outside that pool.
* **Reachability.** The network estimates the probability of a joint pass by the end of the episode if the first command is taken and the controller replans. Each selected action gets the eventual binary outcome. Brier scores are mean squared probability errors, with smaller values better. Calibration is reported separately by push because actions from the same episode share a label. Removing only the reachability cost from a recorded feasible pool tests whether it changes the first command. The alternative outcome is unknown unless a separate execution tests it.
* **Timing.** Search latency includes proposal generation, rollouts, verification, learned evaluation, choice and decision logging. It includes rejected searches. The headline clock excludes probes, pre-search stops, setup, warm-up, rendering, visual processing and arm execution. The score tables separately report all planner calls. Run order is fixed and concurrent load can influence timing.
* **Uncertainty.** Wilson intervals describe joint pass rates. A two-sided exact McNemar test uses the discordant pairs. Paired percentile intervals resample whole matched layouts 5,000 times with seed 15137 within each family, retaining 27 layouts per family for the main comparison. The smaller component tests are exploratory.

## Coverage and exceptions

The [sensor replay](../reference/clearance/scores/replay.json) matched all 1,214 decisions in 276 executions spanning 1,033 pushes and 649,222 physics ticks. The [input manifest](../reference/clearance/scores/sources.json) covers 568 recording and metadata files. The controller requested 1,988 within-push visual updates across 700 strokes. It changed the command on 412 of those strokes. Within-push registration returned a valid target pose on 1,080 updates. These partial views differ from the settled observations used between pushes.

The audit kept two exceptions in the results. A [high-friction ablation without the guard](../reference/clearance/ablate/high/noprobe-001.json) lost one pose and ended in failure. Two numerical solves missed convergence in the third push of [High 009 under V46](../reference/clearance/paired/high/v46-009.json). The error flags refer to the controller’s simulated rollouts. There were no solver fallbacks across 5,274,780 rollout ticks.

## Recheck the study

From the repository root with the [analysis environment](../CONTRIBUTING.md) and native verifier available, run the following commands. Only the first needs the standard library alone.

```sh
python -m clearance_lab.score_report reference/clearance
python -m clearance_lab.score reference/clearance
python -m clearance_lab.score_replay reference/clearance
python -m clearance_lab.score_shadow reference/clearance
python -m unittest discover -s tests -p 'test_clearance_score.py'
```

Add `--csv pairs.csv` to the first command for one row per primary layout, using a fresh filename. The CSV columns ending in `pending`, `possible` and `selected` distinguish needing a fifth push, having a feasible predicted hit and choosing a predicted hit. Add `--block paired --split west --case 0 --mode full` to the replay command to check one trajectory. A full replay reads RGB-D, camera calibration, goals and impulse history to reconstruct the logged actions and visual corrections. It checks agreement with the recorded decisions and cannot reproduce the original wall-clock timing.

For a fresh root containing the eight complete main and ablation folders, use `--publish` once on the physical audit, then once on each of the replay and fixed-candidate comparison commands. Each protects existing reports against replacement. Run `python -m clearance_lab.score_figure ROOT` to regenerate the chart and the offline pair viewer for that root.
