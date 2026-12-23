# V76 · Can Franka leave room for the next push?

[Schedule](../stage_lab/robot.py) · [Contact access](../stage_lab/backward.py) · [World model](STAGE_WORLD.md) · [Learning](STAGE_LEARNING.md) · [Scoring](../stage_lab/score.py) · [Films](STAGE_VIDEO.md)

**Franka recovered 20 placements on its last push, but V76 still finished two passes behind V46.** The new controller was seven passes behind at push four. It made up five on the final push, mostly on the two rotated scenes. Opening probes avoided early contact in all 108 trials. Four later pushes contacted a neighbor during descent.

| Primary result | V76 measurement | Goal met? |
|---|---:|---|
| Joint success | 64/108 (59.26%) | No. Seven more passes would have reached 65%. |
| Planner P95 | 103.36 ms on 484 calls | No. The 95% interval was 97.83–108.12 ms. |
| Mean four-step SO(3) error | 15.23° on 45 sequences | No. The 95% interval was 10.17–21.36°. |

[Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/#stage) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v76-review.zip) · [Summary](../reference/stage/scores/summary.json) · [Reproduction guide](STAGE_REPRODUCE.md)

![Franka joint passes, outcomes of the final pushes, component tests and P95 over all planner calls](../reference/stage/franka.png)

## When did the outcomes diverge?

| Primary test | V46 | V76 |
|---|---:|---:|
| Joint passes by push three | 30 | 27 |
| Joint passes by push four | 51 | 44 |
| Pending after four executed pushes | 42 | 49 |
| Pending with a feasible forecast inside the goal | 18 | 19 |
| Recovered on push five | 15 | 20 |
| Final joint passes | 66/108 | 64/108 |
| Final shortfall above 10 mm along the goal direction | 25 | 27 |
| Neighbor drift above 20 mm | 16 | 17 |

V46 passed 61.11% of the [matched layouts](../reference/stage/scores/paired.json). The Wilson 95% intervals were 51.69–69.77% for V46 and 49.83–68.05% for V76. Both arms passed 54 and both failed 32. V76 alone passed ten and V46 alone passed 12. The change was **−1.85 percentage points** (95% paired interval −10.19 to +6.48 points, two-sided exact McNemar p = 0.832). The data remain compatible with either direction of change.

A layout is pending after four pushes if the target is still outside the goal and both neighbors have stayed inside the drift limit. Both policies kept every earlier pass. V76 recovered 17 of the 19 pending layouts with a forecast inside the goal and three of the other 30. V46 recovered 15 of 18 and none of the other 24. **On the 32 layouts pending for both, each rescued ten.** The higher total recovery count under V76 therefore does not establish better final control at a common starting state.

The family breakdown explains the uneven effect. In High both controllers had 15 passes after four pushes. V46 recovered four more. V76 had eight pending cases and found no feasible prediction inside the goal on any of them. In West, V76 recovered nine compared with five for V46. In East the recoveries were five against one. The figure shows every family, including the shortfall at push four.

Of 44 V76 failures, 13 had already breached the drift limit by push four and two stopped before it without a breach. The other 29 came from the pending group. Twenty missed without a feasible forecast in the goal, one missed despite a forecast inside it, four had no feasible command and four crossed the drift limit.

## What the backward search changed

The [controller](STAGE_CONTROL.md) ran 163 searches on pushes three and four. It reviewed a target-directed staging proposal on 53 searches and a directed neighbor proposal on 42. The following counts refer to regenerated proposals that matched at least one first command in a search. They distinguish the number of raw commands from the number of searches.

| Proposed contact | Raw commands | Searches with a reviewed match | With a feasible match | With a selected match |
|---|---:|---:|---:|---:|
| Target at an intermediate position | 1,626 | 53 | 45 | 23 |
| Move a neighbor | 577 | 42 | 36 | 14 |

Franka executed 161 actions in those searches. It aimed at a neighbor 31 times, including 14 matches to a newly generated neighbor proposal. Holding all forecasts, reviewed candidates and feasibility flags fixed, removing just the access cost changed 14 first commands. Removing the direct world-model charge in a separate test changed 13 of 314 executed post-probe commands. These checks measure ranking sensitivity. They do not tell us the physical result of an alternative command.

For 160 of the 161 actions, the next RGB-D frame supplied a complete pose estimate. The predicted and observed counts of accessible approaches differed by **3.11 of 35** on average in absolute value. The model overestimated the count 69 times. It correctly distinguished 157 open from three blocked cases. Only three blocked cases make the zero observed classification errors weak evidence of reliable detection. Even an open contact can be too short to put the target in the goal.

## Probe and later contact

V76 changed 31 opening probes. Early contact fell from 15/108 to 0/108. Each of the 15 V46 contacts began on descent and accumulated over 5 N·s during the complete opening stroke. All 15 corresponding V76 probes changed. Across all layouts the median hand impulse fell from 0.194 to 0.177 N·s and the maximum from 142.991 to 0.423 N·s. [High 010](../reference/stage/paired/high/v46-010.json) had the highest V46 reading.

In the sensitivity check that excluded those 15 matched pairs, both policies passed 54/93 layouts. The primary comparison retains all 108 pairs. An early hand contact alone does not disqualify a placement under the endpoint and drift rules.

**Contact before the sweep still occurred on later pushes.** V46 had three descents with neighbor contact in 306 post-probe actions. V76 had four in 314, all on distinct layouts. The [offline viewer](../reference/stage/inspect.html) includes a **Contact on descent after probe** filter.

| V76 execution | Push | Hand impulse during descent |
|---|---:|---:|
| [Low 023](../reference/stage/paired/low/full-023.json) | 3 | 2.332 N·s |
| [West 009](../reference/stage/paired/west/full-009.json) | 2 | 2.128 N·s |
| [East 003](../reference/stage/paired/east/full-003.json) | 5 | 0.998 N·s |
| [East 014](../reference/stage/paired/east/full-014.json) | 3 | 2.262 N·s |

## Where the deadline was missed

| Stage | V46 calls | V46 P95, ms | V76 calls | V76 P95, ms | V76 calls ≥100 ms |
|---|---:|---:|---:|---:|---:|
| **All calls** | **479** | **117.13** | **484** | **103.36** | **31** |
| Probe | 108 | 49.10 | 108 | 54.15 | 0 |
| Stop before search | 63 | 0.06 | 56 | 0.04 | 0 |
| All searches | 308 | 122.19 | 320 | 106.39 | 31 |
| Search for push two | 108 | 129.11 | 108 | 95.30 | 4 |
| Search for push three | 93 | 116.41 | 92 | 110.90 | 13 |
| Search for push four | 65 | 100.83 | 71 | 109.50 | 14 |
| Search for push five | 42 | 117.08 | 49 | 83.24 | 0 |

All-call P95 fell by 13.77 ms (95% paired interval 5.53–21.37 ms). Deadline misses fell from 64 calls across 47 layouts to 31 across 23. Pushes three and four accounted for 27 of the 31 V76 misses. The slowest call reached 192.69 ms. A fast fifth search alone would have hidden the misses on earlier pushes.

V76 called the planner a fifth time on 70 layouts. It stopped before search in 21, searched on the remaining 49 and issued 45 commands. The complete four-step prediction sample therefore contains 45 sequences. V46 had 64 fifth calls, 42 searches and 42 commands.

The GPU screened 18,846 initial commands and retained 10,097. All 108 second searches used the light budget, all 92 third searches used the normal budget and all 120 fourth and fifth searches used the deep budget. The primary run therefore confounds budget with push index. The separate fixed-budget executions provide a comparison.

## Forecasting consecutive pushes

![Open-loop mean SO(3) error over all available windows and the 45 complete four-push sequences with paired bootstrap intervals](../reference/stage/rollout.png)

**The correction reduced four-step position error but did not improve orientation.** On the same 45 command sequences, the mean endpoint distance in XY fell from 14.91 to 14.03 mm. The estimated reduction was 0.88 mm (95% interval 0.30–1.46 mm). Mean SO(3) error rose from 14.98° to 15.23°. Its estimated reduction was −0.25° (−1.06° to +0.61°). A level-only control with the earlier heading gave 15.11°.

The [open-loop replay](../reference/stage/rollout.json) compares each model with the same measured endpoints. The left chart uses every available window. The right chart follows only the sequences that continued for four post-probe pushes.

| Pushes ahead | Windows | Layouts | SO(3) before → after | Yaw before → after | XY before → after |
|---:|---:|---:|---:|---:|---:|
| 1 | 314 | 108 | 4.85° → 4.82° | 4.85° → 4.82° | 3.97 → 4.21 mm |
| 2 | 206 | 91 | 7.51° → 7.32° | 7.50° → 7.32° | 6.95 → 6.98 mm |
| 3 | 115 | 70 | 8.87° → 8.86° | 8.87° → 8.86° | 9.94 → 9.61 mm |
| 4 | 45 | 45 | 14.98° → 15.23° | 15.11° → 15.23° | 14.91 → 14.03 mm |

Among the 45 complete sequences, corrected mean SO(3) error grew from 7.95° after the first push to 10.37°, 11.99° and 15.23°. All 45 contained target–neighbor contact on at least two different pushes, so the repeated-contact subset has exactly the same fourth-step results.

The four-step median was 8.20° and 28 of 45 errors fell below 10°. A long upper tail drove the mean above the target. P95 reached 46.16° and [West 005](../reference/stage/paired/west/full-005.json) had the largest error at 96.90°. Even omitting that one endpoint would leave 13.38°. The headline retains it.

Every one of the 314 prediction windows matched the stored plan on the first command. Fourteen shared two commands with the original plan, and none shared three. Later inputs came from observed closed-loop execution. A large open-loop error need not imply a failed placement. In [East 003](../reference/stage/paired/east/full-003.json), the four-step angular error reached 81.22°, yet Franka finished 2.92 mm from its goal with peak drift of 18.03 mm.

## Component tests

The [component tests](../reference/stage/scores/ablate.json) used 12 additional layouts, three per family. Each intervention ran from a separate reset of every layout.

| Intervention | Joint passes | Breaches | Planner calls | All-call P95 | Search P95 |
|---|---:|---:|---:|---:|---:|
| No staging | 4/12 | 0 | 58 | 112.00 ms | 124.30 ms |
| No world update | 3/12 | 3 | 55 | 111.78 ms | 118.41 ms |
| No V75 costs | 4/12 | 2 | 57 | 142.37 ms | 152.89 ms |
| Fixed search budget | 3/12 | 5 | 55 | 95.42 ms | 96.53 ms |
| Full | 4/12 | 1 | 55 | 105.84 ms | 107.02 ms |

Removing staging preserved exactly the same four passes. The full controller alone passed Low 002 in the comparisons with a fixed budget and with the world update disabled. Only the fixed budget met the 100 ms deadline on this sample, with five breaches. Disabling the V75 costs lost East 001 and gained Low 000, where the final target error moved from 10.14 to 9.90 mm. Every comparison against the full controller gave an exact McNemar p-value of 1. With so few discordant pairs, these results cannot establish equivalence or a reliable gain.

In the separate [policy audit](../reference/stage/policy.json), changing the V75 weights from the seed to the second round changed two of 314 executed post-probe decisions at fixed candidates. Removing the policy, return and reachability costs, including the hand-coded obstacle charge, changed 12.

## Study design

[V72](CYCLE_RESULTS.md) met the timing goal, but it recovered eight of the 40 layouts that still needed a fifth push. The new controller looks for poses that leave a clear approach to the target on the next move. It considers temporary target positions and short moves of nearby objects. A [contact model](../stage_lab/contact.py) uses the scanned target footprint to predict translation and rotation. The independent comparator is the frozen V46 policy. Different test layouts prevent a direct paired comparison with V72.

| Primary measurement | Target | Population |
|---|---:|---|
| Joint placement and drift | At least 65%, with a 70% stretch goal | 108 matched layouts, requiring 71 and 76 passes respectively |
| Planner P95 | Below 100 ms | Every V76 planner call, including probes, rejections and stops before search |
| Four-step SO(3) error | Mean below 10° | Every run with four executed pushes after the probe, one window per run |

The target must finish within 10 mm of its goal in XY. Both neighbors must stay within 20 mm of their own settled starting centers at **every 240 Hz tick**. A breach during approach, sweep, lift, parking or settling costs the pass even if the neighbor returns. Five pushes are allowed, including the opening probe. A layout is pending if it has four completed pushes, a target still outside the goal and no breach. A predicted hit requires a retained feasible queue that ends within the target tolerance.

### Which layouts were held out?

Two rounds of exploration used 16 new layouts each. Twelve others supported qualification. After those 44 layouts, the primary comparison used 108 new layouts and the component tests used another 12. The [registry](../stage_lab/robot.py) checks 1,642 layouts from V38 through V76 for repeated initial XY centers and goals rounded to seven decimal places in meters. The [reset tests](../tests/test_stage_score.py) check for overlaps between every pair of rotated objects across all 164 new layouts.

| Family | Primary seed | Component seed | Target, neighbor IDs | Target friction | Lane angle |
|---|---:|---:|---|---:|---:|
| Low | 76062 | 76072 | 87, 2, 10 | 0.194 | 0 |
| High | 76063 | 76073 | 88, 4, 54 | 0.461 | 0 |
| West | 76064 | 76074 | 89, 9, 2 | 0.268 | −0.130 rad |
| East | 76065 | 76075 | 90, 11, 4 | 0.395 | +0.130 rad |

Each family has 27 primary pairs and three component layouts. The four new target shapes differ from the earlier 87 even under grid rotations and reflections. The scene changes include geometry, friction and sometimes direction, limiting conclusions about a single physical variable. A calibrated RGB-D scan precedes each family. Object color cues, known tile dimensions, a level table and initially upright shapes limit generalization to real objects.

V46 runs first on every primary layout. V76 follows from a separate reset with the same scheduled poses, material parameters and goal. Each execution receives its own images and hand impulses. In the separate component experiment, the five modes below run in order on each layout.

| Mode | What changes |
|---|---|
| `noback` | Remove the new staging proposals, neighbor moves and contact-access charge. Retain the earlier terminal tree. |
| `noworld` | Remove the new pose correction and its direct cost. Keep the earlier forecast. |
| `nolearn` | Remove the V75 policy, return and reachability charges, including the hand-coded obstacle charge inside the return term. |
| `fixedbudget` | Use a fixed search budget. Retain adaptive visual feedback. |
| `full` | Use the complete V76 controller. |

### Which policy stayed active?

Both [learning rounds](STAGE_LEARNING.md) cleared their retention checks. The [separate qualification test](../reference/stage/qualify/promotion.json) covered 12 layouts before primary evaluation. V76 passed eight and V46 passed seven. Neither had an early probe contact. The challenger won two of three discordant pairs. Under the [promotion rule](../stage_lab/promotion.py) with a uniform prior, the posterior probability of winning more than half of the discordant pairs was 68.75%, below the required 80%.

V76 also incurred two breaches against one for V46, and its 55 planner calls had a P95 of 104.11 ms. Its four fifth-push searches met the timing goal at 97.84 ms. The three failed checks kept **V46 active**. The primary study still evaluated both frozen policies on all scheduled layouts. The primary measurements cannot reverse that decision.

### Contact access and timing

On pushes three and four, [backward planning](../stage_lab/backward.py) works from the goal toward possible earlier poses. The checker regenerates the proposed target and neighbor commands from the recorded observations. A match requires the same target body and exactly the same command values. More than one generator can propose the same action.

For each reviewed queue, the audit reconstructs the first predicted settled pose and checks possible next contacts across seven angles and five lateral offsets. The 35 tests check paddle geometry. A geometrically clear approach can still lead to drift or a missed placement. For executed actions, the audit repeats this count on the **next** available RGB-D pose. That later frame is used only to score the prediction. A false opening means at least one predicted approach and zero measured approaches. These checks include placements where no further action was needed.

The clock includes candidate generation, device transfers, GPU screening, physics review, learned scoring and the decision. Warm-up, rendering, image registration, servo feedback and robot motion are outside it. A call taking exactly 100 ms misses the deadline. Reported budgets refer to the recorded jobs on this machine. Fixed order and concurrent jobs can affect wall time.

Opening hand impulse sums the recorded scalar impulses for all three bodies during the entire probe. Early contact requires at least one sample above 10⁻⁷ N·s before the horizontal sweep. A separate sensitivity check applies the 5 N·s threshold from V72 and excludes a whole pair if either opening exceeds it. The primary statistics retain all pairs. Simulated impulses cannot establish real hardware loads.

### Open-loop prediction and uncertainty

The [prediction audit](../stage_lab/score_rollout.py) starts at each executed decision after the probe, using the RGB-D pose, scanned geometry, current nominal material hypothesis and previous hand impulse. It holds the material estimate and impulse fixed and supplies the commands actually issued to Franka. No intermediate measurement updates the forecast. The original controller used feedback to choose later commands. This tests dynamics given an action sequence. It cannot test whether the controller could have chosen the same sequence in advance.

The checker compares each shared command prefix with the stored plan. Settled simulator poses after the actual pushes provide the reference, including effects of visual servo corrections. The primary angle is the shortest geodesic distance on SO(3), invariant to quaternion sign. Yaw uses the shorter rotation around the vertical. The level-only control retains the earlier heading and sets roll and pitch to zero. The repeated-contact subset requires a target–neighbor contact onset on at least two distinct pushes in the window.

Wilson intervals describe pass rates. A two-sided exact McNemar test uses discordant pairs. The 95% percentile intervals use 5,000 bootstrap draws with seed 15137, resampling whole layouts within each family. All matched outcomes, planning times and overlapping windows from one layout stay together. The P95 comes from pooled calls within each draw. Empty subsets have no estimate, and the audit records the valid draw count. Component comparisons are exploratory.

## Audit coverage

The [input inventory](../reference/stage/scores/sources.json) records hashes for 568 files. The [RGB-D replay](../reference/stage/scores/replay.json) covers 276 executions, with 216 in the main comparison and 60 in component tests. Together they contain 1,243 planner calls, 1,093 pushes and 687,118 measured physics ticks.

Registration succeeded for 4,104 of 4,107 settled object poses. Pose loss stopped [V76 Low 023](../reference/stage/paired/low/full-023.json) after push three, [V46 West 009](../reference/stage/paired/west/v46-009.json) after push two and [Fixed budget High 000](../reference/stage/ablate/high/fixedbudget-000.json) after push three. All three executions count toward the results.

During motion the tracker registered the target in 1,239 of 2,109 updates. Feedback corrected 442 of the 735 pushes sampled in motion. Three of 1,619 camera updates at 15 Hz exceeded the nominal period, as did none of the 490 at 7.5 Hz.

The online verifier ran 5,114,760 internal ticks. It logged three fallbacks for V46 on Low 008 push two, Low 014 push five and West 026 push two. One evaluation failed to converge for V76 on Low 021 push three. That layout passed. These solver counts cover candidates and cannot identify which command was executed. The separate V76 open-loop replay on the primary layouts logged no fallback or convergence failure over 40,800 nominal prediction ticks.

## Recheck the study

From a full checkout, the first command uses standard Python 3.10 or newer. The remaining commands use the [analysis environment](../CONTRIBUTING.md), the native verifier and PyTorch. The sensor replay requires CUDA to reproduce the recorded screening path.

```sh
python -m stage_lab.score_report reference/stage
python -m stage_lab.score reference/stage
python -m stage_lab.score_replay reference/stage
python -m stage_lab.score_rollout reference/stage
python -m unittest discover -s tests -p "test_stage_score.py"
```

Add `--csv pairs.csv` to the first command to export the 108 matched rows to a new file. The columns ending in `call_1_ms` through `call_5_ms` include terminal calls that issued no command. Compare `selected_lanes` and `observed_lanes` for pushes three and four. To inspect one recording, add `--block paired --split west --case 0 --mode full` to the sensor replay command.

For a new study in a fresh root, run the physical scorer with `--publish` once and then each replay with `--publish`. These commands refuse to overwrite earlier evidence. Finish with `python -m stage_lab.score_figure ROOT` for both figures and the offline viewer.
