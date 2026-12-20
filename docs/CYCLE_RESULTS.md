# V72 · Can a learned contact model improve Franka planning?

[Study schedule](../cycle_lab/robot.py) · [World model](../cycle_lab/world.py) · [Controller](../cycle_lab/planner.py) · [Physical audit](../cycle_lab/score.py) · [Prediction audit](../cycle_lab/score_rollout.py) · [Films](CYCLE_VIDEO.md)

**V72 planned faster and completed fewer placements.** Franka passed 57/108 layouts (52.78%) with V72 and 68/108 (62.96%) with V46. The gap opened on the last push. After four pushes V72 trailed by one pass. It then recovered only eight more layouts, while V46 recovered 18.

| Primary result | Measurement | Goal met? |
|---|---:|---|
| Joint placement and drift limit | 57/108 | No. Fourteen more passes were needed for 65%. |
| P95 over all planner calls | 77.25 ms on 488 calls | Yes. The 95% interval was 75.56–79.39 ms. |
| Mean four-step SO(3) error | 12.31° on 37 executed sequences | No. The mean exceeded 10° even though 20 individual errors were below 10°. |

[Explore 108 pairs](https://lhappycureall.github.io/physical-ai-simulation-lab/#cycle) · [Offline review](https://github.com/LHappyCureall/physical-ai-simulation-lab/raw/main/examples/v72-review.zip) · [Summary](../reference/cycle/scores/summary.json) · [Reproduce the study](CYCLE_REPRODUCE.md)

![Paired placement success, outcomes after pushes four and five, ablations and the distribution of planner time](../reference/cycle/franka.png)

## Where the passes were lost

| Primary comparison | V46 | V72 |
|---|---:|---:|
| Joint passes by push three | 27 | 24 |
| Joint passes by push four | 50 | 49 |
| Pending after four pushes | 43 | 40 |
| Pending with a feasible forecast inside the goal | 17 | 13 |
| Pending with a shortfall above 10 mm along the goal direction | 29 | 29 |
| Recoveries on push five | 18 | 8 |
| Of these, recoveries from a shortfall above 10 mm | 11 | 4 |
| Final joint passes | 68 | 57 |
| Final shortfall above 10 mm | 25 | 35 |
| Neighbor drift breached the 20 mm limit | 18 | 15 |

A pending layout has four executed pushes, a target outside the 10 mm goal and no drift breach so far. Both policies retained all earlier passes. V46 recovered all 17 pending layouts with a predicted hit and one without one. An 18th V46 forecast inside the goal occurred on [East 006](../reference/cycle/paired/east/v46-006.json), where a prior breach had already ruled out joint success. V72 recovered eight of 13 with a predicted hit and none of the other 27. Only 28 layouts were pending for both controllers. V46 rescued 11 of these and V72 rescued four. Their starting poses for push five could differ, so the gap cannot be attributed exclusively to the final command.

The 95% Wilson intervals were 53.56–71.48% for V46 and 43.43–61.94% for V72. The [paired records](../reference/cycle/scores/paired.json) contain 48 layouts both controllers passed and 31 both failed. V72 alone passed nine. V46 alone passed 20. The estimated change was **−10.19 percentage points** (stratified 95% bootstrap interval −19.44 to −0.93 points). The two-sided exact McNemar test gave p = 0.0614. These methods differ near the 5% boundary. The observed drop warrants investigation, with limited evidence about its size on new layouts.

Of the 51 V72 failures, 12 had already breached the limit by push four and seven stopped earlier without a breach. The other 32 were pending. Among these, 22 missed with no feasible forecast inside the goal, three missed despite a predicted hit and three crossed the drift limit. The planner rejected every candidate on three more layouts and stopped before searching on one.

## Opening contact and impulse

V72 changed 30 opening probes. Early contacts fell from 13/108 to 0/108. The median opening hand impulse was 0.191 N·s for V46 and 0.184 N·s for V72, but the upper tails differed sharply.

| Diagnostic | V46 | V72 |
|---|---:|---:|
| Opening impulse above 5 N·s | 12/108 | 0/108 |
| Above 5 N·s with early contact | 12 | 0 |
| Maximum opening impulse | 133.734 N·s | 0.397 N·s |
| Passes on the 12 flagged layouts | 5 | 3 |
| Passes on the 96 remaining layouts | 63 (65.63%) | 54 (56.25%) |

All 12 high readings occurred during probes with target contact on descent. The thirteenth early contact, [East 009](../reference/cycle/paired/east/v46-009.json), registered 1.84 N·s on the target. The opening stroke totals ranged from 115.30 to 133.73 N·s. Between 30.61 and 36.70 N·s accumulated before the horizontal sweep. On [Low 025](../reference/cycle/paired/low/v46-025.json), the full stroke registered 116.63 N·s, of which 31.85 N·s came before the sweep. [East 016](../reference/cycle/paired/east/v46-016.json) had the largest total. V72 modified its probe on all 12 of these layouts. To find each record, open the [offline viewer](../reference/cycle/inspect.html) and select **Opening hand impulse > 5 N·s**.

Excluding those entire pairs in a post hoc sensitivity check left a **−9.38 point** gap. The primary comparison includes all 108 pairs. The placement criterion tests target error and neighbor drift, so a large hand impulse can occur on a passing run.

## Where time was saved

| Planner stage | V46 calls | V46 P95, ms | V72 calls | V72 P95, ms |
|---|---:|---:|---:|---:|
| **All calls** | **494** | **109.40** | **488** | **77.25** |
| Probe | 108 | 47.41 | 108 | 50.14 |
| Stop before search | 61 | 0.04 | 61 | 0.05 |
| All searches | 325 | 115.13 | 319 | 79.29 |
| Search for push two | 108 | 120.99 | 108 | 78.22 |
| Search for push three | 99 | 106.61 | 98 | 78.87 |
| Search for push four | 74 | 94.73 | 73 | 79.87 |
| Search for push five | 44 | 104.66 | 40 | 75.99 |

The P95 across all calls fell by 32.15 ms (95% paired interval 23.82–37.37 ms). V46 reached or exceeded 100 ms on 43 calls in 30 layouts. V72 did so twice. Push two on [East 024](../reference/cycle/paired/east/full-024.json) took 105.67 ms, and push three on [East 004](../reference/cycle/paired/east/full-004.json) took 107.38 ms. Search alone also cleared the budget, with a P95 interval of 77.02–81.21 ms. V72 rejected ten searches, including three of the 40 fifth-push searches. The [fifth call](../reference/cycle/finish.json) occurred on 70 V72 trials. Thirty stopped before search. Of the 40 searches, 39 came from pending layouts. [Low 018](../reference/cycle/paired/low/full-018.json) was pending but stopped for lack of an admissible contact. [East 012](../reference/cycle/paired/east/full-012.json) had already breached the limit when V72 searched again. The planner relies on visual feedback while the scorer checks simulated positions at every physics tick.

The [GPU screen](CYCLE_CONTROL.md) scored 14,784 initial commands in 319 searches and passed 8,693 to the next stage. The stroke library supplied 886 geometrically valid candidates across 111 searches. The [checker](../cycle_lab/score.py) regenerated these commands from RGB-D poses and scanned geometry. It found an exact first-command match among the reviewed paths on 26 searches, among feasible paths on 22, and in nine executed commands. Eight matches came on push four and one on push five. Other generators can produce identical commands.

With feasible candidates and forecasts held fixed, removing the explicit world-model cost changed 12 of 309 executed post-probe commands. Removing the three [learned contributions](CYCLE_LEARNING.md) while keeping the hand-coded charge for moving an obstacle changed 12 commands. These sets may overlap. Both checks measure changes in ranking. A physical outcome for the alternative requires a separate execution.

### Three layouts worth replaying

Choose **Scene** and **Pair** in the [viewer](../reference/cycle/inspect.html) and compare the two panels at pushes four and five.

| Layout | V72 decision and outcome |
|---|---|
| [West 012](../reference/cycle/paired/west/full-012.json) | The world-model cost changed the fourth command. The target finished that push 10.40 mm away. The final push reduced the error to 4.19 mm and peak drift stayed at 15.39 mm. |
| [West 009](../reference/cycle/paired/west/full-009.json) | The fourth command matched a library stroke. The fifth forecast a 9.77 mm miss, but the target stopped 14.99 mm away. |
| [High 005](../reference/cycle/paired/high/full-005.json) | The last push placed the target within 1.95 mm. A neighbor reached 21.06 mm from reset, costing the joint pass. |

## Open-loop prediction

![Mean SO(3) errors with 95% bootstrap intervals over all available windows and over the same 37 complete sequences](../reference/cycle/rollout.png)

The [recurrent correction](CYCLE_WORLD.md) increased the mean four-push angle from 11.67° to 12.31° (95% interval for the corrected mean 7.95–18.01°). The paired reduction was −0.64° (−2.46° to +1.29°). Setting roll and pitch to zero while keeping the uncorrected heading gave 11.67°. The four-push mean XY error fell by just 0.03 mm (−0.90 to +0.96 mm). Neither comparison establishes an improvement.

| Pushes ahead | Windows | Layouts | SO(3) before → after | Yaw before → after | XY before → after |
|---:|---:|---:|---:|---:|---:|
| 1 | 309 | 108 | 4.40° → 4.48° | 4.40° → 4.48° | 3.62 → 3.88 mm |
| 2 | 201 | 94 | 6.69° → 6.94° | 6.69° → 6.94° | 5.97 → 5.87 mm |
| 3 | 107 | 70 | 8.79° → 9.26° | 8.79° → 9.26° | 8.14 → 7.69 mm |
| 4 | 37 | 37 | 11.67° → 12.31° | 11.67° → 12.31° | 8.99 → 8.96 mm |

Yaw and SO(3) round to the same values here. The targets largely settle upright. The [raw prediction audit](../reference/cycle/rollout.json) preserves both measures. Among the 37 complete sequences, corrected mean SO(3) grew from 5.88° at step one to 9.88°, 12.03° and 12.31°. The 34 sequences with target–neighbor contact on multiple pushes went from 10.43° to 11.28° at the fourth step.

The four-step median was 7.64° and P95 was 29.70°. The largest error occurred on [East 013](../reference/cycle/paired/east/full-013.json), where the model raised an already large 79.60° error to 89.27°. All 309 windows agreed with the stored forecast for at least the first command. Only 15 shared a second command with the original queue, and none shared three. Longer forecasts therefore test the model on commands supplied by replay after replanning.

## Component tests

The [12 additional layouts](../reference/cycle/scores/ablate.json) used new seeds. Each policy acted from its own reset. The primary 108-layout comparison remains the estimate of the complete controller’s performance against V46.

| Intervention | Passes | Breaches | All calls | All-call P95 | Searches P95 |
|---|---:|---:|---:|---:|---:|
| No library proposals | 9/12 | 2 | 55 | 82.92 ms | 85.14 ms |
| No world-model update | 9/12 | 2 | 53 | 70.88 ms | 75.86 ms |
| No V71 costs | 9/12 | 1 | 53 | 77.02 ms | 84.25 ms |
| Seed weights | 8/12 | 2 | 54 | 77.44 ms | 80.82 ms |
| Full V72 | 10/12 | 1 | 57 | 75.68 ms | 84.49 ms |

The full policy had two exclusive wins and one loss against each of the first three alternatives (exact p = 1.0). Against the seed it had two exclusive wins, both in East, and no losses (p = 0.50). On [East 002](../reference/cycle/ablate/east/noadapt-002.json) the seed reached 8.13 mm but a neighbor drifted 20.43 mm. The [full execution](../reference/cycle/ablate/east/full-002.json) reached 3.20 mm with peak drift of 16.86 mm.

These small differences cannot identify a reliable gain from training. On the 108 primary layouts, [replacing only the retained weights with the seed](../reference/cycle/policy.json) changed the first command in three of 309 post-probe decisions with the candidates fixed. Separate physical executions can diverge even before an intervention is active. On East 000 the full and no-library runs had target errors of 32.14 and 21.86 mm after push three, before library proposals became available.

## Study design

[V68](FORK_RESULTS.md) met its deadline on the fifth search but still spent too long on the fourth. Its learned yaw correction also increased four-step error. V72 tests a recurrent contact model and a smaller first-stage search on new layouts. The timing criterion now includes **every** recorded planner call. Prediction accuracy uses full rigid orientation, including tilt.

| Primary measure | Target | Denominator |
|---|---:|---|
| Joint success | At least 65%, with 70% as the stretch goal | All 108 matched layouts, including early stops. These thresholds require 71 and 76 passes respectively. |
| Planner P95 | Below 100 ms | All V72 planner calls, including probes, rejected searches and stops before search. |
| Four-step orientation error | Mean below 10° | All V72 runs that executed four post-probe pushes. Each supplies one complete window. |

The target must **finish** within 10 mm of the goal in XY. Each neighbor must stay within 20 mm of its own settled starting center at every 240 Hz tick, including approach, descent, lift, parking and settling. The five-push budget includes the opening probe. Once a neighbor crosses the limit, later actions cannot undo the breach.

### What was held out

| Stage | Layouts | Policies per layout | Runs |
|---|---:|---:|---:|
| [Replay of earlier failures](CYCLE_BRANCH.md) | 16 previous histories | 2 | 32 |
| [Exploration](CYCLE_LEARNING.md), two rounds | 16 per round | 1 | 32 |
| Qualification | 12 | 2 | 24 |
| Primary comparison | 108 | 2 | 216 |
| Component tests | 12 | 5 | 60 |

All 1,478 scheduled layouts in the V38–V72 registry have distinct initial XY centers and goals when rounded to seven decimal places in meters. The replay of older failures adds no new layouts to that total. The [reset tests](../tests/test_cycle_score.py) check each pair of rotated footprints in the 164 new layouts for overlap before release. The primary and component layouts never enter fitting, exploration replay or promotion.

| Family | Primary seed | Component seed | Target and neighbor IDs | Target friction | Lane rotation |
|---|---:|---:|---|---:|---:|
| Low | 72062 | 72072 | 83, 2, 10 | 0.189 | 0 |
| High | 72063 | 72073 | 84, 4, 54 | 0.472 | 0 |
| West | 72064 | 72074 | 85, 9, 2 | 0.281 | −0.145 rad |
| East | 72065 | 72075 | 86, 11, 4 | 0.388 | +0.145 rad |

Each family has 27 primary pairs and three separate component layouts. The four target footprints differ from the previous 83 under grid rotations and reflections. Geometry, friction and sometimes lane direction vary together, limiting attribution to a single variable. Each family begins with a calibrated scan. Known tile dimensions, color cues and upright tabletop poses limit conclusions about unfamiliar real objects.

### Why V46 stayed active

The [first learning update](CYCLE_LEARNING.md) failed its retention checks. The second passed them. A separate [qualification test](../reference/cycle/qualify/promotion.json) compared the retained model with V46 on 12 new layouts before opening the primary test set. V72 passed five and V46 passed six. Among the three discordant pairs, V72 won one. With a uniform prior, the [promotion rule](../cycle_lab/promotion.py) assigned a 31.25% probability that V72 would win more than half of such pairs, below the 80% threshold. It also fell short of eight required passes and incurred five breaches against three for V46. Both policies avoided early probe contact. V72 met the timing gates with P95 of 83.76 ms over all calls and 70.56 ms over four fifth searches.

**V46 remained the default controller.** The primary experiment evaluated both frozen policies regardless of this decision. The test outcomes cannot reverse the qualification result.

V46 executes first on each primary layout. V72 follows on a separate reset of the same scheduled poses, goal and physical properties. Every execution gets its own RGB-D observations and hand impulses. The five component runs also have separate resets and a fixed order.

| Mode | Intervention |
|---|---|
| `nogen` | Omit transferred strokes from the [library](../cycle_lab/library.py). Keep the initial candidate screen. |
| `noworld` | Keep the earlier dynamics forecast. Disable the new world-model pose and cost updates. |
| `nolearn` | Remove the V71 return, policy and reachability costs, including the charge for using a push to move a neighbor. Keep the world model. |
| `noadapt` | Use the seed checkpoint from before both exploration rounds. |
| `full` | Use the retained network and all V72 planning components. |

### Timing and uncertainty

Each call belongs to exactly one group. The initial call is the probe. A later call searches and either selects or rejects a command, or stops before search. The clock includes candidate generation, device transfer and screening, physics verification, learned evaluation and decision logging. Startup, warm-up, camera capture, registration, within-push servo feedback and execution time are outside it. A measured call at exactly 100 ms misses the deadline. Fixed run order and concurrent jobs can influence latency.

Wilson intervals describe pass rates. A two-sided exact McNemar test uses the discordant pairs. Percentile intervals use 5,000 paired bootstrap draws with seed 15137. Each draw resamples layouts within families, keeping all calls, overlapping forecast windows and matched policies together. The intervals for latency use the pooled P95 in each draw. When a subset is empty its statistic is undefined, and the audit records the number of valid draws. The small component tests are exploratory.

### Reviewing unusually large opening impulses

The diagnostic uses the scalar hand impulse accumulated over the entire opening stroke, summed over all three bodies. Early contact requires at least one impulse above 10⁻⁷ N·s before the horizontal sweep. A separate field records the sum over those pre-sweep phases. The readings come from simulated contacts and cannot establish real hardware loads.

We chose the **above 5 N·s** threshold after seeing a large value in Low 025. The sensitivity calculation drops the whole matched layout when either policy exceeds the threshold. It can select for easier starting poses or for one controller’s behavior. All primary scores and intervals retain every trial.

### Checking a prediction

The [open-loop audit](../cycle_lab/score_rollout.py) starts at each decision after the probe. It initializes from that RGB-D pose and the central material hypothesis. It keeps the last hand impulse and material estimate fixed, supplies the commands actually sent to Franka and makes no intermediate camera or simulator-state updates. The original controller used feedback to choose those later commands. This measures prediction for a known sequence of actions. It cannot evaluate how well the original planner would have chosen that sequence without feedback.

Before scoring an endpoint, the checker compares forecasts with the saved plan over their identical command prefix. The reference is the settled target pose after each actual push, including any effect of visual servo corrections. The primary angle is the geodesic distance on SO(3), invariant to quaternion sign. The auxiliary yaw metric takes the shorter angle around the vertical axis. A second baseline keeps the earlier model’s heading and sets roll and pitch to zero. This isolates the effect of assuming a level table.

Longer windows occur in layouts that needed more pushes. The archive therefore reports all available windows, one fixed group tracked across all four horizons and a repeated-contact subset requiring target–neighbor contact onsets in at least two distinct pushes.

## Audit coverage

The [input hashes](../reference/cycle/scores/sources.json) cover 568 files. The [sensor replay](../reference/cycle/scores/replay.json) covers 216 primary and 60 component runs, 1,254 planner calls, 1,079 executed pushes and 678,549 physics ticks. All 4,065 settled object registrations succeeded. During motion the controller recovered a valid target pose on 1,121 of 2,059 visual updates. Servo feedback changed 398 of the 736 pushes sampled during motion.

The online verifier recorded 4,877,700 internal prediction ticks. Five solves failed to converge and two used fallback. All associated trials remain in the scores.

| Numerical diagnostic | Primary runs | Component runs |
|---|---|---|
| Failed to converge | V46 Low 000 and High 002, V72 West 002 and East 009 | No world update, West 001 |
| Fallback | V72 East 012 | Full V72, High 002 |

These counts refer to internal evaluations of candidates. A flag alone cannot establish which action the robot chose or why the trial passed or failed. The separate open-loop replay of V72 primary commands had no fallback or convergence failure in 39,240 prediction ticks.

## Recheck the study

The following commands run from a full checkout. The first uses standard Python 3.10 or newer. The remaining audits use the [analysis environment](../CONTRIBUTING.md). Reproducing the recorded GPU path also requires a CUDA-capable PyTorch installation.

```sh
python -m cycle_lab.score_report reference/cycle
python -m cycle_lab.score reference/cycle
python -m cycle_lab.score_replay reference/cycle
python -m cycle_lab.score_rollout reference/cycle
python -m unittest discover -s tests -p "test_cycle_score.py"
```

Add `--csv pairs.csv` to the first command to export one row per layout. Choose a fresh filename. The columns ending in `call_1_ms` through `call_5_ms` include the last call even if it stopped without executing a push. The columns ending in `opening_impulse_ns` and `before_sweep_ns` give the opening and pre-sweep impulse totals. Use `--block paired --split west --case 0 --mode full` on the sensor replay to inspect one recording.

For a separate fresh study, append `--publish` once to the physical scorer and then to both replays. Publication refuses to overwrite existing score files. Run `python -m cycle_lab.score_figure ROOT` to create the charts and offline viewer.
