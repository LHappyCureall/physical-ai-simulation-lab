# V46 · Franka placement and the last push

[Planner](../passage_lab/planner.py) · [Visual feedback](../passage_lab/servo.py) · [V45 policy training](PASSAGE_LEARNING.md) · [Scoring code](../passage_lab/score.py)

## Primary questions

Can Franka finish the task in **at least 52 of 104 paired layouts**? Can the controller keep the **95th percentile of online search time below 150 ms**? Both thresholds use the full V46 controller on the primary block. We report each separately. A change relative to V38 is a separate paired estimate.

Each trial permits up to five strokes, including a shared initial probe. A **pass** requires both of these conditions.

1. The target's final center in the table plane lies within 10 mm of the goal.
2. Each of the two neighbors remains within 20 mm of its own measured reset center in the table plane at **every 240 Hz physics tick**. This includes deliberate moves, approach, lift and settling.

A transient displacement beyond the limit still counts when the neighbor returns before the next observation. A target hit can therefore coincide with a breach. The score records how many breaches an endpoint check would miss. All trials count, including early stops and lost observations. Yaw has no terminal tolerance in this task.

## Paired experiment

| Block | Seeds, low / high | Layouts per group | Controller order on every layout | Executions |
|---|---|---:|---|---:|
| Primary | 46062 / 46063 | 52 | `v38`, `full` | 208 |
| Ablations | 46072 / 46073 | 6 | `novalue`, `direct`, `fixed`, `full` | 48 |

The [schedule](../passage_lab/robot.py) uses the [same three shapes](../spatial_lab/robot.py) across the two friction groups. It permutes target masses from 0.132 to 0.318 kg, sets target friction to 0.187 or 0.477, varies the initial orientations and goal, and alternates which side holds the near obstacle. Each policy in the block receives a fresh reset to the same scheduled layout and properties. The measured initial poses must be within 1 mm and 1° of the schedule.

The auditor compares the three scheduled XY centers and goal, rounded to seven decimal places in meters, across **400 layouts**. These comprise 36 from V38, 120 from V40, 116 from V42, 12 from V44 and 116 from V46. The 284 earlier layouts supply the historical policy dataset. The new test measures transfer to unseen configurations of familiar shapes. Development runs and the 12 ablation layouts stay outside the primary denominator.

| Controller | Intervention |
|---|---|
| `v38` | Earlier sequence planner, with the same five-stroke limit, initial probe and after-stroke sensing. |
| `full` | Search up to four strokes ahead. Combine predicted progress and displacement with the V43 reachability estimate, the V45 score for joint success and undershoot, and a preference for early lateral approaches with room left for later moves. |
| `novalue` | Zero the V45 policy cost. Keep the V43 reachability model and geometric scoring. |
| `direct` | Remove explicit bypass, staging and neighbor-move proposals and the detour bonus. Remaining target pushes can still produce lateral motion. |
| `fixed` | Keep the feedback law and request 15 Hz on every eligible stroke. |

The ablation block is exploratory. Each intervention can change later observations and actions. All policies run in a fixed order, so host load can affect timing differences. No multiple-comparison correction is applied.

## What happens during a decision?

The planner receives poses registered from tabletop RGB-D images and, after a stroke, the summed scalar hand impulse. Simulator poses and inter-object impulse channels provide evaluation labels. The [native branch expansion](../passage_lab/branch.py) extends each nominal parent by one physical stroke. For a depth of *h*, the scorer expects one stroke per proposal plus **5 × h** strokes per verified queue. Each verified queue runs from the start with five material hypotheses. The planner rejects queues whose predicted neighbor displacement exceeds 20 mm and executes only the first command of the lowest-cost surviving queue. A later RGB-D observation can change the next action.

During a post-probe target push the controller schedules the first exposure after 48 push ticks. It uses a 16-tick interval (15 Hz) for the finish stage, a worst first-stroke raw displacement forecast of at least 11 mm, or target-position spread of at least 4 mm. Other eligible strokes use a 32-tick interval (7.5 Hz). The probe, deliberate neighbor moves and V38 have no within-push correction. Rates refer to simulated time. The controller requests an XY offset of at most 10 mm and the arm ramps that request.

The auditor registers every stored RGB-D image, matches sample ticks to measured push phases and checks the requested rate against the decision. It also checks checkpoint and calibration hashes, physical properties, action alignment, solver counts and final selection. Feedback computation measures registration plus the visual controller, excluding rendering. The score reports updates exceeding each cadence's own period.

## What caused a miss?

* **Undershoot.** Project the final target error onto the unit vector from the measured initial center to the goal. Negative means short, positive means beyond. `shortfall_mm` is the negative part's magnitude, including zero for overshoots. `short_over_10_mm` counts values strictly above 10 mm. Dividing this count by all trials gives `undershoot_rate`, the event predicted by V45. `goal_only_short` counts any negative projection among target misses with no displacement breach. A lateral error can still dominate these misses.
* **Approach.** `first_route` classifies the first post-probe action as direct, detour, neighbor move or none. This is a planner label. Measured neighbor motion and paddle impulses are reported separately. The selected reachability score `q` describes the predicted situation after the first stroke with the remaining budget. Route groups contain different layouts, so their success rates are descriptive.
* **Terminal opportunity.** `last_chance` examines trials that used all five strokes. The final decision has one stroke left. It distinguishes no reviewed prediction within 10 mm, a selected miss with another predicted hit, and a selected predicted hit. V46 uses displacement-feasible finalists and V38 uses its own reviewed shortlist. Both use the central material hypothesis. A missing predicted hit establishes only a limitation of that search. An unexecuted candidate has no measured outcome. Rejected fifth searches are counted separately. `goal_only_last_chance` repeats the analysis on target misses without a breach.
* **Rotation.** Compare the chosen first-stroke forecast with the next settled state, including any intervening servo correction. Report SO(3) geodesic and wrapped yaw error separately. A consecutive-contact stroke and its predecessor each have at least one inter-object normal impulse above 10⁻⁷ N s. The body pair may change. These comparisons use refreshed observations at each decision. Long open-loop rotation drift requires a separate rollout evaluation.

## Timing and uncertainty

The planning clock includes generating candidates, physics, learned scores, selection and building the decision log. Search p95 pools post-probe searches, including those that reject every finalist. Probe calls and pre-search stops appear in the all-call timing series. Sensing, rendering, visual servo updates, arm motion and startup lie outside the planning clock. A call at exactly 150 ms misses the strict deadline.

The score includes Wilson 95% intervals for each individual success rate and a two-sided exact McNemar test of the discordant pairs. Positive improvements favor the second controller in each comparison. Gains increase success and target hits, or reduce errors, breaches and time.

Paired percentile intervals use 5,000 draws with seed 15137. Each draw resamples entire layouts within each friction group, retaining all controllers, actions and timings on the selected layouts. It recomputes pooled contact-angle means and search p95, preserving different numbers of observations per layout. If any draw lacks a required observation the corresponding interval is left unset. These intervals capture layout variability on this host.

## Two ways to investigate the last push

The [pair viewer](../passage_lab/inspect_pairs.py) aligns the two trials by completed strokes, even when one controller stopped earlier. It renders the yaw and center of each body on the same XY scale. The target trace drops displacements below 1 mm between displayed points. The decision label and forecast belong to the selected stroke. Future points may change at the next observation. The peak and verdict use the full-resolution data.

The [expanded search](../passage_lab/terminal.py) is an exploratory analysis designed during capture. It checks V46 trials which used all five pushes, missed the target without a breach and had no feasible reviewed central prediction within 10 mm on the last push. This is a deliberately selected failure population. We keep the online policy and reported results frozen.

Reconstruct the fifth decision from the first five settled RGB-D images, the four executed strokes and their hand impulses. Use the logged choice of target or neighbor for each stroke to rebuild the material posterior and check it against the recorded posterior. Sweep 19 directions (−72° to 72° in 8° increments relative to the goal), 11 offsets (−35 to 35 mm) and five travel corrections (−14 to 14 mm). Apply the same contact and workspace screen. Remove duplicate commands, then evaluate every remaining command under all five material hypotheses with the online solver and forecast corrections.

Keep only commands whose raw displacement peaks **and** corrected endpoints stay within 20 mm in every lane. Count a central hit if the central lane's final target error is within 10 mm. Count an all-five hit if the **same command** satisfies this in every lane. The best command stored in the diagnostic minimizes central error among feasible candidates. No alternative is sent to the robot. This search can identify overlooked predictions, but cannot prove impossibility or establish the success of an unexecuted action. Its cost lies outside online timing.

## Reproduce the audit

Run these commands from the repository root with the saved models and captures.

```powershell
python -m unittest discover -s tests -p 'test_passage_score*.py'
python -m passage_lab.score reference/passage --block paired --split low
python -m passage_lab.score reference/passage --block ablate
python -m passage_lab.score reference/passage
python -m passage_lab.replay reference/passage
python -m passage_lab.terminal reference/passage
python -m passage_lab.inspect_pairs reference/passage
python -m passage_lab.figure reference/passage
```

The full audit verifies the input hashes and recomputes both studies. The figure reads the two scored blocks and checks the physical pass counts. For a separate experiment, run [passage_franka.py](../passage_franka.py) in Isaac Sim with the V45 weights and six renders. Use both `--split low` and `--split high` under `paired`, then add `--ablate` for both splits under `ablate`. Give each capture an unused output directory. Run `python -m passage_lab.score <root> --publish` once after completing both blocks, then `python -m passage_lab.terminal <root> --publish` for the exploratory check. Existing score files are protected. Use `--block paired --split dev --partial` for a development recording without publishing scores.
