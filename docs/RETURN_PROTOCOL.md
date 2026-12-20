# V48 · Can the final pushes recover lost ground?

[Reset schedule](../return_lab/robot.py) · [Online controller](../return_lab/planner.py) · [Backward cost](../return_lab/backward.py) · [Scoring](../return_lab/score.py) · [V46 measurement protocol](PASSAGE_PROTOCOL.md)

## Targets and test population

**Joint success of at least 55%** requires **58 or more passes on 104 layouts**. The second goal is a **pooled online search p95 strictly below 120 ms**. Both refer to the full V48 controller on the primary block. The score reports each target separately and compares against a fresh execution of the frozen V46 controller.

Every controller gets up to five pushes, including the initial probe. A trial passes if the final target center is within 10 mm of the goal in XY and each neighbor stays within 20 mm of its own settled reset center throughout the 240 Hz trace. A brief excursion during a deliberate move still counts as a breach. The record includes approach, lift, parking and settling. Early stops and pose losses remain in the denominator. Orientation error is a separate diagnostic.

| Block | Seeds for low / high friction | Layouts per group | Execution order on each reset | Trials |
|---|---|---:|---|---:|
| Primary | 48062 / 48063 | 52 | `v46`, `full` | 208 |
| Separate ablations | 48072 / 48073 | 6 | `noback`, `nobranch`, `noadapt`, `full` | 48 |

Each controller in a block receives matched scheduled poses, target properties and goal. We use the same [geometry family and mass grid](../spatial_lab/robot.py) as V46, with target friction of 0.187 or 0.477. The test measures transfer to new layouts of these three shapes. Before publication the audit compares the scheduled XY centers and goal, rounded to seven decimal places in meters, across **516 layouts**. These include 400 from V38, V40, V42, V44 and V46, plus 116 from V48. Neither the development runs nor the 12 ablation layouts contribute to the primary goals.

## Interventions

| Controller | Behavior |
|---|---|
| `v46` | The V46 full policy, using its original action score, proposal rules and visual feedback. |
| `full` | V48 uses a backward estimate of the cost of reaching the goal disk, a V47 action score trained with alternative model branches and an online adjustment for estimated friction. |
| `noback` | Remove the backward cost and its approach proposals. Retain the V43 reachability estimate. |
| `nobranch` | Substitute a V47 model fitted to executed decisions alone. Its learned cost can still be nonzero. The online contact search still explores alternatives. |
| `noadapt` | Set the friction-dependent adjustment to zero. Keep online property estimation, material hypotheses and RGB-D feedback. |

The backward estimate scores predicted first-stroke poses against possible goal locations and orientations with a limited number of pushes left. Its low-dimensional geometry and travel assumptions make this a planning heuristic. The controller verifies shortlisted queues with five material hypotheses, enforces the predicted neighbor bound and executes the first command. Future pushes can change after the next observation. An imagined trajectory supplies a forecast. Only executed strokes supply physical outcomes.

The auditor checks the saved intervention flags and finalist costs, including rejected candidates. It recomputes adaptation from the logged online friction estimate, using a linear ramp from zero at 0.28 to one at 0.43, clipped at both ends. The `noadapt` setting must remain zero. It checks hashes for both V47 models, the V45 policy, frozen reachability, event and residual models, and the calibration scan. The shared V46 audit also verifies measured reset agreement, physical readback, actions, solver counts, material reviews and the selected queue. The controllers use the same causal [7.5 or 15 Hz servo rule](../passage_lab/servo.py). Image timestamps are checked against actual push phases. Simulator states and inter-object contact labels are used for scoring.

## Progress and opportunities after pushes 3 and 4

A positive longitudinal error means the target has traveled past the goal along the original measured reset-to-goal line. **Undershoot** means it is more than 10 mm short along that line. The shortfall in millimeters is the magnitude of the negative projection, set to zero for overshoot. Lateral error can still prevent a hit.

Each trial records `after["3"]` and `after["4"]`. Each checkpoint uses two denominators.

* **All scheduled layouts.** At a checkpoint the scorer measures the target after settling. If the controller has stopped earlier, its last measured state carries forward. This convention keeps both policies on the same denominator. `executed` counts actual strokes reaching the checkpoint. `passed` and `breached` use the cumulative trace up to this point. A later stroke can lose a hit. The figure shows layout counts above bars and fractions on the vertical axis.
* **Unfinished trials with room to continue.** `pending` requires the specified stroke to have been executed, a target miss and no breach through that stroke. It includes pre-search stops, pose loss and searches that reject all queues. `searched` and `selected` separate those opportunities. `any_reviewed_hit` counts cases with at least one displacement-feasible finalist whose central forecast ends within 10 mm. `selected_hit` applies this test to the chosen queue. Both evaluate the **next decision**, after the checkpoint measurement, using the last predicted pose in the queue. After push 3 that queue may contain two commands. After push 4 only one remains.

The selected first-step reachability estimate is summarized as `mean_q`. Its denominator is the set of selected queues. A missing forecasted hit cannot rule out a different successful action. `successes_from_short` counts observed final passes among the pending trials more than 10 mm short. Compare it with `pending.short_over_10_mm`. The pending groups can differ across controllers, so their rates are descriptive. The paired checkpoint intervals use all scheduled layouts.

The final `last_chance` and `goal_only_last_chance` breakdowns retain the V46 definitions. Consecutive-contact rotation error compares a first-step SO(3) forecast with the next settled orientation when both the current and previous pushes registered inter-object impulses. It includes any within-push corrections. Multi-step open-loop drift is evaluated separately.

## Uncertainty and timing

Wilson intervals describe individual success rates. A two-sided exact McNemar test compares discordant passes. Paired 95% percentile intervals use 5,000 draws with seed 15137, resampling entire layouts within each friction group. Each draw retains all policies and their variable numbers of actions. Positive changes favor the second policy. For example, a positive reduction in shortfall means the target had less ground left to cover along the goal line. If even one draw lacks the required observations, its statistic receives no interval. The small ablation block is exploratory and comparisons are unadjusted.

The planner clock covers candidate generation, physical rollouts, learned scoring, verification, selection and constructing the decision record. It excludes loading, warmup, sensing, rendering, visual corrections and arm motion. Search timing includes post-probe searches that reject all candidates. The all-call series also includes probes and early returns. A 120 ms call misses the strict deadline. The older 150 and 200 ms fields are retained for comparison. Controller order and machine load can influence timing.

## Verification

From the repository root, run the following commands with the original model files and recordings.

```powershell
python -m unittest discover -s tests -p 'test_return_score*.py'
python -m return_lab.score reference/return --block paired --split low
python -m return_lab.score reference/return --block ablate
python -m return_lab.score reference/return
python -m return_lab.figure reference/return
```

The complete audit checks the source hashes and recomputes the scores. The figure checks the physical pass counts, checkpoint undershoot counts and pooled search times before writing `franka.png`. For an independent capture, place the two splits of each block under a new root and run `python -m return_lab.score <root> --publish` once. Publication requires the full schedules with six renders and refuses to overwrite existing scores. A development folder can be inspected with `--block paired --split dev --partial` without publication.
