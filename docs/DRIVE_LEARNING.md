# V79 · Can another fourth push rescue an under-pushed target?

[Intervention protocol](../drive_lab/branch.py) · [Physical replay](../drive_lab/branch_score.py) · [Measured returns](../reference/drive/branches/returns.json) · [Training](../drive_lab/train.py) · [Checkpoints](../reference/drive/learning/)

**Changing the fourth push reduced final target error in 12 of 20 paired restarts. Both arms passed on the same single layout.** The alternative increased neighbor breaches from one to two. On [108 independent V80 layouts](#did-v79-change-the-deployed-choices-on-108-v80-layouts), replacing the seed with the adapted weights changed none of 281 recorded post-probe commands.

## How the experiment selects failures

The first 22 layouts in each [V76 full-controller family](../reference/stage/paired/) are eligible for development. The final five stay in retention. Selection requires an executed fourth push, final target XY error over 10 mm and both neighbors staying within 20 mm of their reset centers at all physics ticks. The archived planner must have offered another feasible first command with predicted peak drift at most 20 mm. High 005 and East 017 lacked such an alternative. All 20 remaining failures entered the study, with six Low, seven High, three West and four East cases.

In 17 source episodes Franka executed push five while every feasible finalist reported zero hit mass across its material hypotheses. In three others the planner stopped after push four. Eleven targets finished more than 10 mm short along the initial goal direction. This projection separates forward under-push from lateral error. The `under_10mm` field counts cases whose positive projected shortfall exceeds 10 mm.

The [V71 selection rule](../cycle_lab/branch.py) scores each distinct fourth command using predicted return, 0.25 times joint-pass probability and 0.20 times a geometry contrast score. It subtracts 0.015 per predicted millimeter of neighbor drift above 16 mm. Contrast combines direction change, lateral start offset and stroke length change with weights 0.40, 0.35 and 0.25. The components saturate at 25°, 18 mm and 15 mm respectively. Ties favor lower total cost and lower candidate index.

## What actually ran in Isaac Sim

Both arms restore the archived rigid poses and velocities, the nine arm joint positions and a finite-difference estimate of joint velocities immediately before push four. Each starts with a new RGB-D observation. The repeat executes the archived fourth command. The alternative executes the selected replacement. The frozen V76 planner then uses the measured state and impulse for each branch's independent fifth decision. Execution order alternates within each family. Reported work excludes the archived prefix.

| [Physical results](../reference/drive/branches/scores.json) | Repeat | Alternative |
|---|---:|---:|
| Joint successes | 1/20 | 1/20 |
| Neighbor breaches | 1 | 2 |
| Mean final target error | 26.23 mm | 25.98 mm |
| Fifth commands executed | 16 | 16 |
| Fifth decisions with any feasible predicted hit | 1 | 2 |
| Final forward shortfall over 10 mm | 12 | 12 |

The 40 continuations required 72 new pushes, 40 fifth decisions, 200 visual corrections and 44,763 physics ticks. The alternative improved immediate distance in eight pairs. The median final error reduction was 1.26 mm and the mean reduction was 0.25 mm. Measured fourth-push return increased in 11 pairs. The median return change was +0.00715 and the mean was −0.02392. [Low 015](../reference/drive/branches/low/alternative-015.json) introduced a breach and lost 0.47833 return. Both arms passed on [High 011](../reference/drive/branches/high/factual-011.json).

The two restored rigid states and joint positions matched exactly at the restart. The maximum paired tool discrepancy was below 0.001 mm. Independent sensor estimates differed by up to 0.165 mm and 0.175°. Restoring those variables cannot guarantee identical hidden simulator state. A repeated stroke produced up to 7.40 mm of body discrepancy after the push and 23.21 mm at termination versus the original episode. The comparison uses two fresh physical suffixes. The original failures identify starting states.

## How returns enter training

The [V71 pair objective](CYCLE_LEARNING.md#how-paired-feedback-enters-the-gradient) uses each pair's observed fourth-push returns under a two-action softmax. Each arm contributes one forced action on its shared archived observation. Neither prefix nor replanned fifth action is duplicated in branch replay. The [discounted target](../budget_lab/train.py) includes progress, a per-push cost, a terminal reward or miss penalty, and a penalty for violating the displacement limit. Discounting starts at the selected command with a factor of 0.94.

| Source | Fitting layouts | Retention layouts | Fitting decisions | Retention decisions |
|---|---:|---:|---:|---:|
| [V46 through V72](STAGE_LEARNING.md#where-the-data-came-from) | 624 | 128 | 1,776 | 381 |
| V76 full | 88 | 20 | 264 | 50 |
| **Historical total** | **712** | **148** | **2,040** | **431** |

Adding 56 prior pairs and 20 new pairs contributes 152 decisions. The seed therefore fits 2,192 replay decisions. These pairs share development layouts. V79 qualification, V80 paired evaluation and V80 ablations stay outside fitting and retention.

The three heads predict discounted return, a policy logit and the probability of joint success. Adam trains the seed for 500 updates at 0.0023 with 64 replay decisions per step. Each online round uses 112 updates at 0.00022 with 48 replay and 16 fresh decisions. Each update also samples 16 branch pairs. [V75's exploration correction](STAGE_LEARNING.md#how-the-probability-of-the-executed-action-enters-the-update) uses the recorded action probabilities and clipped importance ratios. Prior acquisition actions re-enter as ordinary offline experience. The incoming model supplies distillation targets.

## Active collection and rollback

Each acquisition round includes eight Low and eight High layouts. A mixed decision gives multiple feasible queues positive probability. Queues can share the same first action. The first round uses the seed, and the second starts from the retained first update. The layouts, materials and target shapes differ between rounds. A change in acquisition pass count cannot isolate the policy effect.

| Collection | Joint passes | Breaches | Post-probe commands | Mixed decisions | First commands different from greedy |
|---|---:|---:|---:|---:|---:|
| [Round 1](../reference/drive/round1/) | 6/16 | 5 | 40 | 28 | 6 |
| [Round 2](../reference/drive/round2/) | 7/16 | 4 | 42 | 29 | 5 |

The [acquisition audit](../reference/drive/learning/acquisition.json) replayed the RGB-D frames and hand impulses of the 32 exploration and 24 qualification runs using each incoming policy. It verified 237 planning calls, 197 strokes, 352 visual updates and 123,950 physics ticks. Only exploration supplied new learning examples.

Fitting reduced return RMSE on the new actions from 0.57831 to 0.56840 in round one and from 0.69217 to 0.67051 in round two. Round two also replayed all 40 first-round actions, bringing replay to 2,232 decisions. Greedy selection on each round's frozen candidate pools changed 0/40 and 1/42 commands respectively when we replaced the incoming model with the retained update.

The guard compares each update with the immediately preceding model. It restores that model if any historical error exceeds its permitted increase or the two-action expected return across all 76 training pairs decreases. Action NLL measures agreement with historical choices and Brier measures squared joint-pass probability error. The 431 retention decisions include 157 actions at pushes four and five.

| Model | Return RMSE | Action NLL | Brier | Late Brier | Pair return | Decision |
|---|---:|---:|---:|---:|---:|---|
| Maximum increase or return drop | 0.00800 | 0.02000 | 0.00500 | 0.01000 | 0 | |
| [Seed](../reference/drive/learning/seed/training.json) | 0.58790 | 0.73799 | 0.14490 | 0.10435 | −0.377259 | Initial |
| [Round 1](../reference/drive/learning/round1/training.json) | 0.58535 | 0.73467 | 0.14461 | 0.10471 | −0.376704 | Keep |
| [Round 2](../reference/drive/learning/round2/training.json) | 0.58540 | 0.73420 | 0.14438 | 0.10422 | −0.376609 | Keep |

Both updates passed. The policy head ranked the higher-return arm first in 45 of 76 pairs at all three stages. **On the 20 newest pairs alone the mean expected return fell slightly**, from −0.387624 to −0.388007, and the policy ranked 11/20 correctly at every stage. The value head went from 9 to 10 correct pairs. These are training diagnostics. Both arms shared the same binary pass label in every new pair.

## Does the logged exploration distribution matter?

The [offline control](../reference/drive/learning/behavior_control.json) refits each round with identical starting weights, trajectories, rewards, sampled batches and branch examples. The first condition reproduces the logged update. The second treats the new actions as historical replay using an imitation term and clipped advantages. It drops the correction for the actual sampling probabilities. Both controls passed all five checks.

| Update with the historical policy rule | Return RMSE | Action NLL | Brier | Late Brier | Pair return |
|---|---:|---:|---:|---:|---:|
| Round 1 | 0.58554 | 0.73285 | 0.14467 | 0.10463 | −0.377082 |
| Round 2 | 0.58568 | 0.73262 | 0.14457 | 0.10427 | −0.376447 |

The logged updates produced slightly lower return RMSE and Brier in both rounds. The historical rule had lower action NLL both times and higher pair return in the second round. These controls reuse the same data. Neither control checkpoint was deployed.


## Did V79 change the deployed choices on 108 V80 layouts?

**All three checkpoints chose the same first command on all 281 recorded post-probe actions.** Two layouts ended after the probe. The remaining 106 supplied the actions. The [policy audit](../drive_lab/policy_audit.py) holds the observation, candidate pool, feasibility, corrected paths and other costs fixed. It reconstructs the world and risk fees, checks bounds on staging and drive costs, and recomputes all three network outputs. The final checkpoint must reproduce the archived winner, costs and physical command.

The [audit report](../reference/drive/policy.json) also removes the three value, policy and pass-probability adjustments, including the obstacle fee within the value adjustment. Doing this changes ten queues but only **nine first commands (3.20%)**, across nine layouts. One changed command acts on a different object. The learned terms have some influence, but the two latest updates never changed a greedy choice on these observations.

| Push | Executed commands | Different from seed | Different with V79 costs removed |
|---|---:|---:|---:|
| 2 | 106 | 0 | 2 |
| 3 | 86 | 0 | 2 |
| 4 | 61 | 0 | 4 |
| 5 | 28 | 0 | 1 |

### Accuracy on the same executed commands

Each checkpoint predicts return and terminal success for the same executed actions. The late subset covers 89 actions on pushes four and five. Intervals use 5,000 paired bootstrap draws of whole layouts within each of the four scenes. Each draw recomputes decision-weighted errors. Negative differences favor round two.

| Metric | Seed | Round 1 | Round 2 | Round 2 minus seed [95% interval] |
|---|---:|---:|---:|---:|
| Return RMSE | 0.54309 | 0.54241 | 0.53745 | −0.00563 [−0.01410, +0.00315] |
| Brier | 0.12322 | 0.12364 | 0.12197 | −0.00125 [−0.00354, +0.00101] |
| Late Brier | 0.06974 | 0.07053 | 0.07127 | +0.00152 [−0.00110, +0.00393] |

The overall point estimates improved and late Brier worsened. All three intervals include zero. These exploratory comparisons condition on the trajectories actually executed. They provide no evidence that the latest updates increased closed-loop success.


## Reproduce

Use the [analysis environment](../requirements-world.txt) and a C++17 compiler on PATH. Commands below verify archived outputs. The stage commands refit in memory and compare the final parameters and reports.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m drive_lab.branch_score reference/drive/branches
python -m drive_lab.train --stage seed
python -m drive_lab.train --stage round1
python -m drive_lab.train --stage round2
python -m drive_lab.train --audit
python -m drive_lab.train --control
python -m drive_lab.acquisition
python -m drive_lab.policy_audit reference/drive
python -m unittest discover -s tests -p 'test_drive_train.py'
```

To generate new physical branch records, run from the repository root using your Isaac Sim Python environment and a fresh destination. The runner requires the original V76 checkpoint and six render passes.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v79-branches'
$model = 'reference/stage/learning/round2/weights.npz'
foreach ($split in 'low','high','west','east') {
    & $sim -B -u drive_branch.py --out "$root/$split" --split $split --model $model --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Capture failed for $split" }
}
python -m drive_lab.branch_score $root --publish
```

Fresh physics runs can differ from the reference. Training reads the frozen branch archive under `reference/drive/branches`. In a new checkout without generated learning outputs, add `--publish` once to each training stage. Collect each exploration round with the preceding retained checkpoint before fitting the next update.
