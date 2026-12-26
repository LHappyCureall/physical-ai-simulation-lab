# V83 · Can Franka learn from a different fourth push?

[Physical restarts](../reference/bound/branches/scores.json) · [Measured returns](../reference/bound/branches/returns.json) · [Optimizer](../bound_lab/train.py) · [Training record](../reference/bound/learning/training.json) · [Weights](../reference/bound/learning/weights.npz) · [Tests](../tests/test_bound_train.py)

**The alternative push avoided two drift breaches but lost the only successful placement.** We used both outcomes to train the policy. The retained model reduced return error on the recent retention set. Its score on earlier layouts deteriorated slightly. The [V84 comparison](BOUND_RESULTS.md) evaluates each new layout with frozen weights.

## What ran in Isaac Sim

Starting from the first 22 [V80 layouts](../reference/drive/paired/) per family, we selected all episodes with an executed fourth push, final target error above 10 mm, no neighbor displacement over 20 mm at any physics tick, and another feasible fourth command. Each alternative had to differ in its first physical stroke and predict peak drift at most 20 mm. Cases 022–026 in each family stayed out of training and branch selection.

| Family | Selected V80 layout numbers |
|---|---|
| Low | 000, 004, 005, 020 |
| High | 001, 005, 007, 008, 010 |
| West | 000, 015, 019 |
| East | 003, 005, 012, 021 |

The [selection rule](../bound_lab/branch.py) combines half the predicted return, 0.2 times the predicted pass probability, a heading bonus up to 0.2 at 30°, and 0.1 times the [V71 geometry contrast](../cycle_lab/branch.py). It deducts 0.020 per millimeter of average drift across the two largest first-step material predictions and eight times the V80 guard cost in meters. Ties favor lower total planning cost and then earlier review order. The median heading change was 31.84°. Four alternatives changed which body the arm pushed. Seven reduced the two-hypothesis drift estimate. The rule permits a larger drift estimate in exchange for other gains.

Each pair restarts from the same state after push three. The arm replays either the original or alternative fourth command, then V80 replans push five from the resulting observation. Execution order alternates within each family. We compare the two live suffixes. The recorded prefix contributes to the displacement constraint but does not count as new execution. These 32 runs include 50 live strokes, 30,970 physical ticks, 126 visual updates and 32 further planning calls. The 240 Hz pose and impulse records come from simulation.

| Quantity | Archived V80 | Original command on restart | Alternative on restart |
|---|---:|---:|---:|
| Joint passes | 0 | 1 | 0 |
| Neighbor drift breaches | 0 | 2 | 0 |
| Fifth pushes executed | 10 | 9 | 9 |
| Cases with a predicted fifth-push hit | 1 | 1 | 1 |
| Mean final XY error on restart | — | 27.10 mm | 34.23 mm |

The alternative placed the target closer immediately in 4 of 16 pairs and at termination in 6 of 16. Its median final improvement was −1.50 mm. In Low 004 the original command on restart finished 5.55 mm from the goal while the alternative finished 42.17 mm away. The alternative increased discounted fourth-push return in seven pairs. Mean and median return differences were −0.0700 and −0.0056.

### How closely can a restart reproduce the original run?

The two restart arms have identical simulated body and joint states at the fork tick. The largest measured difference between their fresh RGB-D pose estimates was 0.175 mm in position and 0.237° in orientation. Tool centers differed by at most 0.00020 mm. Restoration sets poses and velocities and estimates joint velocity from neighboring ticks. The simulator can then diverge from the archived path. Across all bodies, the maximum deviation between a replayed original command and the archive reached 27.80 mm immediately and 35.84 mm at termination, both on West 015. These pairs measure the effect of changing a restored command under restart variability. They cannot establish exactly what would have happened during the earlier episode.

## What V83 learns

The V79 teacher already emits a discounted return, policy logit and joint-pass probability per feasible queue. A high policy logit can still leave the corresponding queue far behind after geometry and risk costs. V83 adds a derivative through the actual centered, clipped learned terms used in fourth-push ranking.

Each pair uses the same archived observation and candidate set. The training code checks those features against the recorded teacher outputs. Let `z` be the three scores of a queue. Subtract their means across **every feasible queue** in that decision. Clip the three deviations symmetrically at 0.7, 3 and 0.5. The learned benefit in millimeters is 4.2 times the clipped return deviation, 0.667 times the logit deviation and 9 times the probability deviation. The fixed cost equals the original cost plus the teacher benefit, keeping the neighbor surcharge and other planning terms in place.

For each replayed arm subtract this fixed cost from its learned benefit. A two-action softmax over the resulting scores uses a 6 mm temperature. With original-command probability *p* and measured discounted returns *A* and *B*, the direct loss is the negative mean of *pA + (1−p)B*. Gradients pass through centering, clipping and the probability head. Only the two physically executed arms get return labels. These conditional expectations hold all other planner costs fixed and do not estimate the pass rate of the deployed controller.

The [return definition](../budget_lab/train.py) gives up to 0.18 per step for approaching the goal, charges 0.035 per push, and discounts later rewards by 0.94. The final term adds 1 for a joint pass. Failure costs 0.30 plus a distance penalty capped at 0.45. Any neighbor drift breach costs another 0.55. No gradient traverses Isaac Sim.

## Fit, control and retention

* The replay store contributes 2,274 previous decisions. It includes both arms of 76 older intervention pairs and 82 previous exploration decisions.
* V80 adds 234 executed decisions from development layouts. The new restarts add 32 labeled arm choices. The 47 executed decisions on 20 recent retention layouts and 431 historical retention decisions never enter an optimizer batch.
* Both fits start from the [same V79 teacher](../reference/drive/learning/round2/weights.npz). Each runs 240 Adam steps at 0.0004 with the same random seed and batches. Each step draws 48 previous decisions and 16 from the new decision and fork pool. It also uses 12 old and four new intervention pairs for the [paired actor objective](../cycle_lab/train.py) and distills previous predictions on replay.
* The direct model additionally evaluates all 16 new physical pairs at every update with a loss multiplier of 1.75. The [control](../reference/bound/learning/control.npz) omits only that derivative.

| Measure | V79 teacher | Control | V83 |
|---|---:|---:|---:|
| V80 retention return RMSE | 0.61477 | 0.61499 | 0.60572 |
| V80 retention Brier score | 0.14468 | 0.14252 | 0.13846 |
| V80 last two pushes Brier score, 12 decisions | 0.04879 | 0.04789 | 0.04383 |
| Historical retention return RMSE | 0.58540 | 0.58636 | 0.58858 |
| Historical retention Brier score | 0.14438 | 0.14462 | 0.14491 |
| Old paired expected return under the actor logits | −0.37661 | −0.37690 | −0.37654 |
| New paired expected return under the MPC softmax | −0.46301 | −0.46195 | −0.45477 |

The [retention test](../clearance_lab/train.py) allows increases of at most 0.008 in return RMSE, 0.020 in negative log likelihood of recorded action choices, 0.005 in the Brier score and 0.010 in the late Brier score. We check both retention cohorts separately. Any reduction in old actor-pair reward or new MPC pair reward vetoes the update. V83 passed. The control failed on old paired reward. The paired reward checks use training pairs and serve as consistency tests. The independent test uses new V84 layouts.

## Did the update change Franka's choice?

The [V84 checkpoint audit](../reference/bound/policy.json) reconstructs the cost of each reviewed plan on the recorded RGB-D states. It retains the feasible set, corrected poses, travel forecast, risk and other fixed costs, then swaps only the policy weights. Across 108 new layouts, 103 had at least one post-probe command. **V83 changed one of 284 commands relative to V79.** The control changed none. Removing the entire learned ranking contribution, including the learned-cost block's neighbor surcharge, changed nine commands. None of these comparisons switched the intended body.

The one switch was [High 024, push three](../reference/bound/paired/high/full-024.json). V79 and the control preferred a target stroke at 53.10° in the table frame. V83 selected one at 60.31°. The winning cost margin was only 0.000965 mm in planner units. Franka executed the V83 stroke and finished 1.04 mm from the goal with 17.73 mm peak neighbor drift. In a separate [one-push experiment](BOUND_CONTROL.md#checkpoint-interventions), we restored this state twice without visual correction. V83 reached 1.58 mm and V79 reached 2.52 mm. Both stayed within the drift limit. This one disagreement cannot establish a gain in closed-loop success.

| Prediction on the actions V84 executed | V79 | Control | V83 | V83 minus V79, 95% interval |
|---|---:|---:|---:|---:|
| Discounted return RMSE | 0.56410 | 0.56041 | 0.55691 | [−0.01326, −0.00135] |
| Joint-pass Brier score | 0.11910 | 0.11788 | 0.11789 | [−0.00321, 0.00078] |
| Late Brier score, 100 commands | 0.08502 | 0.08464 | 0.08454 | [−0.00233, 0.00125] |

The [paired bootstrap](../fork_lab/policy_audit.py) resamples complete layouts within each family 5,000 times, including layouts without post-probe decisions. Return error decreased by 0.00719. Both Brier intervals include zero. The improvement in measured return prediction had little effect on which action the robot issued.

## Reproduce the policy study

Use the [analysis environment](../CONTRIBUTING.md) with the native contact verifier, CUDA and numerical library thread counts of one. Run from the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m bound_lab.branch_score reference/bound/branches
python -m bound_lab.train
python -m unittest discover -s tests -p 'test_bound_train.py'
python -m bound_lab.policy_audit reference/bound
```

To collect new interventions, use your Isaac Sim launcher and choose an unused output folder. The command below writes only new restarts and their physical audit.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v83-branches'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u bound_branch.py --out "$root/$s" --split $s --model reference/drive/learning/round2/weights.npz --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Branch recording failed for $s" }
}
python -m bound_lab.branch_score $root --publish
```

For a fresh fit, use a separate checkout with archives through V80 and an empty `reference/bound`. Set `$root = 'reference/bound/branches'` in the capture script, then run `python -m bound_lab.train --publish`. The new controller checkpoint is `reference/bound/learning/weights.npz`. Fresh execution and the resulting retention decision can differ from the reference. After collecting the complete V84 matched comparison, use `python -m bound_lab.policy_audit reference/bound --publish` once to save the checkpoint sensitivity analysis.
