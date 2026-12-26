# V87–V88 · Learning from the last action before Franka stops

[Physical restarts](../reference/recovery/branches/scores.json) · [Measured returns](../reference/recovery/branches/returns.json) · [Optimizer](../recovery_lab/train.py) · [Training trace](../reference/recovery/learning/training.json) · [Weights](../reference/recovery/learning/weights.npz) · [Tests](../tests/test_recovery_train.py)

**Three of 13 alternative branches reached the goal within the displacement limit.** The original commands passed on zero restarts. Every pair starts before the last executed action of a failed V84 episode. These deliberate interventions supply training examples. The [V88 study](RECOVERY_RESULTS.md) measures closed-loop performance on independent layouts.

## Which decision should change?

The [selection code](../recovery_lab/branch.py) examines V84 cases 000–021 of each family. The risk and return models never see cases 022–026 as V87 branch parents. Each selected run missed the goal, stayed within 20 mm neighbor drift throughout and stopped with pushes left. We required a post-probe action immediately before the stop and a different feasible first command in the same verified pool. We took every qualifying layout.

| V84 family | Change push 3 | Change push 4 |
|---|---|---|
| Low | — | 013, 014 |
| High | — | 003, 018 |
| West | 021 | 007, 011, 013 |
| East | 016 | 000, 002, 012, 014 |

The alternative score combines 0.40 times predicted return, 0.35 times predicted joint success probability and 0.25 times [geometric contrast](../cycle_lab/branch.py). It subtracts 0.015 per millimeter of mean motion under the two largest first-step drift forecasts, 0.008 per millimeter of predicted residual error capped at 80 mm and six times the guard cost in meters. The median change in heading was 34°. Three alternatives switched which object the paddle would push.

Each reset restores body and joint state, samples RGB-D again and executes the selected action with the V84 visual feedback rule. The frozen V84 planner controls subsequent pushes. Order alternates within each scene. The overhead of forcing a recorded command is excluded from the real-time benchmark. The [independent replay](../recovery_lab/branch_score.py) checked 37 live pushes, 22,911 new physics ticks, 78 visual updates and 30 replans. The original prefix contributes to drift measurement.

| Quantity across 13 starts | V84 archive | Original on restart | Alternative on restart |
|---|---:|---:|---:|
| Joint passes | 0 | 0 | 3 |
| Drift breaches | 0 | 1 | 1 |
| Continued with another push | 0 | 4 | 4 |
| Mean final goal error | 28.94 mm | 28.94 mm | 26.34 mm |
| Mean discounted return from the fork | −0.4577 | −0.4990 | −0.1966 |

The alternative finished closer in six pairs. Its mean return gain was 0.3024 and its median gain was zero. On [West 021](../reference/recovery/branches/west/alternative-021.json), a different third push led to a 4.37 mm finish with 11.59 mm peak drift. On High 018, the alternative reduced the goal error from 54.56 to 37.48 mm while raising peak drift from 13.06 to 26.91 mm. It earned a lower return.

The two branches had identical body states and joint positions at the fork. The maximum difference in fresh visual pose estimates was 0.4053 mm and 0.4466°. The joint velocity estimate comes from two adjacent physics ticks. Even the repeated original command can leave a different state from the archived one. The largest final positional deviation over all bodies was 44.50 mm on Low 013. The comparison uses both new runs from a common restore. It cannot recover the exact alternative outcome of the historical execution.

### Where did the three recoveries happen?

Each row shows target distance in millimeters **after** the indicated push, first for the repeated original command and then for its alternative. The fourth and fifth actions after a third-push intervention were replanned from fresh images. A dash means the arm stopped before executing that action.

| V84 training layout | Changed push | After push 3 | After push 4 | After push 5 |
|---|---:|---:|---:|---:|
| [High 003](../reference/recovery/branches/high/alternative-003.json) | 4 | 30.815 / 30.815 | 10.205 / **9.375** | — |
| [West 013](../reference/recovery/branches/west/alternative-013.json) | 4 | 25.803 / 25.803 | 22.249 / 16.391 | 15.568 / **9.506** |
| [West 021](../reference/recovery/branches/west/alternative-021.json) | 3 | 22.372 / 26.445 | 21.814 / 28.912 | 22.646 / **4.367** |

High 003 crossed the 10 mm threshold on push four and then stopped. On West 013, the alternative reduced the gap on push four and push five completed the placement. On West 021, the alternative was farther away after both pushes three and four. Its fifth push reduced the gap by 24.545 mm. Judging only the first action at the fork would have favored the losing branch. All three winning sequences used target strokes at and after the restart. The comparison changes one command and allows all subsequent decisions to adapt, so it measures the full continuation. The last push was not varied independently.

## Two rounds of return learning

The [discounted return](../budget_lab/train.py) rewards progress, charges 0.035 per push and includes the final goal outcome plus a 0.55 penalty for any drift breach. The discount is 0.94. The prepared replay contains 2,540 older decisions and 92 older branch pairs. Starting with [V83](../reference/bound/learning/weights.npz), the first round adds 101 V84 decisions and four new branch pairs from Low and High. Round two starts from the first retained checkpoint and uses all four families, 233 V84 decisions and 13 new pairs. Both batches of branches were collected using V84 before optimization.

Each round takes 160 Adam steps at 0.00035. A step draws 48 older decisions, 16 recent examples, 12 historical pairs and four current pairs. The model learns a return estimate, an action logit and a joint-pass probability. The loss combines execution feedback, a teacher penalty, paired return optimization and a derivative through the planner's cost. Only the two executed branches receive return labels. Every feasible candidate contributes to the centered score. A 6 mm temperature converts the two reconstructed planner costs into a probability for the training objective. This probability is a training device. The deployed controller chooses its lowest-cost feasible plan.

| Decision | Return coefficient | Policy coefficient | Joint-pass coefficient |
|---|---:|---:|---:|
| Third push | 1.80 | 0.377 | 2.00 |
| Fourth push | 4.20 | 0.667 | 9.00 |

Coefficients are in millimeters. The three score changes relative to the feasible mean are clipped to ±0.7, ±3 and ±0.5 respectively. The [tests](../tests/test_recovery_train.py) reconstruct both costs, check the gradient by central differences and exercise the retention vetoes. The control uses the same incoming checkpoint and mini-batches as its candidate and omits the direct planner gradient.

## Retain or roll back

Each candidate must keep the return RMSE, policy negative log likelihood, Brier score and late Brier score within 0.008, 0.020, 0.005 and 0.010 of its incoming model on **each** retention cohort. The old paired expected return may decline by at most 0.0005. The cost-based expected return over the current intervention pairs may not decrease. Any veto restores the incoming weights for the next round. The final weights passed both offline checks and the cumulative retention test against V83. Promotion to a default controller is a separate decision.

| Retention set | Decisions | V83 return RMSE | V88 return RMSE | V83 Brier | V88 Brier |
|---|---:|---:|---:|---:|---:|
| Older archives | 431 | 0.58858 | 0.58597 | 0.14491 | 0.14477 |
| V80 | 47 | 0.60572 | 0.60917 | 0.13846 | 0.14268 |
| V84 | 51 | 0.60170 | 0.59019 | 0.14396 | 0.14030 |

Both V80 scores worsened within the allowed tolerances. Late Brier scores also worsened on all three cohorts. On the 13 training pairs, the cost-based expected return rose from −0.41482 under V83 to −0.41258 under V88. The second-round control reached −0.41401. These small improvements are in-sample estimates and do not prove a gain in success rate.

## Second-push contact

The [V85 online penalty](RECOVERY_CONTROL.md) estimates whether a neighbor will move more than 20 mm from reset. The separate [offline classifier](../recovery_lab/impact.py) asks whether **any two scene objects touch during the second stroke**. It uses the same 17 pre-dispatch features. Its output never entered planning, training of the controller or promotion.

The [sensor](../pose_lab/arm.py) stores symmetric magnitudes of normal impulses in N·s. The entry at tick $t$ covers the transition to $t+1$. We use the three distinct object pairs above the diagonal, excluding the paddle. Following the [physical scorer](../horizon_lab/score_metrics.py), a positive label requires an impulse above $10^{-7}$ N·s on any tick of the action, including approach and settling. Sustained contact counts even without a new onset. This label measures contact, not impact severity.

The [fit](../reference/recovery/risk/impact.json) uses 1,280 second pushes from V60 through V80. The constant baseline predicts the training frequency, 948/1,280. On the 210 held-out V84 second pushes, 151 made contact and 23 exceeded the drift limit. All 23 breaches involved contact. The remaining 128 contacts stayed within the limit. The frozen 0.50 cutoff detected 139 of the 151 contacts with 16 false positives. Brier score was 0.07572 against 0.20248 for the constant baseline.

| [V88 independent evaluation](../reference/recovery/risk/impact_test.json) | Executed push 2 | Contacts | Contact without breach | Contact with breach | Brier | Constant Brier |
|---|---:|---:|---:|---:|---:|---:|
| V46 actions | 105 | 63 | 58 | 5 | 0.09644 | 0.25978 |
| V88 actions | 105 | 73 | 67 | 6 | 0.05689 | 0.21394 |
| Both arms | 210 | 136 | 125 | 11 | 0.07667 | 0.23686 |

We excluded the three trials per arm that stopped before push two. All 136 contacts included a new onset. No second-push breach occurred without contact on this panel. The contact classifier detected 70 of 73 events on V88 commands, with six false positives out of 32 negatives. It detected 56 of 63 on V46 commands, with seven false positives out of 42 negatives. Most contacts stayed within the drift limit, so treating every predicted contact as a failure would reject many compliant pushes.

## Policy weight swap

The [checkpoint audit](../reference/recovery/policy.json) reconstructs the V88 planner's costs from the issued candidate sets, retaining physical verification, forecasts, drift risk and recovery terms. It changes the return network alone. V83 is the incoming checkpoint and the control omits the direct planner gradient in the second update. Error estimates condition on actions actually taken by V88. The 95% intervals resample whole layouts within each family 5,000 times.

| On V88 actions | V83 | Control | V88 | V88 minus V83, 95% interval |
|---|---:|---:|---:|---:|
| Discounted return RMSE | 0.49854 | 0.49475 | 0.49640 | [−0.00844, +0.00419] |
| Joint-pass Brier score | 0.11253 | 0.11099 | 0.11146 | [−0.00359, +0.00146] |
| Late Brier score, 115 commands | 0.05942 | 0.05959 | 0.05998 | [−0.00110, +0.00234] |

Across 310 post-probe commands, swapping V83 for V88 changed two winning queues and one first command. The switch came on [High 007, push five](../reference/recovery/paired/high/full-007.json). Both the control and V88 selected the same stroke there, and the V88 execution failed. Removing the full learned scoring contribution including the neighbor surcharge changed ten first commands. All three prediction intervals include zero. The control scored slightly better on return RMSE. The higher in-sample return in round two provides little evidence of a better action policy on these independent states.

## Reproduce the study

From the repository root with the [analysis environment and native solver](../CONTRIBUTING.md), verify the physical archive, train again without writing new weights and reconstruct the chosen commands.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m recovery_lab.branch_score reference/recovery/branches
python -m recovery_lab.train
python -m recovery_lab.impact
python -m recovery_lab.impact --test
python -m unittest discover -s tests -p 'test_recovery_train.py'
python -m unittest discover -s tests -p 'test_recovery_impact.py'
python -m recovery_lab.policy_audit reference/recovery
```

For a new offline contact fit, run `python -m recovery_lab.impact --publish` once using the archives through V84. Run `python -m recovery_lab.impact --test --publish` after collecting the complete V88 paired panel. The second command only evaluates the frozen model.

To collect new examples from the V84 archive, edit the simulator path and choose an unused directory.

```powershell
$sim = 'C:/omninverse/python.bat'
$root = 'runs/v87-new/branches'
foreach ($s in 'low','high','west','east') {
    & $sim -B -u recovery_branch.py --out "$root/$s" --split $s --model reference/bound/learning/weights.npz --renders 6
    if ($LASTEXITCODE -ne 0) { throw "Branch recording failed for $s" }
}
python -m recovery_lab.branch_score $root --publish
```

For a fresh fit in a separate checkout, keep all historical archives through V84, use an empty `reference/recovery` and set `$root = 'reference/recovery/branches'` above. Run `python -m recovery_lab.train --publish` once. Collect new paired trials with the retained weights before saving the fixed-candidate comparison with `python -m recovery_lab.policy_audit reference/recovery --publish`.
