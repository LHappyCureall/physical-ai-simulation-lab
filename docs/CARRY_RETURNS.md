# V165 · Can a better third push survive the next two?

[Physical assignments](../reference/carry/branches/audit.json) · [Return learning](../carry_lab/returns_fit.py) · [Online action competition](../carry_lab/returns.py) · [Training record](../reference/carry/returns/fit.json)

V164 recovered two lateral misses at West 002 yet lost two passes to under-pushing at West 006 in the [repeated action comparison](EVIDENCE_RESULTS.md). V165 asks how the **same third command affects the rest of the task**. Success depends on both reaching the goal and keeping each neighbor within its drift limit throughout execution.

## What changed on unseen starts?

**The retained policy lost two passes and added two neighbor violations on the holdout.** Both losses came from East 021. The learner switched contacts on five of 18 withheld starts. Four switches left the pass flags unchanged on both executions. The fifth cost a pass twice. No layout gained two passes.

The [physical replay](CARRY_BRANCHES.md) produced 152 eligible comparisons from 76 layouts. The table compares the original assignment with the action selected from the two recorded options. Passes and violations count executions. Each layout has equal weight in the mean return change. The last column averages the worse of each layout's two changes.

| V165 partition | Layouts | Layouts switched | Passes, original → selected | Violations, original → selected | Mean change | Mean of worse changes |
|---|---:|---:|---:|---:|---:|---:|
| Training pool | 50 | 11 | 61 → 62 of 100 | 3 → 1 | +0.03787 | +0.02512 |
| Calibration | 8 | 1 | 10 → 10 of 16 | 2 → 2 | +0.00921 | +0.00737 |
| Holdout | 18 | 5 | 20 → 18 of 36 | 2 → 4 | −0.08763 | −0.08820 |

The training pool includes later batches that failed retention. Four training starts and one held-out start involved pushing a neighbor. Those assignments stayed unchanged. The separately fitted first-execution control switched four held-out starts, passed 18 of 36 and recorded four violations, with a mean change of −0.08641. Repeats revealed variability but did not improve held-out success in this comparison.

### Why East 021 failed

The three return heads together favored the original by 0.072. The risk model predicted **23.8%** breach probability for the [original push](../reference/carry/branches/east/full-030.json) and **6.0%** for the [alternative](../reference/carry/branches/east/full-031.json). The resulting risk adjustment reversed the ranking. The alternative's estimated advantage rose to +0.186, clearing the 0.057 confidence margin. In execution the original kept peak drift at 10.45 and 10.16 mm. The alternative reached 31.11 mm twice. The observed return changes were −1.936 and −1.933.

The contact model predicted 5.94 violations in aggregate across the 68 held-out target actions. Six occurred. That close total concealed the reversed risk ranking at East 021. Among 32 target actions with high estimated friction, 2.40 violations were predicted and none occurred. This subset cannot establish detection sensitivity.

### Why round one survived

The three rounds used 70, 87 and 99 target starts, including 53 rehearsed V161 layouts in every round. The retention panel combined eight V161 and eight V165 calibration starts. Round one improved its mean return by 0.00473 and its mean of worse changes by 0.00381 over keeping the original assignments. It used the central margin multiplier of 1.0. In rounds two and three, all four margin settings failed retention. At the central margin each update would have reduced these two metrics by 0.00659 and 0.00567, respectively, without costing any calibration passes. The learner kept round one. The held-out failure shows that passing this small panel was insufficient to establish safe transfer.

The retained stochastic training policy met the projected exposure budget of 0.0025. Weighting the **measured** breach differences by its alternative probabilities gave an increase of 1.17 percentage points. These are training diagnostics for a stochastic policy. The table uses deterministic action choices over the entire V165 pool.

### Rechecking the West examples

Both starts entered round-one training. The following records describe new executions with fresh observations after push two.

* **West 002.** The policy kept the [original command](../reference/carry/branches/west/full-002.json). It finished 2.67 and 18.12 mm from the goal, passing once. The [alternative](../reference/carry/branches/west/full-003.json) initially brought the target closer, but finished 28.37 and 28.59 mm away. V165's most separated alternative differs from the command used by the [V164 return ablation](../reference/evidence/scores/impact.json).
* **West 006.** The same two third commands as in the V164 comparison now yielded different outcomes. The retained [original](../reference/carry/branches/west/full-008.json) finished 8.36 and 15.68 mm away. The [alternative](../reference/carry/branches/west/full-009.json) passed twice at 8.59 and 9.26 mm. Its return advantage changed sign from −0.034 to +1.081. The learner missed one opportunity to recover from under-pushing.

## What the experiments identify

For each eligible V164 history, the simulator rebuilds the physical and sensory prefix through the second push. Franka executes two assignments twice each, with the order reversed on the second run. V164 controls the remaining actions under fresh camera feedback. A final approach veto can replace an assignment. The [audit](../carry_lab/interventions.py) excludes that comparison and keeps the recordings. Policy training requires two complete comparisons per target layout. Diagnostic counts include every eligible comparison, even if its counterpart was excluded.

For every matched start we subtract the original continuation's score from the alternative's score, separately for the two executions. The estimate includes any downstream changes in the fourth and fifth commands and any early stop. It applies to the tested contacts, their shared starting state and the V164 follow-up controller. The [V168 test](CARRY_CONTROL.md) evaluates transfer to new layouts and a changed feedback policy. The V164 action-comparison recordings never enter training because their prefixes can overlap the new assignments.

## Where the reward comes from

The learner reads stop positions and cumulative neighbor displacement from each measured continuation. It uses the following terms in millimeters. Let `d_j` denote distance to goal, `v_j` signed transverse error, `u_j` the remaining forward distance along the initial goal axis and `z_j` the worst neighbor displacement through stop `j`. Let `j=0` mark the end of push three. The preceding distance `d_{-1}` comes from the shared fork.

```text
short(j) = max(0, u[j] − 10 − 30 × (2 − j))
r[j] = 0.16 tanh((d[j−1] − d[j]) / 35)
     − 0.08 tanh(|v[j]| / 18)
     − 0.10 tanh(short(j) / 20)
     − 0.10 clip((z[j] − 12) / 8, 0, 1)
terminal = pass − 0.80 breach − 0.35 tanh(max(0, final_distance − 10) / 20)
return = r[0] + sum(0.92^j × r[j] for later executed pushes) + terminal
```

The allowance of 30 mm per remaining push is a shaping heuristic. The physical pass limits stay at 10 mm final error and 20 mm peak drift. Stops end the sum immediately. The three output heads estimate the immediate, later and terminal contrasts. The [training record](../reference/carry/returns/fit.json) preserves the full two-arm returns and their components. The older scalar `value` in the assignment archive is retained for compatibility and carries no training weight.

## How learning and retention work

1. Group by scene and source before filtering assignments. Within each family, sort the source IDs and index them from zero. Positions 3, 7, 11 and every fourth thereafter are held out. Positions 6, 14 and 22, when present, calibrate the policy. The remainder enters three sequential training rounds. A new test layout cannot enter this loop.
2. Reconstruct stop-level rewards for 53 training and eight calibration starts from [V161](EVIDENCE_BRANCHES.md). The learner retains earlier training cases as each batch arrives. The [V162 risk archive](EVIDENCE_RETURNS.md) supplies 209 earlier layout groups for contact supervision. V161 holdouts stay out of policy fitting and selection.
3. Bootstrap whole layouts in 64 ensemble members. For each sampled layout, use one matched execution for all three heads together. Reduce the weight of inconsistent repeats using their paired return variance. Fit a regularized value model to the separate components and a [KL-regularized actor](../choice_lab/returns_fit.py) to the total contrast. The contact model predicts a drift violation using geometry and estimated friction. Its dual price caps the projected increase in mean training exposure at 0.0025. This projection is a training diagnostic. Actual safety depends on the executed trajectory.
4. Compare four confidence margins on the combined calibration panel. Each candidate must preserve every previous pass, avoid new violations and maintain both the mean return gain and the mean of each layout's worse repeated gain. Select the admissible policy with the largest latter score, breaking ties by mean gain and proximity to the central margin. A failed round retains the last accepted policy. Without any accepted round the final challenger can be studied but cannot qualify for deployment.
5. Train and calibrate the `norepeat` control separately using only the first execution of each complete V161 and V165 pair. Keep the same layout pool and earlier risk archive. Compare both learners on the same two executions of each held-out start. The holdout pass totals count executions while mean gains weight each source equally.

## Which actions may change online?

The controller first computes the V148 return price for all feasible proposals and applies the other MPC costs and vetoes. If its best remaining candidate is a target push, every other unblocked target push competes directly with that incumbent. The value and actor contrast use the same candidate ordering. A challenger needs state support of at least 0.08, a positive risk-adjusted actor preference, at least 60% bootstrap agreement and a positive critic advantage after subtracting the confidence margin. A risk upper estimate above 0.20 or an exposure increase above 0.05 blocks the bonus.

The incumbent retains its price. A qualified challenger earns a bounded bonus of at most 5 mm in equivalent planning cost. A changed price need not change the command. Learning cannot switch between target and neighbor at this selection stage. Final approach checks can still override a proposal. The `norl` control retains the same risk estimates and sensor behavior while suppressing the bonus. The offline two-action comparison omits competing MPC costs, so the new simulation panel and its physical action replays provide the direct test.

## Reproduce the fit

Use the [analysis environment](../CONTRIBUTING.md) from the repository root. The default commands check the published audit and rebuild both policies for comparison with their saved parameters. Use `--publish` only for the initial write to an unused output location.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m carry_lab.interventions
python -B -m carry_lab.returns_fit
python -B -m unittest discover -s tests -p 'test_carry_returns.py'
```
