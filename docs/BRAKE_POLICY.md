# V143 · Pricing the downside of a second push

[Interventions](../reference/brake/branches/audit.json) · [Replay inputs](../brake_lab/utility_data.py) · [Training](../brake_lab/utility_fit.py) · [Online policy](../brake_lab/utility.py) · [Receipt](../reference/brake/policy/fit.json) · [Weights](../reference/brake/policy/weights.npz)

[V140](PHASE_EFFECTS.md) recorded ten neighbor violations after the probe. Five occurred on push two. The planner needs to compare how much a second push advances the target with the risk of leaving the robot a poor finish. V143 learns from actual executions on two time scales. A distributional critic estimates the remaining return for each target contact. A second policy learns a preference for travel distance directly from measured alternatives at the same physical state.

## What the robot tried

[Franka](../brake_lab/branches.py) returned to the recorded post-probe state on 20 previously failed V140 layouts. Selection prioritized drift failures. Five starts per family each supplied three interventions. The center intervention repeated the nominal second command. The two others shortened its endpoint along its travel direction by 10 or 20 mm. Duration and starting contact stayed fixed. The historical nominal guide was held fixed for this stroke. The V140 feedback controller remained active, then replanned the remaining actions.

A training triple requires all three commands to have run as requested. If the descent check rejected or substituted any intervention, the entire group stays outside the update. Slot four, indexed from zero, is held out in every family. All 20 source layouts are excluded from ordinary replay, including other policies run on those layouts.

## What a bad outcome costs

The [V138 labels](PHASE_POLICY.md) use the final target miss d in millimeters, the joint pass indicator S, the number of strokes remaining in the executed continuation n and the indicator C of either neighbor exceeding 20 mm from reset. A pass needs d ≤ 10 and C = 0. The full path includes the shared probe and lift.

```text
G = 0.95^(n−1) × (S − 0.5 × min(d / 50, 1)) − 0.02 × n
U = G − λ × C
```

The inherited multiplier λ is approximately 1.723. The critic learns a categorical distribution over 13 joint outcomes. Five return values from −0.60 to 0 cover violations. The eight clean outcomes add 0.65, 0.80 and 1.00 to the same grid. Projecting each measured return onto adjacent values in its own class preserves the exact observed mean and violation flag. A multinomial logistic fit uses 25 standardized geometry, motion and nominal prediction features with L2 regularization.

For each action the model estimates the mean U and CVaR, the average U among the worst 25% of outcomes. If a probability bin crosses the cutoff, only its mass up to that cutoff counts. The penalty depends on the gap between the mean and this lower tail.

## Learning directly from the branches

A seven-feature softmax policy scores travel relative to the remaining target distance, with interactions for friction, contact offset, clutter and distance. Its features exclude the nominal future. In each update the expectation is exact over the three observed alternatives, with equal weight for each restored state. The objective is

```text
0.80 × mean(U) + 0.20 × lower_tail_25%(U)
− 0.18 × mean(KL(policy || uniform)) − 0.035 × ‖weights‖² / 2
```

The lower tail pools outcomes under the current policy across training starts. Three rounds add slots 0, then 1, then 2 and 3 together. Each round replays earlier groups and runs 100 gradient steps with step size 0.45. Neighbor-directed branches stay outside this policy update.

| Round | New groups | Replayed groups | Objective before | Objective after | Mean mass on center / 10 mm / 20 mm |
|---|---:|---:|---:|---:|---:|
| 1 | 4 | 0 | −0.71730 | −0.70532 | 26.6% / 33.0% / 40.4% |
| 2 | 4 | 4 | −0.85473 | −0.85129 | 29.2% / 33.4% / 37.4% |
| 3 | 8 | 8 | −0.74344 | −0.73821 | 34.0% / 33.6% / 32.4% |

Each row uses a different cumulative set. Compare the objective within one row. The final probabilities show only a weak average preference between travel lengths. The utility model and MPC also consider the expected outcome distribution and other physical costs.

## How this changes the MPC

The online controller retains the V138 adjustment on neighbor pushes. For target actions it blends 65% of each V138 prediction with 35% of the distributional prediction. It subtracts 0.07 times the mean-to-tail gap from the return estimate. A target action on push two with at least 30 mm travel also receives a bounded preference of 0.12 times the hyperbolic tangent of the learned score. This lets the policy rank the available travel distances even if no candidate is an exact copy of a historical trim.

The resulting gain is clipped to [−1, 1]. The planner converts gain minus λ times the blended breach probability to the original V138 price, bounded between −6 and +10 mm. This price can change ordering only among admissible queues. The `norl` control restores the complete V138 price from the `prior` field stored alongside each update. An in-motion brake request is a separate decision made after dispatch.

## Checks before independent evaluation

The critic uses 3,153 decisions across 497 layouts. This comprises 2,670 inherited V138 training decisions, 435 additional V140 decisions and 48 physical interventions. The additional V140 records follow the [V137 layout partition](PHASE_CONTACT.md), with both non-training partitions reserved for the development check after removing intervention sources. On 39 development layouts, ten of 212 continuation labels included a future breach. Several labels can share the same future event.

| Check on 212 decisions | V138 | V143 |
|---|---:|---:|
| Mean squared error against U | 0.40759 | 0.41904 |
| Brier score for a breach | 0.04712 | 0.04776 |
| Sum of breach probabilities | 14.89 | 16.62 |

Both predictive errors rose. The V143 score deliberately includes a downside penalty, so it can underestimate mean utility even if it ranks hazardous actions usefully. An execution study is needed to determine whether the ranking helps.

The branch diagnostic considers each already measured endpoint, with the same nominal center guide. It chooses the lowest learned price alone, with center winning a tie. It omits the other MPC costs and the live brake. The four held-out starts are a small check on previously failed scenes. Their center reruns may differ from the historical outcome after restoring the simulator.

All 20 branch groups were complete. The center command passed four times with four breaches on other runs. The 10 mm trim passed four times with six breaches and the 20 mm trim passed six times with five breaches. At least one trim rescued three center failures. Choosing the best available trim with knowledge of the outcome would require information unavailable to the planner.

| Group | Choice by price alone | Trimmed | Passes | Breaches |
|---|---|---:|---:|---:|
| Training, 16 groups | Center | 0 | 3 | 3 |
| Training, 16 groups | V138 | 5 | 3 | 4 |
| Training, 16 groups | V143 | 5 | 2 | 5 |
| Held out, 4 groups | Center | 0 | 1 | 1 |
| Held out, 4 groups | V138 | 0 | 1 | 1 |
| Held out, 4 groups | V143 | 0 | 1 | 1 |

The price alone picked a worse set of branches on the training groups. It retained center on every held-out start. One held-out contact targeted a neighbor and therefore retained the V138 price by construction.

The predeclared retention rule requires utility mean squared error at most 110% of the inherited value and a Brier score increase of at most 0.01. It also requires all four held-out groups, with at least as many passes as center and no increase in measured violations. The model **passed this tolerance check**. Neither the predictive errors nor the held-out choices demonstrate better control. The separate closed-loop test uses new layouts and frozen weights.

## Verify

Run the following from the repository root in the [analysis environment](../CONTRIBUTING.md). The default trainer rebuilds the data, coefficients and policy receipt. Use `--publish` only in a clean copy without the V143 policy files.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m brake_lab.branches
python -B -m unittest discover -s tests -p "test_brake_utility.py"
python -B -m brake_lab.utility_fit
```
