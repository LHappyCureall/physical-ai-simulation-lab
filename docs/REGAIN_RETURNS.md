# V176 · Which contact should the robot change?

The controller can reconsider target contacts on pushes two through five. Only the third push has two physically executed alternatives from the same starting history. This distinction determines what a model prediction means, how much it may change an MPC price, and which evidence counts toward promotion.

| Push | Training signal | Maximum increase in the V148 gain | Interpretation |
| --- | --- | ---: | --- |
| 2 | Executed second push followed by the assigned third push and later controller | 0.25 | Expected return under the recorded mix of continuations |
| 3 | Two assignments with repeated execution from one verified prefix | 0.50 | Matched change in return under the recorded continuation policy |
| 4 | Executed fourth push and any fifth push | 0.30 | Expected return conditional on reaching the fourth push |
| 5 | Executed fifth push and final withdrawal | 0.30 | Expected terminal performance conditional on reaching the fifth push |

These bounds translate to price decreases of at most 2.5, 5, 3 and 3 mm before the existing price clip. The probe stays fixed. A blocked descent, a singleton target shortlist or a nominal winner on another body receives no new preference.

## How training uses the traces

The [assignment audit](../regain_lab/interventions.py) checks physical and sensory prefixes, commands, repeat IDs and the final approach decision. A replacement or an unissued command supplies no reward. The split follows the original physical start, before removal of invalid pairs. All arms, suffixes and repeats of that start remain together. Every fourth start per family is held out. Every seventh of eight is calibration. Three rounds add the remaining training starts in recording order.

The [fitter](../regain_lab/returns_fit.py) reuses verified V161, V165 and V172 branch data, excluding their holdouts. Earlier V172 safety history still informs the third-push guard. The independent V176 paired, qualification and ablation panels are outside the fitting inputs. Each critic has 64 bootstrap members and three return components.

1. Immediate progress rewards closing the target gap. Lateral error, shortfall beyond 30 mm per remaining push, and cumulative neighbor motion reduce that reward.
2. Later progress uses the same terms with discount 0.92 per subsequent push.
3. The terminal term awards one point for joint success, subtracts 0.8 for a neighbor violation and penalizes remaining distance beyond 10 mm. The neighbor limit of 20 mm applies throughout the trace, including lift and withdrawal.

For push three, the actor learns the paired return difference closest to zero across both executions. Opposite signs give zero preference. Each candidate scale changes the penalty for bootstrap disagreement and measured repeat variability together. A round can replace the current checkpoint only if it keeps all previous calibration successes, adds no breach and preserves both mean gain and the mean of the worse gain per start. Each historical cohort must also pass those checks separately. A model with no calibration switches cannot qualify for deployment.

For pushes two, four and five, the fitter rebuilds pre-contact inputs from the saved plans and observations. It skips any action starting after a breach. Each bootstrap samples physical starts and then one realized continuation within each sampled start. The critic uses both state and contact features. The actor learns a KL-regularized preference from action and return residuals after fitting a state-only reference. The guard combines a logistic predictor with nearby measured outcomes. Local weights give one unit of mass per start, and coverage uses the four nearest distinct starts.

Each observational stage keeps the round with the lowest sum of return mean squared error and breach Brier score on calibration. Its return error must stay within 10% of a state-only critic and the Brier score within 0.01 of a constant training prior. A small regression on either measure raises the uncertainty penalty. If every round fails, the stage falls back to the original price. These checks establish prediction quality on recorded actions. They cannot identify what another action would have achieved.

## How a contact wins

The [online model](../regain_lab/returns.py) compares feasible challengers with the nominal winner after the other MPC costs have been applied. A challenger needs positive actor preference, positive predicted return after fees, sufficient coverage and agreement from at least 65% of the bootstrap members. The risk estimate uses the mean plus one ensemble standard deviation, clipped to one. An upper estimate over 0.20 or a friction-weighted exposure increase over 0.05 vetoes credit. Lower risk alone earns no bonus. The planner keeps its final progress veto.

The log records `branch.push`, `branch.source`, `branch.reason`, the three return components, the risk charge, uncertainty margin and gain change. A price change can leave the final contact unchanged. The `norl` control restores V148 pricing at all four stages while keeping the other V176 modules. The `norepeat` learner sees only first-execution labels during fitting and calibration. Its holdout uses the same test executions as the complete learner.

## Reproduction

Run these commands from the repository root after the physical branch archive has passed its audit.

```sh
python -B -m unittest discover -s tests -p test_regain_returns.py
python -B -m regain_lab.returns_fit --publish
python -B -m regain_lab.returns_fit
```

Use the publish command once for a fresh experiment. It refuses to replace existing weights or receipts. For a released archive, run the last command directly to reconstruct the fit and compare it with the saved checkpoint.

In `reference/regain/returns/fit.json`, the top-level `partitions` and `rows` describe the two recorded third-push choices. `stage_models` contains calibration decisions and separate prediction errors for pushes two, four and five. The `norepeat` section repeats those diagnostics for the single-execution learner. Assess end-to-end success, latency and safety on the independent closed-loop panel. Isolating the effect of the third-push fee requires preserving the full policy up to that decision and restoring it for all later actions.
