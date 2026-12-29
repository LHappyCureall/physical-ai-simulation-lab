# V130 · One rotation review and a bounded policy update

[Planner](../focus_lab/fast.py) · [Training](../focus_lab/learn_train.py) · [Weights](../reference/focus/learning/weights.npz) · [Training receipt](../reference/focus/learning/training.json) · [Earlier experiments](DESCENT_LEARNING.md)

## Why start at the second push?

In the [V128 study](DESCENT_RESULTS.md) the second decision accounted for 41 of the 66 calls that took at least 80 ms. That decision has four pushes left, many possible contact points and enough time to move a neighbor. The old controller ran its earlier angular model during queue ranking and then evaluated the newer model on the same feasible set before descending.

[V130](../focus_lab/fast.py) defers the angular estimate to the final review. The first ranking still includes the translational response, terminal return, physical exposure and early-contact costs. It uses the existing GPU proposal screen and the five material hypotheses in the contact solver for every verified queue. The final controller assigns the risk warning and servo rate after it has chosen a contact. The probe still uses the inherited planner.

The search can skip depth three if a verified two-action trajectory already places at least half of the material probability in the goal region with a predicted peak neighbor displacement at most 16 mm. The test uses the solver's full queue and keeps 4 mm of reserve relative to the 20 mm limit. The final two-push optimization remains in place. Both the removed angular fee and early cutoff can change the winning action. The `nofast` control restores the previous search and nested angular review, keeping the other new components enabled.

## Where the policy gets its rewards

Each [training example](../focus_lab/learn_data.py) contains the observed poses, the proposed first contact of a verified queue, the resulting solver predictions, and three labels from actual execution. The labels measure whether a neighbor breached its limit during this stroke, peak drift and return through the end of the episode. The [reward](../budget_lab/train.py) credits progress and terminal joint success, penalizes each stroke, terminal error and drift breaches, and discounts future rewards by 0.94.

| Partition | Earlier pushes | From the V128 panel | Total |
|---|---:|---:|---:|
| Fit | 5,590 | 336 | 5,926 |
| Retention | 498 | 31 | 529 |
| Historical holdout | 751 | 40 | 791 |

Only second and third pushes contribute. The newest panel contains both V124 and V128 executions, with 168 fitting actions from each controller. Within each scene, layout indices 0–21 train the model, 22–23 check retention and 24–26 stay out of optimization. All policies on the same layout have the same partition. V128 has become historical data in this study. None of the new qualification, independent or ablation layouts enter training.

The [critic](../guard_lab/early_train.py) starts from V126 and receives 180 optimizer steps. Each batch contains 60 earlier actions, 12 earlier breaches and 24 newer actions. The loss corrects for oversampling old breaches. On the 529 retention actions the breach Brier score moved from 0.04653 to 0.04627, peak error rose from 3.03 to 3.10 mm, and return RMSE fell from 0.6470 to 0.6436.

## Two sources of policy supervision

1. **Executed alternatives.** Forty older pairs and 24 V126 pairs give two physical continuations per restored state. We differentiate expected return over those two actions using a softmax over the early fees at a temperature of 4 mm. The 64 pairs are replayed during all three policy rounds.
2. **Single observed actions.** Of the 168 V128 training actions, 153 have distinct eligible choices at the original decision with no withdrawal. They contain 438 candidate actions after merging identical first contacts. Only the executed choice receives a measured return. We estimate the state value by averaging the frozen critic's predicted returns under the parent's softmax over early fees. The executed action receives weight `exp(clip((return − value) / 0.65, −2, 2))`. This is an offline advantage-weighted update. It does not assign a measured outcome to a candidate the arm never tried.

The actor minimizes weighted negative log likelihood plus a KL penalty to the parent distribution and the negative expected return on the physical pairs. The optimization also shrinks changes in actor parameters. Each round brings 51 more observed decisions and runs 96 steps over the accumulated pool. The mean absolute fee change on the retention actions reached 0.710 mm. Expected return under the two-action training distribution moved from −0.03434 to −0.03353. These are training diagnostics. Closed-loop success requires an independent test.

## Bounds and rollback

[Runtime pricing](../focus_lab/learn.py) clips the total early fee change to ±4 mm relative to V124, then limits the new adjustment to ±2 mm relative to V126. Only physically verified actions enter this stage. The solver's feasibility flags stay intact. The `nolearn` control restores the V126 contribution, leaving the new motion planner and risk review enabled.

The critic must satisfy separate checks on older and combined retention sets. The allowed increases are 0.004 in Brier score, 0.20 mm in peak MAE and 0.020 in return RMSE. Each actor update must preserve its single-action objective, stay within 1 mm mean absolute shift and keep replay return within 0.008 of the preceding actor and 0.012 of the frozen parent. The optimizer tries smaller steps after a failed check. A failed round restores the parent for the final export. The receipt's `retained` flag is true only when the critic and all three actor rounds pass and the final shift and replay checks still hold. All rounds passed here at their original step sizes. Deployment has separate criteria.

| Historical holdout | V126 | V130 |
|---|---:|---:|
| Breach Brier score, 791 actions | 0.06642 | 0.06647 |
| Peak MAE, 791 actions | 3.14 mm | 3.20 mm |
| Return RMSE, 791 actions | 0.6980 | 0.6983 |
| Breach Brier score, newest 40 | 0.10559 | 0.10330 |
| Peak MAE, newest 40 | 2.85 mm | 2.82 mm |
| Return RMSE, newest 40 | 0.7294 | 0.7348 |

The aggregate holdout shows a slight regression on all three measures. Both networks missed all five breaches among the newest 40 actions at the inherited alarm thresholds. Passing retention supports a bounded test of the policy. It provides little evidence of improved risk prediction.

## Reproduce

Use the [repository setup](../CONTRIBUTING.md) from the project root. The training command rechecks the historical file hashes, recomputes the updates on CPU and compares the weights and receipt with the published copies.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m focus_lab.learn_train
python -B -m unittest discover -s tests -p 'test_focus_learn*.py'
python -B -m unittest discover -s tests -p 'test_focus_fast*.py'
```
