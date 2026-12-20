# V71 · Learning from paired physical interventions

[Training code](../cycle_lab/train.py) · [Weights and logs](../reference/cycle/learning/) · [Intervention schedule](../cycle_lab/branch.py) · [Acquisition protocol](../cycle_lab/robot.py)

**The first candidate was rolled back. The second cleared all five checks.** On 56 intervention pairs, the retained update raised mean two-action return by 0.000184. On [new V72 layouts](#did-the-update-change-a-command-on-v72), it changed only three of 309 post-probe commands. The improvement in late probability forecasts on historical retention data did not carry over to those test actions.

## What the controller learns

Two physical continuations start from each archived intervention state. Franka repeats the earlier push in one trial and executes a different feasible push in the other. Each continuation earns its own discounted return. V71 uses the measured difference to update the relative score of the two actions. The [network](../cycle_lab/learn.py) retains V67's 35 inputs, 32 hidden units and three outputs per queue. It predicts action value, a policy logit and probability of a joint pass. The separate world model supplies the candidate paths used for ranking.

A joint pass requires final target XY error at most 10 mm with both neighbors remaining within 20 mm of their starting positions at all physics ticks. The [reward](../budget_lab/train.py) combines progress, stroke cost, terminal miss or success and a neighbor breach penalty, with a discount of 0.94. Replay includes each executed post-probe decision from the historical full controller. Each intervention adds only its forced decision, using its own suffix return and the same archived input features for both arms.

## Split and supervision

All six historical benchmarks are development data for this experiment. Whole layouts stay together. The final eight examples per V46, V52 and V56 scene and the final five per V60, V64 and V68 scene are reserved for monitoring retention. V71 acquisition cannot draw from qualification, paired testing or ablation runs.

| Archive | Fit layouts | Retention layouts | Fit decisions | Retention decisions |
|---|---:|---:|---:|---:|
| [V46 through V64](FORK_LEARNING.md#where-the-training-data-came-from) | 448 | 88 | 1,262 | 269 |
| [V68](../reference/fork/paired/) | 88 | 20 | 259 | 58 |
| **Historical total** | **536** | **108** | **1,521** | **327** |

The seed adds 11 V57, 16 V63 and 13 V65 intervention pairs for **1,601 replay decisions**. Training starts from a deterministic random initialization. On those 40 pairs, the mean return under the two-action distribution below went from −0.42503 to −0.42871. The seed ranked the better action first on 24 pairs by value and 25 by policy logit. Ranking accuracy alone can hide costly mistakes on actions with large return differences.

Starting at round one, [16 new pairs](../reference/cycle/branches/returns.json) contribute 32 additional decisions from pushes on V68 cases 000–021. Cases 022–026 stay in retention. The repeated command passed in two trials and the alternative in three. Only High 016 had different pass labels, with returns of −0.3600 for the repeat and +0.9110 for the alternative. The alternative had a higher discounted return on five pairs. These restored experiments can show how a specific alternative performed given the recorded prefix. They do not cover all feasible actions.

## How paired feedback enters the gradient

For two measured suffix returns `Ra` and `Rb`, let `p = sigmoid(logit_a − logit_b)`. Over the two executed actions, the expected return is `Rb + p × (Ra − Rb)`. Its derivative with respect to the logit difference is `p × (1 − p) × (Ra − Rb)`. V71 uses the exact derivative for this two-action distribution. The online planner ranks the full feasible pool with additional costs and constraints, so this objective only approximates planner behavior.

Three terms act on the pair. Terms one and two also apply to the seed.

| Term | Coefficient | Purpose |
|---|---:|---|
| Negative expected return | 0.55 | Increase relative probability on the higher-return action |
| Huber loss on the predicted value difference minus the measured return difference | 0.12 | Learn the magnitude and sign of an intervention's effect |
| Half squared difference from the incoming model's pairwise output gaps | 0.06 | Limit changes in relative values, policy logits and pass logits during adaptation |

The [V67 replay objective](FORK_LEARNING.md#how-the-update-works) still trains the executed-action critic, advantage-weighted policy and binary pass head. Its distillation on all feasible replay candidates remains active during adaptation. V71 replaces the earlier pair ranking term. A [finite-difference test](../tests/test_cycle_train.py) checks the added gradient and verifies invariance to swapping the two arms.

Adam trains the seed for 500 updates at 0.0023 on 64 replay decisions per update. Each later round uses 112 updates at 0.00022 with 48 replay decisions and 16 fresh decisions per batch. Each update samples 16 intervention pairs with replacement. The previous round's actions become offline replay. The current round uses the actual exploration probabilities and clipped importance ratios inherited from [V63](CLEARANCE_LEARNING.md#return-and-policy-updates).

## What the two acquisition rounds produced

Each round covers eight low-friction and eight high-friction layouts. Exploration mixes 35% greedy selection with 65% softmax sampling over feasible queues within 18 mm of the minimum cost. It corrects for queues sharing their first command. Mixed decisions give positive probability to multiple queues.

| Acquisition | Passes | Breaches | After-probe decisions | Mixed decisions | First commands different from greedy |
|---|---:|---:|---:|---:|---:|
| [Round 1](../reference/cycle/round1/) | 8/16 | 0 | 39 | 35 | 10 |
| [Round 2](../reference/cycle/round2/) | 14/16 | 1 | 43 | 37 | 14 |

Both rounds used the seed because the first update was rolled back. The higher second-round pass count came from a different set of layouts, shapes and materials. It cannot measure improvement due to training. The second update replayed the first round's 39 actions even though the corresponding weights were rejected.

[Acquisition replay](../reference/cycle/learning/acquisition.json) verified the 32 exploration and 24 qualification runs against the recorded RGB-D stream and hand impulses. These 56 executions include 235 planning calls, 194 physical pushes, 367 visual updates and 122,218 physics ticks. Only exploration entered adaptation.

| Fit to current experience | Replay rows | Fresh rows | Return RMSE before → candidate | Brier before → candidate |
|---|---:|---:|---:|---:|
| Round 1 | 1,633 | 39 | 0.40391 → 0.37208 | 0.07450 → 0.06773 |
| Round 2 | 1,672 | 43 | 0.46847 → 0.42284 | 0.10268 → 0.08471 |

Both updates reduced error on their own acquisition data. Holding each observed state and feasible candidate pool fixed, neither fitted model changed the greedy first command on the respective 39 or 43 decisions.

## Which update survived?

The guard restores the incoming network if any of four historical errors rises by more than the allowed amount or if the mean two-action expected return over all 56 intervention pairs falls. The score on the intervention pairs is a training diagnostic. The four historical errors use 327 retention decisions, including 125 on pushes four and five. Action NLL measures agreement with the recorded choices. Brier is mean squared error of the predicted joint outcome.

| Checkpoint | Return RMSE | Action NLL | Brier | Late Brier | Pair return | Decision |
|---|---:|---:|---:|---:|---:|---|
| Maximum error increase or return drop | 0.00800 | 0.02000 | 0.00500 | 0.01000 | 0 | |
| [Seed](../reference/cycle/learning/seed/training.json) before adaptation | 0.58429 | 0.84022 | 0.14199 | 0.10025 | −0.355679 | Initial |
| [Round 1 candidate](../reference/cycle/learning/round1/training.json) | 0.58321 | 0.82999 | 0.14297 | 0.10247 | −0.356857 | Restore seed |
| [Round 2 candidate](../reference/cycle/learning/round2/training.json) | 0.58738 | 0.83566 | 0.14324 | 0.09679 | −0.355495 | Keep |

The seed's score on 56 pairs appears in the round-one log under `before`. The seed training log covers just the original 40. Round one passed all four historical checks and failed the pair-return check. Round two improved mean pair return by **0.000184**, while overall RMSE and Brier rose within tolerance. This small difference establishes compliance with the update rule. It offers little evidence about closed-loop improvement.

On the 16 newest pairs, mean two-action return rose from −0.173104 to −0.171616. The policy logit ranked the higher-return arm first in 12 cases both before and after training. Value ranking went from 12/16 to 11/16. On High 016 the final pass-probability head preferred the successful arm, unlike the seed. These comparisons use training examples. The [retained weights](../reference/cycle/learning/round2/weights.npz) have SHA-256 `1bdb4ea53522b3dd4f81ca30a9b846bf35b89c490a415fc0dbafa0e0067b96a6`.

## What changed when the older preference loss was restored?

The [offline optimizer control](../reference/cycle/learning/pair_control.json) refits each round with identical initial weights, historical trajectories, new actions, batches and learning rates. It replaces all three added pair terms with the earlier V67 preference loss. Both versions retain distillation on full replay pools. The first fit in each round must reproduce the recorded candidate. The control discards its alternative weights after scoring.

| Control using the older pair loss | Return RMSE | Action NLL | Brier | Late Brier | Pair return | Guard result |
|---|---:|---:|---:|---:|---:|---|
| Round 1 | 0.58345 | 0.82939 | 0.14298 | 0.10264 | −0.359631 | Restore seed |
| Round 2 | 0.58751 | 0.83626 | 0.14314 | 0.09669 | −0.357331 | Restore seed |

The new loss raised the pair return in both comparisons. Only the new second update passed the complete guard. Its overall and late Brier errors were slightly higher than those of the older second update. The control tests a training objective on fixed recordings. It supplies no physical trial under the discarded weights.


## Did the update change a command on V72?

**Three of 309 post-probe commands changed (0.97%).** All three occurred on push four. The [policy audit](../cycle_lab/policy_audit.py) holds each full controller observation, feasible queue, corrected path and world-model cost fixed. It checks the geometric cost against the path correction, independently rebuilds the three learned cost terms, and verifies the deployed selections and executed actions. The [report](../reference/cycle/policy.json) repeats ranking with the two earlier checkpoints and with the V71 terms disabled. Disabling those terms also removes the obstacle fee included in the action-value adjustment.

| Comparison | Changed queues | Changed first commands | Different body | Affected layouts |
|---|---:|---:|---:|---:|
| Seed → round 1 retained | 0 | 0 | 0 | 0 / 108 |
| Seed → round 2 retained | 3 | 3 | 0 | 3 / 108 |
| V71 adjustments off → round 2 retained | 13 | 12 | 3 | 12 / 108 |

The first retained checkpoint is identical to the seed. Several queues may start with the same command. Only first-command changes count in the following table.

| Push | Executions | From seed | From V71 adjustments off |
|---|---:|---:|---:|
| 2 | 108 | 0 | 2 |
| 3 | 94 | 0 | 1 |
| 4 | 70 | 3 | 5 |
| 5 | 37 | 0 | 4 |

The changed fourth pushes represent **3/70 (4.29%)** of the executed fourth commands. All three still pushed the target. These are the final results of the deployed trajectories. The alternative seed commands were never executed from the same states, so the table cannot attribute a pass or failure to adaptation.

| Layout | Pushes | Final error, mm | Peak neighbor drift, mm | Joint outcome |
|---|---:|---:|---:|---|
| [High 012](../reference/cycle/paired/high/full-012.json) | 4 | 5.84 | 16.37 | Pass |
| [West 012](../reference/cycle/paired/west/full-012.json) | 5 | 4.19 | 15.39 | Pass |
| [East 013](../reference/cycle/paired/east/full-013.json) | 5 | 13.74 | 14.92 | Miss |

### Predictions on the same executed commands

Each checkpoint scores the actions that round two actually executed. The labels come from their physical trajectories. The 95% percentile intervals use 5,000 paired bootstrap draws of whole layouts within each of four scene families. The late subset contains 107 actions on pushes four and five.

| Error | Seed and retained round 1 | Round 2 | Round 2 minus seed [95% interval] |
|---|---:|---:|---:|
| Return RMSE | 0.52640 | 0.53579 | +0.00939 [−0.00407, +0.02075] |
| Brier | 0.11243 | 0.11666 | +0.00423 [−0.00185, +0.00983] |
| Late Brier | 0.06858 | 0.07454 | +0.00597 [+0.00034, +0.01179] |

All three errors rose on these test actions. Only the late Brier interval excludes zero. The gain in late Brier on historical retention data reversed on the new layouts. These exploratory intervals condition on the deployed trajectory and do not adjust for multiple comparisons.


## Reproduce

Use the [analysis environment](../requirements-world.txt) from the repository root. Camera replay needs a C++17 compiler on PATH. The stage commands retrain in memory and check the saved parameters and reports.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m cycle_lab.train --stage seed
python -m cycle_lab.train --stage round1
python -m cycle_lab.train --stage round2
python -m cycle_lab.train --audit
python -m cycle_lab.train --control
python -m cycle_lab.acquisition
python -m cycle_lab.policy_audit reference/cycle
python -m unittest discover -s tests -p 'test_cycle_train.py'
```

In a fresh output tree, add `--publish` once per training stage. Fit the seed first. Complete the physical branch study and round one acquisition before training the first update. Use the retained checkpoint for the next acquisition. The writer refuses to overwrite published stages.
