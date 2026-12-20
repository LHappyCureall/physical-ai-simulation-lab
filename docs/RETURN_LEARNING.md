# V47 · What can rejected pushes teach a planner?

[Episode index](../reference/return/learning/records.json) · [Replay arrays](../reference/return/learning/samples.npz) · [Scores](../reference/return/learning/scores.json) · [Online scorer](../return_lab/learn.py)

**We found no clear benefit from adding simulated alternatives to the executed training data.** On 178 executed actions in 26 held-out V46 layouts, adding alternatives reduced joint Brier loss by 0.00115 and increased undershoot Brier loss by 0.00332. Both layout bootstrap intervals span zero. The V48 controller compares both frozen checkpoints in closed loop.

## Reconstructing a decision

The [archive builder](../return_lab/learn_data.py) replays 256 V46-study Franka episodes from 116 distinct simulated layouts. The main study recorded V38 and V46 on the same 104 layouts. The other 12 layouts each have four V46 variants. We keep the probe as context and learn from pushes 2 through 5. A state already in violation of the neighbor limit cannot recover joint success. We exclude decisions after the first breach while retaining the command that caused it.

Each eligible decision contributes the actual first command and the nominal first forecast made before execution. A real target uses the eventual outcome of the episode, including subsequent replanning. A **joint pass** requires a terminal planar miss at most 10 mm and both neighbors within 20 mm of their own settled reset XY positions at every 240 Hz tick. An **undershoot** means more than 10 mm left to travel along the original measured reset-to-goal axis. The other ways to fail include lateral error, overshoot and excessive displacement. No simulator state is an input feature.

When the controller saved a verified search frontier, we also reconstruct the alternative commands in `horizon.finalists`. These are model rollouts saved by V46. The search had already evaluated five material hypotheses and checked peak displacement. We keep feasible queues, exclude all queues sharing the executed first command and retain the lowest-cost continuation for every other distinct first command. V38 supplies measured examples only. In `samples.npz`, `finalist == -1` marks a measured example. A nonnegative value indexes the corresponding reviewed queue in the decision log. The index `stroke` is zero-based and includes the probe.

| Partition | Layouts | Episodes | Joint passes | Episodes ending short | Executed actions | Model alternatives | Alternatives from failed episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 72 | 160 | 72 | 38 | 537 | 688 | 397 |
| Validation | 18 | 40 | 19 | 7 | 127 | 155 | 73 |
| Historical test | 26 | 56 | 27 | 13 | 178 | 184 | 107 |

Every layout stays in one partition, including all its policies, actions and alternatives. The split randomizes cases within study and friction group, balancing obstacle side in the paired study. The training set contains 301 executed actions from failed episodes. It contains 87, 73, 83 and 154 alternatives from these episodes for pushes 2, 3, 4 and 5 respectively. Validation and test alternatives are retained for inspection only.

## How the model targets work

The alternative first push never ran from that recorded state. Its two soft targets are estimates. Let `h` be the material probability mass predicted to satisfy the joint criterion by the end of the archived queue.

* If the queue uses all remaining pushes, the joint target is `h`. The undershoot target is `(1 − h) × ramp`, where the ramp grows from zero at 6 mm of predicted axial shortfall to one at 14 mm.
* With budget left, the frozen [V43 continuation model](../steer_lab/viability.py) estimates the chance `q` of finishing from the nominal last forecast with the remaining pushes. The joint target becomes `j = h + (1 − h) × 0.75 × q`. The undershoot target is `(1 − j) × p`, where `p` is the [V45](PASSAGE_LEARNING.md) undershoot estimate at the first action.

A measured label has weight one. All alternatives at a decision share a total weight of 0.35 after an eventual failure or 0.10 after a pass. This emphasizes failed trajectories without letting a wider search dominate the fit. The training alternatives sum to 66.35 units of weight. These weights, the 0.75 continuation discount and the smoothing interval are design choices. They limit the influence of uncertain predictions. They cannot establish how a different push would actually have ended.

## Training and deployment

The [fitter](../return_lab/learn_fit.py) learns two regularized logistic corrections to frozen V45 log odds. Both variants use the same 45 features, including the earlier 34 action and geometry features, both prior logits, progress since reset, travel needed per remaining push, contact leverage and rotation near a blocked goal. The inputs use the held pose, the current RGB-D pose, the command, the nominal next forecast and the scanned layout. Later steps enter the model targets only.

Normalization uses executed training rows only. Each head selects one of four quadratic penalties using Brier loss on measured validation actions. The [executed control](../reference/return/learning/executed.npz) selected 64 for both heads. The [branch checkpoint](../reference/return/learning/weights.npz) selected 64 for joint success and 16 for undershoot. In the planner, the score in millimeters is `16 × (0.5 − joint probability) + 8 × (undershoot probability − 0.5)`. The bound is ±12 mm, reduced to ±3 mm for the last push. This replaces the previous learned term. The physical verification and drift limits remain in effect.

| Held-out measured actions | Joint Brier ↓ | Joint AUC ↑ | Undershoot Brier ↓ | Undershoot AUC ↑ |
|---|---:|---:|---:|---:|
| V45 frozen | 0.11254 | 0.9280 | 0.09035 | 0.9217 |
| V47 executed only | 0.10915 | 0.9301 | 0.08518 | 0.9442 |
| V47 executed and alternatives | 0.10800 | 0.9306 | 0.08850 | 0.9400 |

We resampled complete layouts 5,000 times with seed 47093. Positive Brier reductions favor the branch checkpoint.

| Comparison | Joint reduction and 95% interval | Undershoot reduction and 95% interval |
|---|---:|---:|
| Against V45 | 0.00454 [−0.02546, 0.02801] | 0.00185 [−0.01672, 0.02040] |
| Against executed only | 0.00115 [−0.00063, 0.00343] | −0.00332 [−0.00787, 0.00133] |

These scores measure forecasts under the policies that actually generated the V46 archive. The [transfer audit](../return_lab/learn_transfer.py) applies all three frozen predictors to identical V46 decisions on the independent V48 paired layouts, reconstructing poses from the archived RGB-D inputs. It uses no V48 decisions for fitting and reports each push separately. Closed-loop success must be measured separately because changing the ranking also changes future states.

## Independent transfer to the V48 layouts

The [recorded transfer audit](../reference/return/learning/transfer.json) contains 308 eligible actions from 100 layouts. All three predictors see the same V46 actions. Four scheduled layouts supplied no eligible action beyond the probe, and remain in the [104-layout physical test](RETURN.md).

| Training data | Joint Brier | Undershoot Brier |
|---|---:|---:|
| V45 predecessor | 0.18320 | **0.13358** |
| V47 executed actions | 0.16821 | 0.14373 |
| V47 executed and alternative actions | **0.16595** | 0.14675 |

Relative to training on executed actions alone, including branches reduced joint loss by 0.00227 (95% paired interval 0.00074 to 0.00386). The undershoot change was inconclusive. The [physical branch experiment](RETURN_FORKS.md) separately revisits eight historical training failures. Their simulated alternatives were available during fitting. The new measured outcomes were collected after the weights were frozen.

## Reproduction

From the repository root, the first command tests the inference contract, split isolation and replay rules. The next two rebuild training and verify frozen-action transfer against their saved reports.

```powershell
python -m unittest discover -s tests -p 'test_return_learn*.py'
python -m return_lab.learn_fit reference/return/learning
python -m return_lab.learn_transfer reference/return
```

For a fresh run, choose an empty training folder and append `--publish` to the fit command. After collecting the complete V48 paired cohorts with those checkpoints, use `--publish` on the transfer command to create `learning/transfer.json`.
