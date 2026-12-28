# V117–118 · Learning the value of the last two pushes

A fourth push can beat its distance quota yet leave an impossible fifth push. The terminal model scores each proposed contact by what happened at the end of earlier Franka trials, including the fifth push when one was actually issued.

## Reproduce the experiment

Use the published archives and the repository Python environment. The checks below run on CPU and leave the checkpoints untouched.

```bash
python -B -m unittest discover -s tests -p "test_finale_value*.py"
python -B -m finale_lab.branch_audit
python -B -m finale_lab.checkpoint
python -B -m finale_lab.value_train
python -B -m finale_lab.value_audit
```

The [restart audit](../reference/finale/branches/audit.json) and [checkpoint audit](../reference/finale/checkpoints/audit.json) identify matched trials. The [training record](../reference/finale/learning/training.json) binds source hashes, update traces and retention decisions. The [independent value audit](../reference/finale/value.json) covers issued actions on new paired V120 layouts.

## What the model can see

[The encoder](../finale_lab/value.py) uses the observed RGB-D object centers, their initial positions, the goal, the friction estimate, the number of remaining actions, the first proposed paddle stroke and its nominal predicted endpoint. Its 29 features include the paddle offset and aim, projected forward and lateral errors, neighbor motion, and clearance along the route to the goal and behind a potential follow-up contact. Changing the paddle command can change the score even at a fixed predicted endpoint.

A 28-unit tanh network outputs three quantities.

| Output | Target from the recorded trajectory |
| --- | --- |
| `success` | Probability of reaching 10 mm target tolerance while every neighbor stays within 20 mm throughout the episode |
| `return` | Discounted reward from this push through the final issued action |
| `miss_mm` | Expected positive part of terminal target distance minus 10 mm |

Terminal success is a joint placement and drift test. A target can arrive inside tolerance while the episode fails because a neighbor exceeded its allowance. The model sees the current action and first predicted transition. A fifth push following a fourth is represented in the fourth-push **label**. The fourth-push features never contain the action eventually chosen for push five.

## Measured rewards and policy optimization

The [reward function](../budget_lab/train.py) gives each executed stroke 0.18 times its signed goal progress divided by 60 mm, clipped to the interval [−1, 1] before multiplying, minus 0.035. The final action receives an additional +1 on success. Failure instead adds −0.30 and subtracts 0.008 per millimeter of excess target error, capped at a 0.45 penalty. A neighbor excursion above 20 mm costs another 0.55. The return discounts the next reward by 0.94. If execution stops after four pushes, the fourth receives the terminal reward with no invented fifth action.

The [trainer](../finale_lab/value_train.py) combines success cross-entropy with regression to actual discounted rewards and terminal miss. A separate term uses measured outcomes from two actions tested after a common three-push sequence. For each action the policy utility is

```text
0.55 × predicted return + 0.90 × (success probability − 0.5) − 0.08 × predicted excess / 15 mm
```

A two-action softmax with temperature 0.35 turns these utilities into probabilities. The update differentiates the probability-weighted sum of the two measured returns. Equal returns give zero policy gradient. The direct loss weight is `0.15 × min(1, matched pairs / 12)` to limit the influence of a small sample. The control uses the same training rows, targets, random seeds and retention protocol with this gradient disabled.

### What qualifies as a physical pair

The [branch runner](../finale_lab/branches.py) uses V116 training layouts with a feasible alternative that changes at least one stroke coordinate by 2 mm. It resets Isaac Sim twice per case, executes the same first three commands, then issues either the original fourth stroke or its verified alternative. V116 replans the fifth push from fresh RGB-D observations if another action is allowed.

The prefix must match **before** the fourth push. All three body poses are compared across the two restarts and the original V116 trajectory. Every pairwise position gap must be within 2 mm and every orientation gap within 5°. The fourth-push input comes from the shared original decision because both commands were drawn from its verified action set. The fifth-push input comes from the corresponding replay. The labels always use that replay's physical measurements.

Full command replay sometimes diverges before the fourth action. A second [checkpoint experiment](../finale_lab/checkpoint.py) restores each object's measured third-push pose and velocity, parks Franka, gathers a fresh RGB-D observation and physically executes the suffix. The simulator starts with fresh contact caches. The restored experiments therefore answer a narrower question about the observed object state. For reward accounting the original measured prefix is joined to the new physical suffix. This preserves earlier neighbor excursions and the original displacement reference.

For each layout the [loader](../finale_lab/value_data.py) prefers a matched full replay. Only when that fails the pose test can a matched checkpoint pair enter training. It removes the original V116 full-arm fourth and fifth examples before inserting either pair. If neither pair passes, the original episode remains once. The held-out V116 indices 22–26 are excluded from branch selection.

### Continual replay and retention

The seed trains for 560 Adam steps on V60–V92. Successive cohorts add V96–V104, V108–V112 and V116 with the accepted physical pairs. The updates run for 160, 160 and 180 steps. Each batch draws 60 historical examples, 12 additional historical failures and 24 recent examples. The regression loss corrects for the oversampling of failures. The final round also evaluates the two-arm policy objective on every eligible prefix at each update.

In each scene, indices 0–21 train the network, 22–23 check retention and 24–26 form the historical test. Each trial update is checked on previous cohorts and on the combined retention set. Allowed increases are 0.010 in joint Brier score, 0.020 in return RMSE and 0.40 mm in terminal excess MAE. If a full update fails the checks, the trainer tries half, a quarter and an eighth of the weight change in that order. It restores the old weights when every fraction fails. The V120 qualification, paired and ablation panels never enter training.

## Historical and replay results

Of 34 full reset pairs, 7 passed the pose gate. Each of the 34 checkpoint pairs passed, so the priority rule admitted 7 independent full replays and 27 restored pairs. The 34 unique layouts supplied 68 fourth pushes and 33 fifth pushes. These 101 actions replaced 49 original actions in the 2,944-command archive. The resulting 2,996 examples comprise 2,436 fit, 214 retention and 346 historical holdout actions. All three updates passed retention at full step for both the trained model and the control.

| Scene | Selected full replays | Selected checkpoint pairs |
| --- | ---: | ---: |
| Low | 1 | 3 |
| High | 1 | 9 |
| West | 2 | 10 |
| East | 3 | 5 |

### Did the paired policy gradient help?

**Only two of the 34 training pairs separated the actions by more than 0.10 in measured return. Both models ranked the lower-return action first in both cases.** Eighteen pairs succeeded with either action, fourteen failed with either, and two had opposite outcomes.

| In-sample replay measure | Control | With direct gradient |
| --- | ---: | ---: |
| Softmax policy mean measured return | 0.349609 | 0.350589 |
| Greedy mean measured return | 0.315748 | 0.315748 |
| Greedy alternative choices | 20/34 | 20/34 |
| Correct choices when the return gap exceeded 0.10 | 0/2 | 0/2 |

Always retaining the V116 fourth command averaged 0.355724. Selecting the better recorded return in each pair would give 0.394173 with hindsight. The increase in the softmax objective was too small to change either high-gap choice.

| West source and replay | Choice | Predicted utility | Measured return | Final error, mm | Peak drift, mm |
| --- | --- | ---: | ---: | ---: | ---: |
| 009 · [full restart 003](../reference/finale/branches/west/stay-003.json) | **Stay** | −0.333 | −0.323 | 11.86 | 16.90 |
| 009 · [full restart 003](../reference/finale/branches/west/swap-003.json) | Swap | −0.340 | +0.926 | 7.05 | 16.42 |
| 019 · [checkpoint 010](../reference/finale/checkpoints/west/stay-010.json) | Stay | −0.653 | +0.993 | 6.03 | 17.02 |
| 019 · [checkpoint 010](../reference/finale/checkpoints/west/swap-010.json) | **Swap** | −0.552 | −0.279 | 13.91 | 17.39 |

Bold choices maximize the updated network's utility. For source 009 the return output alone narrowly favored the successful swap, but the success and miss terms reversed the decision. For source 019 the model underestimated the original action's success probability at just 6.4%. Neither example exceeded the 20 mm neighbor limit. The decisive difference was the placement achieved after replanning the fifth push.

### Historical holdout

| Model | Joint Brier ↓ | Return RMSE ↓ | Return MAE ↓ | Excess MAE, mm ↓ |
| --- | ---: | ---: | ---: | ---: |
| V60–V92 seed | 0.120285 | 0.525820 | 0.363818 | 3.054 |
| Updated control | 0.120794 | 0.521673 | 0.364367 | 3.071 |
| Updated with direct gradient | 0.120962 | 0.522374 | 0.365715 | 3.075 |

The 346 historical holdout actions include 210 fourth and 136 fifth pushes. The updated network predicted 43.3% joint success against 40.8% observed. The extra gradient slightly worsened all four aggregate errors relative to the control. These data do not show a generalization benefit from the direct paired policy update.

## What the independent audit measures

The [V120 controller](../finale_lab/planner.py) uses the learned score when deciding which fourth-push contacts merit a fifth-push continuation. It also prices each verified contact on pushes four and five. The additive cost is minus 6 mm times utility, clipped to ±6 mm. The two-stroke search can propose a continuation, but the robot executes only the first command and replans from the next observation.

The [value audit](../finale_lab/value_audit.py) reconstructs the predictions and actual discounted rewards for issued actions on both arms. V116 values are retrospective. The denominator excludes unissued commands. Consecutive pushes in one episode share the final outcome.

For V120 the audit also substitutes the control model's fee on the exact same verified queues and recomputes the winner. The visited queues, drift feasibility, tilt costs and angular decisions stay fixed. This isolates the final ranking step. It cannot recover other parent choices the control model might have made, or the physical reward of a command the robot never issued. The separate physical `noreturn` intervention removes both the value signal and the two-push search.

To examine ordering on new physical outcomes, the two controllers must both reach the same push on the same layout. The audit applies the 2 mm and 5° pose gate across all bodies at that decision. It then requires a stroke-coordinate difference of at least 2 mm and an absolute return gap above 0.10. It records how often predicted utility ranks the higher measured return first. Two controllers can have different contact histories, observations and continuations even at similar poses, so this comparison is descriptive.

## Independent results on 108 new paired layouts

**Removing the entire learned value fee changed 7 of 80 final command choices on the recorded V120 pools. Replacing that fee with the regression-only control changed none.** The learned value term clearly affected some rankings. The extra gradient from measured pairs has no demonstrated effect on the winning command at this stage.

| Issued actions | Count | Predicted joint | Observed joint | Joint Brier | Return MAE | Excess MAE, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V116 replay, updated model | 90 | 44.8% | 36.7% | 0.07762 | 0.28416 | 2.389 |
| V120 fourth | 53 | 57.3% | 56.6% | 0.06632 | 0.30083 | 3.224 |
| V120 fifth | 27 | 35.1% | 37.0% | 0.01035 | 0.18179 | 1.186 |
| V120 combined | 80 | 49.8% | 50.0% | 0.04743 | 0.26066 | 2.536 |
| Same V120 actions, regression-only control | 80 | 49.8% | 50.0% | 0.04725 | 0.25931 | 2.525 |

The 50.0% observed rate in this table counts **issued fourth and fifth commands** carrying a successful episode label. The full layout benchmark also includes earlier successes and stops. The V116 and V120 rows describe different subsets of actions and layouts. To isolate the effect on prediction error, compare the final two rows.

| V120 stage | Issued | At least two feasible first commands | Different first command without value fee | Different first command using control fee |
| --- | ---: | ---: | ---: | ---: |
| Fourth | 53 | 49 | 2 | 0 |
| Fifth | 27 | 25 | 5 | 0 |

The direct gradient moved the fee by 0.029 mm on average, averaging the absolute difference over feasible queues within each decision first. It changed the first command preferred by utility alone twice. In both cases, the other costs left the final winner unchanged. The seven fee-removal differences describe hypothetical rankings. An unexecuted alternative has no recorded outcome.

Both arms issued the same-numbered stroke on 65 occasions. Of these, 23 met the pose tolerance, 16 had distinct commands and only 2 had a return gap above 0.10. Both models correctly ordered [low 015](../reference/finale/paired/low/full-015.json) and missed [high 015](../reference/finale/paired/high/full-015.json). In both layouts neither arm reached joint success. These two contrasts offer little information about which actions convert a failure into a success. A useful next experiment would collect a larger set of matched contacts with different physical outcomes, particularly on the fourth push.
