# V58–V59 · Learning the value of a remaining push

[Planner interface](../budget_lab/learn.py) · [Training and verification](../budget_lab/train.py) · [Initial fit](../reference/budget/learning/seed/training.json) · [Round 1](../reference/budget/learning/round1/training.json) · [Round 2](../reference/budget/learning/round2/training.json) · [Independent checks](../reference/budget/learning/checks.json)

**The value model fitted new executions better after each update. It showed no clear improvement on retained historical actions.** Both rounds passed the preset retention gate. The second round gave back the first round’s small improvement. On the eleven matched training forks the policy preferred the higher-return action in five cases before and after adaptation. These diagnostics describe learning on archived experience. The downstream robot study measures closed-loop performance separately.

## Why remaining budget matters

In the [V56 decision audit](TERMINAL_CONTRIBUTION.md), a controller with two pushes left sometimes spent the fourth stroke moving an obstacle. Such a move only pays off if the fifth stroke can then complete the task. V58 scores a proposed queue using what happened after executing its first action and replanning through the actual end of the trajectory.

The [NumPy interface](../budget_lab/learn.py) returns two numbers per finalist. The **action value** predicts discounted return. The **policy logit** ranks candidate actions within the current state. Larger values are preferred. The [MPC integration](../budget_lab/planner.py) centers the two columns across feasible finalists and applies bounded cost adjustments. The physical veto and candidate-generation rules remain outside the network.

```python
from budget_lab import learn

net = learn.load("reference/budget/learning/round2/weights.npz")
scores = learn.infer(net, observed, origin, goal, remaining, pool)
values, logits = scores[:, 0], scores[:, 1]
```

The 35 inputs describe the observed goal distance, remaining pushes, predicted immediate and terminal errors, near-goal progress, neighbor displacement, action geometry and physical screening estimates. Terms involving the final one or two pushes let the same proposed action have a different value late in the episode. A 32-unit tanh layer feeds two linear outputs. Actions in the same queue share a forecast. Only the first command executes before replanning.

## Historical fit and objective

V58 uses actual post-probe actions of the full controllers from the V46, V52 and V56 paired archives. The last eight indices in each of the two friction groups of each archive are reserved for retention. Historical test layouts used here have become development data for this model. The V59 qualification and V60 evaluation blocks are excluded from every stage.

| Source | Fitted decisions | Retention decisions |
|---|---:|---:|
| V46 | 266 | 55 |
| V52 | 267 | 48 |
| V56 | 249 | 51 |
| Total | **782** | **154** |

Of 320 historical layouts, 272 were allocated to fitting and 48 to retention. Six fitting layouts had no eligible post-probe decision. Each action gets a reward of 0.18 times the reduction in target miss divided by 60 mm, clipped to a factor in [−1, 1], less 0.035 for using a stroke. On the final executed stroke, the following terms are added.

* Joint success earns 1.00. It requires a final miss of at most 10 mm and every neighbor remaining within 20 mm of its own initial center throughout the entire recording.
* Otherwise the terminal term is −0.30 less 0.008 per millimeter of miss beyond 10 mm, with the additional miss penalty capped at 0.45.
* Any recorded breach of 20 mm costs another 0.55, even if the neighbor returns. The test uses all physics ticks, including those before the current action.

Returns accumulate backwards with discount 0.94. The critic uses a Huber loss with unit transition on the chosen action. For historical replay, the advantage is the logged return minus the policy-weighted mean predicted value of feasible candidates, clipped to [−1, 1]. The policy gradient weights the chosen action’s log probability by 0.20 plus 0.55 times this advantage. The constant provides imitation pressure. A sufficiently negative advantage reduces the chosen logit. Gradients do not propagate through the baseline.

The initial fit runs 300 Adam updates with batches of 64 and learning rate 0.003. The archived actions came from deterministic planners. Their alternatives have no recorded outcome unless a separate branch was executed. Historical updates are therefore an offline surrogate, with no claim of unbiased policy evaluation.

## Executed alternatives and exploration

The [V57 fork plan](../budget_lab/branch.py) supplies two executed continuations at each of twelve V56 decisions. The audit compared the ordered finalist dictionaries of the parent, factual branch and alternative branch. They matched in all twelve cases. At the fork, object centers, linear and angular velocities and Franka joint positions agreed at recording precision. Maximum parent-to-branch orientation difference was 0.0000064°. New RGB-D estimates differed between branches by up to 0.378 mm and 0.355°. The paired model inputs use the common archived pre-action observation. Subsequent physics and camera feedback determine the realized return.

**Low 049 stays in retention.** Its two branch outcomes are excluded from fitting and preference updates. The eleven remaining pairs each supply one factual and one alternative training action. Earlier strokes are not duplicated. Later strokes enter only through discounted return. For each pair a logistic preference loss favors the action with the larger return. Its coefficient is 0.15 times the absolute return gap capped at one. Small differences in return receive little weight.

For V59 data collection the controller gives 35% probability mass to the best feasible queue. It distributes the other 65% by softmax over feasible queues within 18 mm of the best cost at a temperature of 10 mm, dividing each weight by its first-command multiplicity. The trainer verifies every stored probability and checks the value and logit against the checkpoint used for collection.

| Acquisition | Layouts | Successes | Breaches | Executed decisions | Decisions with multiple supported actions | Median chosen probability |
|---|---:|---:|---:|---:|---:|---:|
| Round 1 | 12 | 4 | 4 | 33 | 30 | 0.633 |
| Round 2 | 12 | 8 | 1 | 37 | 34 | 0.578 |

The two rounds use different layouts, materials and shape combinations. Their observed success counts cannot establish a policy improvement.

For a fresh decision with behavior probabilities $b_i$, current logits $z_i$ and pre-update logits $z_i^0$, the local policy is proportional to $b_i\exp(z_i-z_i^0)$. At initialization it reproduces the logged behavior. For the chosen action, we multiply the advantage by the local-to-behavior probability ratio clipped to [0.25, 2]. Unsupported actions remain outside this distribution. A deterministic choice has zero direct policy gradient. This is a local update around the behavior policy. It does not differentiate through MPC search, clipping or the simulator.

Each round starts from the previous deployed weights and resets the Adam moments. It runs 96 updates at learning rate 0.0008, sampling 40 replay decisions, 24 fresh decisions and 12 matched preference pairs with replacement per update. Round 1 replays 782 historical and 22 branch actions. Round 2 replays the same actions plus the 33 previous exploration decisions, for 837 in total. Both rounds use the same eleven pairs. The three stages together run **492 optimizer updates**.

## Retention and rollback

The gate compares the candidate with the current deployment on the same 154 historical actions. It restores the prior weights if return RMSE increases by more than 0.015 or policy negative log likelihood increases by more than 0.040. The latter uses the raw logit softmax over feasible queues and measures agreement with historical choices. It differs from the collection distribution. Each folder preserves the proposal in `candidate.npz` and the accepted or restored deployment in `weights.npz`.

| Deployment | Retention RMSE | Retention MAE | Policy NLL | Current round RMSE before → after | Rollback |
|---|---:|---:|---:|---:|---|
| Initial fit | 0.5355 | 0.3681 | 0.9452 | — | Initial |
| Round 1 | 0.5314 | 0.3752 | 0.9335 | 0.5915 → 0.5549 | No |
| Round 2 | 0.5363 | 0.3846 | 0.9659 | 0.4497 → 0.4208 | No |

The current-round columns reflect fitting the same samples used for adaptation. The retention set is reused by the gate. It cannot serve as an independent test. Among the eleven training pairs the value head preferred the higher-return action in 5, 4 and 4 cases across the three checkpoints. The policy head scored 5 of 11 each time. This small sample offers little support for reliable preference learning. A useful next check is to hold out entire fork families and collect more matched continuations where the remaining budget changes the preferred action.

## Reproduce on CPU

Run from the repository root with NumPy and the project’s normal Python dependencies. No new captures or simulator are required. The default commands refit each stage from the stored recordings, compare the weights and logs, verify branch alignment and run the tests.

```powershell
python -m budget_lab.train --stage seed
python -m budget_lab.train --stage round1
python -m budget_lab.train --stage round2
python -m budget_lab.train --audit
python -m unittest discover -s tests -p 'test_budget_learn*.py'
```

The `--publish` option writes a previously absent stage. The seed feeds round 1 collection, round 1 feeds round 2, and the [round 2 weights](../reference/budget/learning/round2/weights.npz) feed the final planner. The training logs store input digests, the branch roster and the previous checkpoint identity.
