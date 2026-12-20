# V62–V63 · Can the arm predict a successful finish?

[Inference](../clearance_lab/learn.py) · [Optimization](../clearance_lab/train.py) · [Decision rule](../clearance_lab/planner.py) · [Training logs and weights](../reference/clearance/learning/) · [Physical intervention schedules](../reference/clearance/branches/)

**Both reinforcement updates reduced error on their own experience. Both were rolled back.** The negative log likelihood of historical actions increased by 0.02766 after round one and by 0.02224 after round two. The predeclared allowance was 0.020. V64 therefore uses the original three-output seed network. The [paired benchmark](CLEARANCE_RESULTS.md) tests the entire controller, including new sensing and search.

## What the model predicts

For each verified candidate the network returns a discounted action value, a policy logit and the estimated probability of a joint pass by the end of the episode. Franka executes one command and observes the scene again. The outcome reflects the subsequent policy's choices and any earlier neighbor breach, so even an accurate estimate depends on the behavior in these data. It cannot certify physical reachability or safety.

The [35 inputs](../budget_lab/learn.py) include the number of remaining pushes, target progress, contact geometry, predicted drift and the fraction of material hypotheses that forecast a hit. Features use only data available when choosing a command. A 32-unit tanh layer feeds three linear outputs. A sigmoid maps the last output to a probability. The network never receives the measured terminal outcome at inference.

```python
from clearance_lab import learn, robot

network = learn.load(robot.MODEL)
scores = learn.infer(network, observed, origin, goal, remaining, finalists)
values, logits, reach = scores.T
```

The controller centers the reachability probability over feasible finalists, clips each deviation to ±0.5 and subtracts it from cost after multiplying by a scale. This scale is 2 mm on pushes two and three, 9 mm on push four and 5 mm on push five. The inherited budget and policy adjustments receive weights of 0.30 and 0.58. Physical feasibility still determines which options can win. The `noreach` ablation disables the probability adjustment. The `noadapt` ablation uses the seed weights and keeps all three outputs.

## Training populations

Whole layouts stay together. The seed draws from the full policy of four historical studies. These earlier tests are now development data. V64 qualification, paired evaluation and ablation executions never enter this training process.

| Archive | Fitting layouts | Retention layouts | Fitting decisions | Retention decisions |
|---|---:|---:|---:|---:|
| V46 | 88 | 16 | 266 | 55 |
| V52 | 92 | 16 | 267 | 48 |
| V56 | 92 | 16 | 249 | 51 |
| V60 | 88 | 20 | 240 | 54 |
| **Total** | **360** | **68** | **1,022** | **208** |

The final eight layouts per V46, V52 and V56 group and the final five per V60 group go to retention. Counts include all scheduled layouts, including early stops without a post-probe decision. The first probe is excluded from network fitting. The archived policy and return labels use each controller's own subsequent trajectory. Each executed action after the probe gets a binary label of one if the final target XY error is at most 10 mm and both neighbors stay within 20 mm of their reset centers over **all** 240 Hz physics ticks. Otherwise it gets zero.

The [older failure study](BUDGET_BRANCH.md) contributes 11 eligible paired interventions. V56 Low 049 remains in retention, so its branch pair is omitted. Starting with round one, the [new schedule](../clearance_lab/branch.py) adds 16 pairs from V60 failures, four per scene. The two commands are evaluated on the same archived observation. Each return comes from executing its own continuation in Isaac Sim. Replay includes only the two intervention decisions per pair. Their prefixes and later commands are excluded from branch replay. Restarts can drift from the original trajectory.

## Return and policy updates

Each push earns 0.18 times the reduction in goal error divided by 60 mm, clipped before scaling to [−1, 1], less 0.035. The terminal step adds 1 for success. Failure instead adds −0.30 and loses another 0.008 per millimeter outside the 10 mm threshold, capped at an additional 0.45. A neighbor breach subtracts another 0.55. The return sums rewards to actual termination at discount 0.94.

The [V59 objective](../budget_lab/train.py) provides a Huber critic, a policy gradient for executed decisions and a preference loss on measured return differences. Deterministic historical actions use an imitation term plus a clipped advantage. The behavior distribution during exploration mixes 35% greedy mass and 65% Boltzmann sampling within 18 mm of the minimum feasible cost, with a 10 mm temperature and duplicate first-command correction. The trainer checks these probabilities and all feasible network outputs against the action logs. For fresh experience, it reweights logged probabilities by the change in policy logit relative to the incoming checkpoint. The selected probability ratio is clipped to [0.25, 2] before multiplying by the advantage. Older exploration actions return as ordinary offline experience. These offline and clipped updates are approximate.

The new reachability gradient adds half the Bernoulli cross-entropy of each chosen action. Adam trains the seed for 400 updates at 0.0025 using batches of 64 replay decisions. Each exploration round uses 96 updates at 0.00045 with batches of 48 replay and 16 fresh decisions. Every update also samples 12 pairs with replacement for the preference term. The two rounds use different shapes and material settings from the [acquisition schedule](../clearance_lab/robot.py).

## Retention and rollback

The incoming model is restored if **any** of four errors increases by more than its preset allowance. The limits are 0.008 for return RMSE, 0.020 for historical action negative log likelihood, 0.005 for the Brier score and 0.010 for the Brier score on the last two pushes. Both candidate and retained checkpoints are saved. This is a forgetting check. The robot's separate qualification block decides promotion.

Brier score is mean squared error of the joint-pass probability. The late subset contains 79 decisions at pushes four and five. All errors in this table use the same retained historical decision set. Several decisions share a trajectory, and the retention set is reused in model selection.

| Historical retention | Return RMSE | Action NLL | Brier | Late Brier | Decision |
|---|---:|---:|---:|---:|---|
| [Seed](../reference/clearance/learning/seed/training.json) | 0.53361 | 0.89425 | 0.12473 | 0.07832 | Initial model |
| [Round 1 candidate](../reference/clearance/learning/round1/training.json) | 0.53325 | 0.92192 | 0.12368 | 0.07751 | Restore seed |
| [Round 2 candidate](../reference/clearance/learning/round2/training.json) | 0.54064 | 0.91649 | 0.12850 | 0.08123 | Restore seed |

Round one improved the historical return and probability scores slightly. Round two worsened all four historical metrics. Action NLL measures the log loss of the historical choice under a softmax of the policy logits over feasible candidates. It measures agreement with the recorded choice. Disagreement can reflect a useful departure from a poor historical policy. The rollback rule alone cannot tell which controller wins a new physical trial.

The files `candidate.npz` contain the fitted updates. Each `weights.npz` contains the network retained after the guard. All three retained files have the same SHA-256 digest, `c7ef284b5ec7227802becbea631a18cf177d92456d6afd37aca23afbe3f8fe19`. The scheduled `noadapt` and `full` arms are thus repeated executions of the same model. Any score difference between those two arms measures run variability. The [second rejected candidate](../reference/clearance/learning/round2/candidate.npz) is available separately.

## What the arm actually experienced

| Acquisition | Layouts | Passes | Breaches | Post-probe actions | Mixed choices | Non-greedy commands |
|---|---:|---:|---:|---:|---:|---:|
| [Round 1](../reference/clearance/round1/) | 16 | 8 | 2 | 45 | 36 | 14 |
| [Round 2](../reference/clearance/round2/) | 16 | 9 | 3 | 42 | 36 | 11 |

Mixed choices have more than one queue with nonzero sampling probability. The final column counts changes in the first command relative to greedy search on the recorded candidates. Queues with the same first command can differ in later commands. Both rounds used the seed policy on different layouts. Their success counts cannot be compared as evidence of improvement.

| Error on the round's own actions | Return RMSE before → candidate | Brier before → candidate | Replay decisions | Fresh decisions |
|---|---:|---:|---:|---:|
| Round 1 | 0.55522 → 0.53827 | 0.13036 → 0.12642 | 1,076 | 45 |
| Round 2 | 0.46742 → 0.43935 | 0.08262 → 0.06699 | 1,121 | 42 |

These are fitting errors. The training logs store incoming scores under `fresh_before`, fitted scores in the last `trace` entry's `fresh` field and the retained model's scores under `fresh_after`. Round two replays the 45 first-round actions even though the first update was rejected.

On the 16 new pairs the repeated original command and alternative each passed once, on different layouts. The seed policy preferred the higher discounted return in 9 pairs. Round one also preferred it in 9 pairs and round two in 10. Both updates saw these branches during fitting. The seed's value ranking favored the higher measured return in 7 pairs and the second candidate in 8. Some pairs have almost equal returns and only two differ in their binary pass labels.

## Would the update have changed an action?

We held each exploration observation and verified candidate pool fixed, removed the original scaling of the pose and contact costs and reapplied the [planner's adjustment](../clearance_lab/planner.py). First, the retained model had to reproduce the logged costs. Replacing that model with the candidate changed the greedy first command on **1 of 45** round-one decisions and **0 of 42** round-two decisions. The comparison holds the eligible commands and previous observations fixed. It gives no outcome for an unexecuted action.

Run the following from the repository root in a checkout with the analysis dependencies.

```python
from copy import deepcopy
import numpy as np
from clearance_lab import learn, planner
from clearance_lab.train import DEST, ROOT, read

for stage in ("round1", "round2"):
    retained = learn.load(DEST/stage)
    candidate = learn.load(DEST/stage/"candidate.npz")
    changed = total = 0
    for path in sorted((ROOT/stage).glob("*/explore-*.json")):
        log = read(path)
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
            obs, goal, actions = z["observed"], z["goal"], z["actions"]
        for k in range(1, len(actions)):
            pool = log["plans"][k]["horizon"]["finalists"]
            def greedy(net):
                new = deepcopy(pool)
                for r in new:
                    r["onset_cost_m"] /= .45
                    r["cost_m"] = r["base_cost_m"]+r["onset_cost_m"]+r["pose_cost_m"]/.70
                scores = learn.infer(net, obs[k], obs[0], goal, 5-k, new)
                planner.adjust(new, scores, obs[k], goal, 5-k, "explore")
                if net is retained:
                    np.testing.assert_allclose([r["cost_m"] for r in new],
                                               [r["cost_m"] for r in pool], atol=1.e-8)
                best = min((r for r in new if r["feasible"]), key=lambda r:r["cost_m"])
                return best["commands"][0]
            changed += int(greedy(retained) != greedy(candidate))
            total += 1
    print(stage, changed, total)
```

## Reproduce the training

From a full checkout, use one thread for OpenBLAS and OpenMP. The following commands retrain in memory and compare the logs and weights. The audit separately checks source hashes, the acquisition policy, candidate errors, model identity and restoration decisions.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m clearance_lab.train --stage seed
python -m clearance_lab.train --stage round1
python -m clearance_lab.train --stage round2
python -m clearance_lab.train --audit
python -m unittest discover -s tests -p 'test_clearance_train.py'
```

With a fresh output tree, add `--publish` to each training stage once. Train the seed before collecting round one. After completing the branch study and first exploration round, train round one. Pass its retained weights to the second acquisition and train round two after collecting that round. The writer refuses to replace a stage.
