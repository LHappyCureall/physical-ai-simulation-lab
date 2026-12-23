# V75 · Does the acquisition policy matter for learning?

[Training](../stage_lab/train.py) · [Checkpoint format](../stage_lab/learn.py) · [Weights and logs](../reference/stage/learning/) · [Acquisition schedules](../stage_lab/robot.py)

**Both online updates passed the retention checks.** Treating the fresh actions as ordinary historical replay caused both fitted controls to fail the intervention-return check. On the 97 exploration decisions, the retained updates changed no greedy first commands.

## Learning from actual commands

The [V71 paired optimizer](CYCLE_LEARNING.md#how-paired-feedback-enters-the-gradient) trains the value, policy and joint-pass heads on executed outcomes. V75 adds the 108 historical V72 full-policy trajectories and reuses all 56 earlier pairs of physical interventions. The [35 input features](../budget_lab/learn.py) describe the observation and candidate forecast before the action, including the remaining push budget. Franka executes a single command from the selected queue. Later commands come from subsequent observations.

The [return function](../budget_lab/train.py) rewards target progress and terminal success, penalizes each stroke, terminal error and neighbor displacement beyond the allowed limit, and discounts at 0.94. A joint pass requires the target to finish within 10 mm of its goal and both neighbors to stay within 20 mm of their reset positions at all physics ticks. The binary label is shared across the trajectory. Each value label sums rewards from that particular push to actual termination.

For each matched intervention the two forced commands share one archived observation and use their own measured suffix returns. The update differentiates expected return under a two-action softmax, fits the value difference and preserves relative network outputs during adaptation. The full controller also applies geometry costs and feasibility checks, so expected return on these pairs is a training diagnostic.

## Where the data came from

The full controller from each historical benchmark supplies all executed decisions after its probe. The last eight layouts per V46, V52 and V56 family and the last five per V60, V64, V68 and V72 family are reserved for the retention checks. In V72, cases 000–021 enter fitting, and 022–026 enter retention in each of four scenes. Qualification and the new paired tests and ablations are excluded from both.

| Source | Fit layouts | Retention layouts | Fit actions | Retention actions |
|---|---:|---:|---:|---:|
| [V46 through V68](CYCLE_LEARNING.md#split-and-supervision) | 536 | 108 | 1,521 | 327 |
| [V72 full](../reference/cycle/paired/) | 88 | 20 | 255 | 54 |
| **Total** | **624** | **128** | **1,776** | **381** |

The 11 V57, 16 V63, 13 V65 and 16 V71 matched pairs add 112 decisions. These replays share layouts with development episodes. The [seed](../reference/stage/learning/seed/training.json) therefore fits **1,888 decisions**. It ranks the higher measured return first in 35 of 56 pairs by value and 39 by policy logit. Four pairs have different binary outcomes.

## How the probability of the executed action enters the update

Exploration assigns 35% probability to greedy selection. It distributes the remaining 65% among feasible queues within 18 mm of the lowest cost, with a 10 mm softmax temperature and a correction for duplicate first commands. The training reader checks this distribution and all three predictions on feasible candidates against the recorded controller.

For fresh decisions, each logged probability is multiplied by the exponential of the policy logit change since collection. Normalization gives an updated distribution on the same support. The policy gradient uses the chosen action's updated-to-logged probability ratio clipped to [0.25, 2], multiplied by the observed return minus a probability-weighted value baseline, with the advantage clipped to [−1, 1]. Previous exploration actions become ordinary historical replay in the next round.

Adam trains the seed for 500 steps at 0.0023 with 64 decisions per step. Each subsequent round starts from the last retained network and runs 112 steps at 0.00022 with 48 replay and 16 fresh decisions per update. Every update adds 16 matched pairs. The incoming network also supplies the [distillation targets](FORK_LEARNING.md#how-the-update-works) for the replay pools.

## Exploration and fitting

Each round covers eight low-friction and eight high-friction layouts. The first round uses the seed. The second uses the first retained update. The target shapes, reset poses and materials change between rounds. Equal pass counts therefore say little about adaptation. A mixed decision gives multiple queues nonzero sampling probability. Several queues can begin with the same command.

| Collection | Passes | Breaches | After-probe actions | Mixed decisions | First commands different from greedy |
|---|---:|---:|---:|---:|---:|
| [Round 1](../reference/stage/round1/) | 9/16 | 2 | 45 | 33 | 5 |
| [Round 2](../reference/stage/round2/) | 9/16 | 1 | 52 | 40 | 9 |

| Fit on current experience | Replay decisions | Fresh decisions | Return RMSE before → after | Brier before → after |
|---|---:|---:|---:|---:|
| Round 1 | 1,888 | 45 | 0.31348 → 0.30415 | 0.02257 → 0.01988 |
| Round 2 | 1,933 | 52 | 0.52910 → 0.50797 | 0.13839 → 0.12966 |

The incoming checkpoint must reproduce the archived ranking costs before the diagnostic swaps in the updated weights. This comparison keeps observations, queues, geometric feasibility and world and staging costs fixed. Exploration changed the greedy first command in 14 of 97 decisions. Neither retained update changed a greedy command on its own exploration observations.

## Which updates passed the retention check?

The guard restores the previous network if any historical error exceeds its allowed increase or the mean expected return on the same 56 intervention pairs drops. Return RMSE, action negative log likelihood and Brier score use 381 decisions from historical retention layouts. Brier measures the squared error of the estimated joint-pass probability. Late Brier uses only 142 decisions on pushes four and five. The intervention pairs are training data.

| Network | Return RMSE | Action NLL | Brier | Late Brier | Pair return | Decision |
|---|---:|---:|---:|---:|---:|---|
| Limit on error increase or return drop | 0.00800 | 0.02000 | 0.00500 | 0.01000 | 0 | |
| Seed | 0.58498 | 0.78503 | 0.14449 | 0.10154 | −0.359293 | Initial |
| [Round 1](../reference/stage/learning/round1/training.json) | 0.58453 | 0.78235 | 0.14432 | 0.10088 | −0.359235 | Keep |
| [Round 2](../reference/stage/learning/round2/training.json) | 0.58613 | 0.78223 | 0.14406 | 0.10271 | −0.358734 | Keep |

Both candidates passed all five checks. The retained policy improved the mean two-action return by 0.000559. The number of correctly ranked pairs stayed at 35 by value and 39 by policy logit. Historical Brier improved slightly overall, while late Brier and return RMSE got worse. Each stage stores the fitted `candidate.npz` and the selected `weights.npz`. The [final weights](../reference/stage/learning/round2/weights.npz) have SHA-256 `fa027da397c2746186797d574bc988f8b4d6d7ecd6b9503a5ec6a3d0cf4c21c5`.

## Was the logged acquisition distribution useful?

The [offline control](../reference/stage/learning/behavior_control.json) fits each round twice with identical incoming weights, observations, actions, outcomes, branch examples and batch draws. First the trainer must reproduce the deployed candidate. The control then treats fresh samples like historical replay, using the historical imitation and clipped-advantage rule instead of the logged exploration probabilities. Both versions still train on the same observed returns. The second control starts from the actual first-round checkpoint.

| Update using the historical rule | Return RMSE | Action NLL | Brier | Late Brier | Pair return | Guard result |
|---|---:|---:|---:|---:|---:|---|
| Round 1 | 0.58468 | 0.78161 | 0.14422 | 0.10061 | −0.359687 | Roll back |
| Round 2 | 0.58603 | 0.77579 | 0.14409 | 0.10266 | −0.360197 | Roll back |

Both control fits cleared the four historical error checks and failed the pair-return check. The acquisition-aware update gave higher pair return in both rounds, while the historical rule achieved lower action NLL and late Brier in both. The control tests how the algorithm uses the same experience. It provides no closed-loop outcome for either discarded model.


## Reproduce

From the repository root with the [analysis dependencies](../requirements-world.txt), use a single BLAS thread. The training commands retrain in memory and compare weights and reports. Acquisition replay also requires a C++17 compiler on PATH.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m stage_lab.train --stage seed
python -m stage_lab.train --stage round1
python -m stage_lab.train --stage round2
python -m stage_lab.train --audit
python -m stage_lab.train --control
python -m stage_lab.acquisition
python -m unittest discover -s tests -p 'test_stage_train.py'
```

In a new output tree, publish the seed before collecting the first round. Train after each completed acquisition and use the retained checkpoint for the next block. Add `--publish` once to each new training or audit artifact writer. Existing output stages are protected from overwrites.
