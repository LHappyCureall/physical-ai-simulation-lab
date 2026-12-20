# V67 · What did continued learning change?

[Training](../fork_lab/train.py) · [Checkpoints](../reference/fork/learning/) · [Exploration replay](../reference/fork/learning/acquisition.json) · [V65 physical branches](FORK_BRANCH.md) · [Planner](../fork_lab/planner.py)

**Both updates passed the retention check.** From the seed to round two, historical return RMSE fell from 0.59019 to 0.57526 and mean squared error of the joint-pass probability fell from 0.14686 to 0.14033. On [new V68 layouts](#did-the-adapted-model-change-frankas-commands-on-v68), replacing the seed changed one of 317 commands. Probability forecasts on the last two pushes became less accurate.

## Where the training data came from

The [three-output network](../fork_lab/learn.py) uses the same 35 causal features and 32-unit tanh hidden layer as [V63](CLEARANCE_LEARNING.md). It predicts discounted return, a policy logit and the probability of finishing within the joint constraints. A pass requires a final target XY error at most 10 mm **and** both neighbors staying within 20 mm of their initial centers at every 240 Hz tick. The probability depends on subsequent behavior and earlier drift. It cannot certify a safe path.

V67 treats earlier benchmarks as historical development data. The full controller contributes after-probe decisions only. Every layout belongs to a single partition. The final eight layouts per V46, V52 and V56 split and the final five per V60 and V64 split are reserved for monitoring forgetting. This keeps V64 cases 022–026 separate in each family. The V67 qualification trials and V68 tests and ablations stay outside training and retention.

| Archive | Fitting layouts | Retention layouts | Fitting decisions | Retention decisions |
|---|---:|---:|---:|---:|
| V46 | 88 | 16 | 266 | 55 |
| V52 | 92 | 16 | 267 | 48 |
| V56 | 92 | 16 | 249 | 51 |
| V60 | 88 | 20 | 240 | 54 |
| V64 | 88 | 20 | 240 | 61 |
| **Total** | **448** | **88** | **1,262** | **269** |

The seed adds 11 eligible V57 and 16 V63 physical branch pairs. Each pair contributes two decisions from the same archived observation, with each return computed from the respective executed suffix. The seed therefore sees 1,316 decisions. The acquisition rounds add [13 V65 intervention pairs](../reference/fork/branches/returns.json). Round two also replays the 40 first-round actions. Branch replay excludes the duplicated trajectory prefix, and no action is counted twice within a branch.

The V65 trials give an important negative result. All 26 suffixes failed the joint criterion. The alternative fourth push improved the discounted return on six of 13 layouts. All three checkpoints ranked the higher return first in 9/13 pairs by value and 8/13 by policy logit. The branch targets contain progress and safety information even though no pair supplies a successful finish. The later two checkpoints have already seen these examples.

## How the update works

The [reward](../budget_lab/train.py) credits progress and penalizes each push, a terminal miss and any neighbor breach. The discount is 0.94. The [V63 objective](CLEARANCE_LEARNING.md#return-and-policy-updates) combines Huber loss on executed returns, a policy gradient using clipped advantages, a preference term on physical branch pairs and half the Bernoulli cross-entropy of the observed joint outcome. Fresh actions use the logged sampling distribution with a clipped probability ratio. Previous exploration actions re-enter as offline experience.

V67 adds **distillation on historical replay**. At each round's start the incoming model is frozen. Its action probabilities, returns and pass probabilities serve as targets over the full feasible candidate pool of each sampled replay decision. The additional objective averages over decisions. The value and probability terms average over candidates within a decision, keeping larger pools from dominating.

| Term | Weight |
|---|---:|
| KL divergence from the teacher's action distribution to the student's | 0.60 |
| Half squared difference in return estimates | 0.20 |
| Bernoulli cross-entropy using the teacher's pass probabilities | 0.20 |

Adam fits the seed for 480 updates at 0.0024, sampling 64 replay decisions per update. Each online round uses 96 updates at 0.00025 with 48 replay and 16 fresh decisions. Every update samples 12 intervention pairs with replacement. All weights are trained on CPU. The [unit test](../tests/test_fork_train.py) checks the distillation gradient by finite differences on pools of one, two and six candidates.

## What Franka experienced

Each acquisition round covers eight low-friction and eight high-friction layouts. Exploration puts 35% of the probability on the greedy queue and samples the remainder among feasible queues within 18 mm of the best cost. The softmax temperature is 10 mm and repeated first commands receive a multiplicity correction. A mixed decision assigns positive probability to at least two queues. Several queues can begin with the same command.

| Acquisition policy | Layouts | Passes | Breaches | Decisions after probe | Mixed | Non-greedy first commands |
|---|---:|---:|---:|---:|---:|---:|
| [Round 1 using seed](../reference/fork/round1/) | 16 | 5 | 8 | 40 | 36 | 12 |
| [Round 2 using round 1](../reference/fork/round2/) | 16 | 8 | 4 | 38 | 30 | 9 |

The layouts, materials and target shapes changed between rounds. Comparing the two raw pass counts cannot isolate a learning effect. [Acquisition replay](../fork_lab/acquisition.py) rechecked 56 Isaac Sim trials including 24 qualification runs, covering 237 planning calls, 198 executed strokes, 389 visual updates and 124,514 physics ticks. Only the 32 exploration trials entered the updates.

| Fit to the current round | Replay | Fresh | Return RMSE before → after | Brier before → after |
|---|---:|---:|---:|---:|
| Round 1 | 1,342 | 40 | 0.67523 → 0.60948 | 0.13237 → 0.10145 |
| Round 2 | 1,382 | 38 | 0.67912 → 0.66386 | 0.14326 → 0.13884 |

To measure decision changes we held each recorded observation and candidate pool fixed and repeated greedy selection with the incoming and updated weights. Incoming costs had to reproduce the log first. The resulting 1/40 and 0/38 command changes measure sensitivity on those particular observations. Exploration itself changed 21 of the 78 first commands relative to greedy selection.

## Retention and rollback

The guard compares each candidate against the immediately preceding retained network. It restores the previous weights if **any** metric exceeds its allowance. Action NLL measures agreement with historical choices over feasible queues. Brier measures squared probability error on actual joint outcomes. The late subset contains 103 decisions at pushes four and five. The same historical set is reused for both checks, with several decisions per trajectory.

| Retention check | Return RMSE | Action NLL | Brier | Late Brier | Decision |
|---|---:|---:|---:|---:|---|
| Allowed increase | 0.00800 | 0.02000 | 0.00500 | 0.01000 | |
| [Seed](../reference/fork/learning/seed/training.json) | 0.59019 | 0.94161 | 0.14686 | 0.09565 | Initial |
| [Round 1](../reference/fork/learning/round1/training.json) | 0.58125 | 0.93778 | 0.14211 | 0.09928 | Keep |
| [Round 2](../reference/fork/learning/round2/training.json) | 0.57526 | 0.94257 | 0.14033 | 0.09654 | Keep |

Each stage preserves both the fitted `candidate.npz` and the retained `weights.npz`. The two files agree within each stage. The [final weights](../reference/fork/learning/round2/weights.npz) have SHA-256 `3944587f83d4fa00905872b01afe403cd864d704af640a76ade7d2543bc2b063`. The separate qualification trials determine eligibility for policy promotion.

## Did distillation prevent a rollback?

The [offline ablation](../fork_lab/distillation.py) reruns each round twice, with and without distillation. Both fits start from that round's recorded teacher and reuse identical data, batch draws and learning rates. Round two starts from the deployed first update in both conditions. This isolates the immediate effect of removing the term in one update. No alternative model was deployed or saved.

| [Control results](../reference/fork/learning/distillation.json) | Return RMSE | Action NLL | Brier | Late Brier | Decision under the guard |
|---|---:|---:|---:|---:|---|
| Round 1 without distillation | 0.58390 | 0.93579 | 0.14359 | 0.10305 | Keep |
| Round 2 without distillation | 0.57482 | 0.94543 | 0.14046 | 0.09596 | Keep |

Both controls also pass. Distillation helps historical return RMSE and late Brier in the first update, and slightly worsens both in the second. These data give mixed evidence for distillation. The first round's lower fit error without distillation also shows the cost of constraining changes on replay.

## Did the adapted model change Franka’s commands on V68?

**On 108 new layouts, replacing the seed with the final model changed one of 317 first commands (0.32%).** The changed decision was push four on [High 006](../reference/fork/paired/high/full-006.json). Both models chose to push the target. The deployed command led to a successful episode with 8.93 mm final error and 14.96 mm peak neighbor displacement. The seed command's outcome on that state remains unknown.

The [independent offline audit](../fork_lab/policy_audit.py) reads the `full` arm after deployment. It freezes each observed state, feasible candidate pool, corrected poses and other search costs. It recomputes the three neural outputs and reconstructs the value, policy and reach costs without calling the planner's adjustment function. With the round-two network it must reproduce the archived scores, costs, selected queues, behavior probabilities and executed commands. It repeats ranking with each older checkpoint and with the three V67 adjustments removed. Removing the value term also removes its hand-coded obstacle fee.

One layout stopped after the probe. On the other 107 layouts, the arm executed 317 subsequent commands. Multiple queues can share a first command. The [switch report](../reference/fork/policy.json) counts both changes and records each affected state. A body change means the selected object index changed.

| Frozen-pool comparison | Queue changes | First-command changes | Body changes | Layouts with a command change |
|---|---:|---:|---:|---:|
| Seed → round 1 | 3 | 2 (0.63%) | 0 | 2 / 108 |
| Round 1 → round 2 | 2 | 1 (0.32%) | 0 | 1 / 108 |
| Seed → round 2 | 1 | 1 (0.32%) | 0 | 1 / 108 |
| V67 adjustments off → round 2 | 14 | 10 (3.15%) | 1 | 10 / 108 |

The following counts refer to changes in first commands, with the seed-to-final body changes shown separately.

| Push | Executions | Seed → round 1 | Round 1 → round 2 | Seed → round 2 | Body changes from seed | V67 adjustments off → round 2 |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 107 | 0 | 0 | 0 | 0 | 0 |
| 3 | 92 | 1 | 1 | 0 | 0 | 1 |
| 4 | 71 | 1 | 0 | 1 | 0 | 5 |
| 5 | 47 | 0 | 0 | 0 | 0 | 4 |

### Accuracy on executed actions

Each network scores the **same actions the deployed controller actually took**. The label is that trajectory's measured return or joint outcome. Differences below use round two minus seed. Negative differences favor adaptation. The 95% percentile intervals use 5,000 paired bootstrap draws, resampling whole layouts within each scene family and recomputing decision-weighted errors. The 118 actions at pushes four and five form the late subset.

| Metric | Seed | Round 1 | Round 2 | Difference [95% interval] |
|---|---:|---:|---:|---:|
| Return RMSE | 0.56733 | 0.58945 | 0.57657 | +0.00924 [−0.00812, +0.02633] |
| Brier | 0.14545 | 0.16195 | 0.15511 | +0.00967 [−0.00193, +0.02055] |
| Late Brier | 0.11205 | 0.13582 | 0.12641 | +0.01436 [+0.00327, +0.02585] |

**The historical improvement did not carry over to these test actions.** The final network's errors were higher on all three measures. Only the late Brier interval excludes zero. These are exploratory, unadjusted comparisons conditional on the deployed controller's choices. Changing a command can alter every later observation, so this analysis cannot estimate how many additional physical trials would have passed under another policy. The separate `noadapt` and `full` executions address closed-loop effects.


## Reproduce

Run from the repository root with the [analysis dependencies](../requirements-world.txt). Acquisition replay also needs a C++17 compiler on PATH. The stage commands retrain in memory and check saved weights and reports. The separate audit verifies the checkpoint chain, source hashes, selection rules, branch preferences and greedy command comparisons.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m fork_lab.train --stage seed
python -m fork_lab.train --stage round1
python -m fork_lab.train --stage round2
python -m fork_lab.train --audit
python -m fork_lab.acquisition
python -m fork_lab.distillation
python -m fork_lab.policy_audit reference/fork
python -m unittest discover -s tests -p 'test_fork_train.py'
python -m unittest discover -s tests -p 'test_fork_policy.py'
```

In a fresh output tree, add `--publish` once per stage. Fit the seed before collecting round one. Complete the V65 physical branches and round-one exploration before fitting the first update. Use the retained first update to collect round two, then fit that round and use its retained weights for qualification. The writer refuses to replace an existing stage.
