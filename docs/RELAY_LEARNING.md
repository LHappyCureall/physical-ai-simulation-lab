# V91–V92 · Can the fourth push leave a useful fifth push?

[Online scores](../relay_lab/learn.py) · [Training](../relay_lab/train.py) · [Checkpoint comparison](../relay_lab/policy_audit.py) · [Training record](../reference/relay/learning/training.json) · [Tests](../tests/test_relay_train.py)

V88 reached push five with 49 safe starts still outside tolerance. A verified action existed in all 49 states, but only ten succeeded. The nine searches with a predicted finish inside 10 mm all passed. The other 40 yielded a single pass. This [earlier result](RECOVERY_RESULTS.md) motivates a decision one step earlier. Can Franka put the object in a state where the last push has a credible chance?

## What the planner can see

On pushes four and five the model uses 22 quantities from the initial and current RGB-D poses, estimated mass and friction, proposed motion and the verified forecasts. They include predicted target progress, lateral travel, proximity to a neighbor, uncertainty across physical hypotheses and remaining error. It does not receive the next observation, contact labels, later commands or true material parameters.

A 24-unit tanh layer feeds a reachability probability and a discounted return estimate. Each output is centered over the feasible finalists at that decision. The fourth push gets a cost change of −3 mm times centered reachability. Both late pushes also get −4 mm times centered return, with the centered return clipped to [−1, 1]. Infeasible options receive no adjustment and cannot win. The score change per plan is bounded by 7 mm at push four and 4 mm at push five. With a single feasible plan the correction is exactly zero.

**Handoff supervision.** A fourth stroke receives a positive label if both neighbors stayed within 20 mm at every tick through that stroke and either the target was already within 10 mm or a feasible finalist from the next search predicted such a finish. The second condition uses a fresh observation after push four. The model is learning a proxy for the ability to finish under that search procedure. A forecasted hit can still fail in execution. Push five has no handoff label.

**Return supervision.** We reuse the [execution reward](../budget_lab/train.py). Per push it gives up to 0.18 for progress toward the goal, subtracts 0.035 and discounts by 0.94. The terminal reward adds 1 on joint success, charges a distance-sensitive penalty for a miss and charges a further 0.55 for a drift breach. The regression target uses the actual trajectory through the end, including early stops. Only commands actually issued receive return labels.

## Training and safeguards

We checked 1,758 JSON and trajectory pairs against source hashes, including the 26 [V87 branch executions](RECOVERY_LEARNING.md) and four [V88 closed-loop restarts](RECOVERY_CONTROL.md#a-second-search-after-a-stop). Each record contributes at most two late strokes. Common prefixes of forks are excluded. At an intervention the model sees the pre-restore observation used for selecting the action. After a retry the first forced command has no normal finalist pool, so only later replanned actions enter training.

| Source | Fit | Retention | Held-out |
|---|---:|---:|---:|
| V60, V64, V68, V72, V76 and V80 | 997 | 92 | 136 |
| V84 | 182 | 14 | 27 |
| V87 restarts from V84 | 33 | 0 | 0 |
| V88 | 184 | 12 | 32 |
| V88 continuations | 2 | 2 | 0 |
| **Late decisions** | **1,398** | **120** | **195** |

Layout indices 000–021 supply updates, 022–023 check retention, and 024–026 are held out. The original scene family, archive and layout identify a start. Both controllers and all restarts of a start stay together. These partitions assess this new model on historical behavior. The separate V92 panel tests the deployed policy on fresh starts.

1. Pretrain for 360 Adam steps on batches of 96 historical commands with a learning rate of 0.006. Minimize half squared return error plus 0.4 times fourth-stroke cross-entropy with L2 regularization.
2. Add V84 and the V87 restarts, then V88 and the V88 continuations. Each update uses 160 steps at 0.001 with 80 replay and 16 new commands per step. Both rounds include a direct policy gradient from the 11 fourth-stroke V87 interventions. Two other interventions began on push three and only their later execution labels enter this fit.
3. Roll back a candidate if retention return RMSE increases by more than 0.015 or the handoff Brier score increases by more than 0.010. These are tolerances, not statistical tests. If rejected, its data can still enter subsequent rehearsal. The deployment decision has a separate [qualification and independent-test check](../relay_lab/criteria.py).

| Update | Retention decisions | Handoff Brier before → after | Return RMSE before → after | Outcome |
|---|---:|---:|---:|---|
| V84 + V87 | 106 | 0.06262 → 0.06202 | 0.33257 → 0.32788 | Retained |
| V88 + continuations | 120 | 0.05895 → 0.05777 | 0.34707 → 0.34288 | Retained |

## Does the policy gradient change the decision?

For each matched pair of actual fourth strokes we start with the archived base costs and apply the two centered adjustments. A softmax over negative costs uses a 6 mm temperature. The auxiliary loss is −0.22 times the average expected return under this two-action distribution, differentiated through both network outputs. We use the actual return of each intervention and its ensuing replanned continuation. This is an offline objective restricted to the two observed actions. The controller takes a deterministic minimum over its current pool.

On the 11 training pairs, the mean modeled policy return moved from −0.38129 at initialization after historical training to −0.37983 with continued supervised updates and −0.37891 with the direct gradient. Each checkpoint preferred the alternative in exactly the same two pairs. On High 003, a successful alternative gained probability from 29.2% to 31.1%, still below half. The small gain in expected return did not produce a decision flip on these training pairs.

| Checkpoint | Held-out handoff Brier ↓ | Held-out return RMSE ↓ | V88 subset Brier ↓ | V88 subset RMSE ↓ |
|---|---:|---:|---:|---:|
| [Historical seed](../reference/relay/learning/seed.npz) | 0.09483 | **0.51232** | 0.09472 | **0.52776** |
| [Both updates, no direct gradient](../reference/relay/learning/control.npz) | **0.09310** | 0.51534 | **0.07941** | 0.53664 |
| [Retained V92 model](../reference/relay/learning/weights.npz) | 0.09325 | 0.51697 | 0.08046 | 0.53524 |

The historical test has 115 fourth-stroke labels (60 positive) and 195 returns. Its V88 subset has 18 fourth strokes and 32 returns. Handoff prediction improved slightly versus the seed. Return RMSE deteriorated despite passing the retention checks. The comparison model uses the same data, minibatches and rollback criteria with zero weight on the paired policy gradient.

## Independent checkpoint swap

The [policy audit](../relay_lab/policy_audit.py) reconstructs late V92 decisions with the historical seed, the no-gradient checkpoint and the retained model. It also removes both late scores together. For each comparison, the same feasible candidates, earlier risk terms, rotation correction and observation are held fixed. A different queue may still issue the same first command. Only the logged choice was executed. An alternative minimum gives no estimate of its physical success.

On [108 independent layouts](../reference/relay/policy.json), 52 V92 trials reached push four and 29 reached push five. The model scored those 81 late decisions. V46 supplied 91 late decisions from 56 layouts, all evaluated offline. Although the two controllers saw the same initial layouts, they visited different late states. Compare rows within each column.

| Checkpoint | V92 handoff Brier (52) | V92 return RMSE (81) | V46 handoff Brier (56) | V46 return RMSE (91) |
|---|---:|---:|---:|---:|
| Historical seed | **0.09242** | **0.45893** | **0.14276** | **0.53155** |
| No direct gradient | 0.10331 | 0.47029 | 0.14386 | 0.53453 |
| Retained V92 | 0.10355 | 0.47224 | 0.14416 | 0.53540 |

We resampled the 108 layouts 5,000 times, keeping both late decisions together for each start. On executed V92 actions the Brier difference versus the seed was **+0.01114** (95% interval +0.00368 to +0.01968). The RMSE difference was +0.01332 (−0.00002 to +0.02512). The retained model lost handoff accuracy on these new shapes. Against the no-gradient control, both difference intervals included zero. This test provides no evidence that the direct gradient improved prediction on the new panel.

Replacing V92 with either the seed or the no-gradient checkpoint changed two first commands in the fixed-pool comparison. Removing both handoff and return terms changed seven queues and six first commands. None of these comparisons switched between bodies.

| V92 action | Selected plan | Seed and control pick | V92 cost advantage | Executed final error | Peak drift |
|---|---:|---:|---:|---:|---:|
| [West 012, push four](../reference/relay/paired/west/full-012.json) | 5 | 6 | 0.00017 mm | 5.64 mm | 15.10 mm |
| [East 002, push five](../reference/relay/paired/east/full-002.json) | 1 | 4 | 0.00636 mm | 17.16 mm | 17.80 mm |

The table numbers plans from one. The JSON index starts at zero. Cost advantage is the other plan's V92 cost minus the selected cost in the planner's distance units. Both comparisons are near ties. Only the West execution passed. The [paired restarts](RELAY_CONTROL.md#what-changed-after-the-restart) subsequently tested both commands at each saved state. Both choices passed in West and both missed in East.

## Reproduce

From the repository root, run the checks with the analysis environment and archived data. Training uses CPU NumPy. Add `--publish` to training only in a fresh checkout with the earlier archives and no `reference/relay/learning` directory. Generate the policy audit once with `--publish` after the V92 paired capture.

```sh
python -m relay_lab.train
python -m relay_lab.policy_audit --rehearsal
python -m relay_lab.policy_audit reference/relay
python -m unittest discover -s tests -p "test_relay_train.py"
```
