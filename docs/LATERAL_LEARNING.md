# V93 and V96 · Can a new contact bring the target back on line?

[Features and inference](../lateral_lab/learn.py) · [Physical labels](../lateral_lab/learn_data.py) · [Training](../lateral_lab/train.py) · [Checkpoint audit](../lateral_lab/learn_audit.py) · [Training log](../reference/lateral/learning/training.json)

In [V92](RELAY_RESULTS.md#what-made-the-final-placement-difficult), 19 of 20 safe misses after five pushes ended more than 10 mm to the side. In 16 of those 20 trials the object was already that far off the line after push two. V93 asks how much sideways error will remain after one more action. V96 also estimates the return from that choice through the end of the episode.

## Two views of the same candidate

Draw a line from the target center at reset to the goal. The current position is the origin of the next push, but the reference line stays fixed. Let $n$ be a unit normal to that line, $g$ the goal and $x_{t+1}$ the target center after settling. The one-step label in millimeters is

$$
e_{t+1}=1000\left|n^\top(x_{t+1}-g)\right|.
$$

The network predicts this error for each finalist. A smaller estimate indicates a more controllable lateral correction. A candidate can end on the line and still miss along it, or it can move a neighbor too far. The planner retains its original costs and verification checks. The [side contact generator](../lateral_lab/actions.py) proposes alternative approach directions before ranking.

**State and supervision.** The online reference line uses the initial RGB-D observation. The label uses the actual reset and landing poses. The 30 inputs include the [earlier 22 features](../relay_lab/learn.py) plus the last-push flag, absolute offset, predicted reduction, current and predicted along-line errors, landing offset and paddle sweep relative to the initial error side, and the absolute solver prediction. Neither future observations nor measured labels enter the online predictor. A 32-unit tanh layer feeds two outputs.

- The lateral head learns a residual on the solver estimate in units of 20 mm. Its loss is 1.5 times a Huber loss with a 4 mm transition. The forecast used for ranking is bounded below by zero.
- The return head fits discounted Monte Carlo returns with squared loss. The [execution reward](../budget_lab/train.py) credits target progress, deducts a stroke cost and rewards a joint pass. A breach of the displacement limit at any physics tick carries an additional penalty. The discount is 0.94.

**Online effect.** The probe and second push receive zero learned cost. Starting at push three, the controller subtracts the feasible-set means from the two outputs and clips each resulting difference to [−1, 1]. It adds up to ±3 mm for lateral error and up to ±2 mm with the opposite sign for return. A single feasible plan receives zero cost change. Inspect `plans[j].horizon.lateral.rows` in a full decision log to see each forecast, cost and selected queue.

## Learning from execution branches

The [loader](../lateral_lab/learn_data.py) verifies both hashes for each of 2,006 recorded trajectories. It uses only executed pushes three through five. Each split uses layout indices 0–21 for fitting, 22–23 for retention checks and 24–26 for historical testing. The controller pair and all restarts of a given layout share its partition. The table counts individual training or evaluation strokes.

| Source | Fit | Retention | Historical test |
|---|---:|---:|---:|
| V60 through V84 paired | 2,238 | 196 | 302 |
| V87 restarts | 37 | 0 | 0 |
| V88 paired and resumed | 331 | 28 | 54 |
| V92 paired | 271 | 31 | 47 |
| V92 restarts | 42 | 2 | 0 |
| Total | 2,919 | 257 | 403 |

We exclude copied prefixes. Each forced choice uses its archived pre-intervention observation. Later replans use fresh observations. The forced action on a resumed V88 search lacks a comparable finalist pool, so only its later replans enter the data. V92 interventions at push two can contribute later transitions but fall outside the branch objective.

**Pair objective.** The two arms of a restart share the archived decision state. Each arm receives its actual remaining return $G_i$. For this two-action comparison we use the archived base cost plus the two centered learned costs, all in meters. With costs $C_a,C_b$ and temperature 0.004 m, the optimizer minimizes

$$
-0.25\,[pG_a+(1-p)G_b],\qquad
p=\sigma((C_b-C_a)/0.004).
$$

The gradient includes both cost clips and the nonnegative forecast bound. The [finite-difference tests](../tests/test_lateral_train.py) check both the two-action objective and the shared network derivative. The online planner selects the minimum feasible cost and can also use the V95 rotation term. The soft two-action objective trains only on actual restarts. It supplies no execution label for an untested candidate.

**Continual updates.** Pretraining uses 420 Adam steps on V60–V84. The first update adds 368 examples and 13 [V87 comparisons](../reference/recovery/branches/scores.json). The second adds 313 examples and 12 [V92 comparisons](../reference/relay/forks/results.json), retaining all 13 older pairs. Each update runs 160 steps, sampling 80 prior and 16 newer examples with replacement per step. Each step also uses all currently available branch pairs. The control repeats the same sequence with zero weight on the direct branch gradient.

An update rolls back if return RMSE worsens by more than 0.015 or lateral MAE worsens by more than 0.15 mm on the available retention layouts. Both updates passed. Promotion to control the simulated Franka requires a separate [independent check](../lateral_lab/criteria.py).

| Retention panel | Lateral MAE before → after | Return RMSE before → after |
|---|---:|---:|
| First update, 224 strokes | 1.964 → 1.980 mm | 0.4272 → 0.4179 |
| Second update, 257 strokes | 1.947 → 1.934 mm | 0.4510 → 0.4534 |

## Historical checks

| Model | Lateral MAE, 403 strokes | Lateral P95 | Return RMSE | Expected return on 25 training pairs |
|---|---:|---:|---:|---:|
| Solver | 1.764 mm | — | — | — |
| Pretrained | 1.745 mm | 5.081 mm | 0.5635 | −0.01146 |
| Two updates without direct branch loss | 1.719 mm | 5.071 mm | 0.5648 | −0.01125 |
| V96 | 1.729 mm | 5.132 mm | 0.5651 | −0.01075 |

The return objective improved slightly on the training pairs. Only six of the 25 pairs had an absolute return gap above 0.1, all from V87. This leaves little signal to distinguish the recent choices. The control had lower average lateral error than V96 on the historical test. The V96 return error also exceeded the pretrained model's. These data do not establish an improvement in control.

## Independent V96 predictions

The [checkpoint audit](../reference/lateral/policy.json) replays the selected action and every feasible alternative on its archived RGB-D frame with the three frozen checkpoints. The base cost, world score and candidates stay fixed. For forecast errors, the outcome is known only for the command that actually ran. V96 issued 192 pushes after the second push across 97 of the 108 primary layouts. The other 11 supplied no late action.

| Predictor on V96 actions | Lateral MAE | Return RMSE |
|---|---:|---:|
| Solver | 1.8695 mm | — |
| Pretrained | 1.9129 mm | 0.5630 |
| Updated without direct branch loss | 1.8620 mm | 0.5680 |
| V96 | 1.8738 mm | 0.5684 |

The lateral MAE difference between V96 and the solver was +0.0043 mm (95% interval −0.0766 to +0.0886). Relative to pretraining, it was −0.0391 mm (−0.0895 to +0.0087), with a return RMSE difference of +0.0054 (−0.0157 to +0.0246). These estimates resample whole layouts within family 5,000 times. The evidence does not establish an accuracy gain on V96 actions. The [audit](../lateral_lab/learn_audit.py) also scores the 202 late V46 actions offline, separately from the V96 distribution.

| V96 stage | Executed | Solver MAE | V96 MAE |
|---|---:|---:|---:|
| Push three | 97 | 2.2024 mm | 2.2634 mm |
| Push four | 58 | 1.5836 mm | 1.5459 mm |
| Push five | 37 | 1.4449 mm | 1.3664 mm |

The largest opportunity for correction is also the least accurate stage in this panel. The actions reaching each later stage are a subset, so comparisons across rows reflect both the model and the changing situations.

### Which commands changed?

Removing both lateral and return scores changed 12 queues, 11 first commands and two target bodies. Reverting just the two updates changed two commands, both on push three. Removing the direct branch gradient changed one. The remaining V96 terms still applied in all these comparisons.

| Primary decision | V96 index | Pretrained index | No-gradient index | V96 cost advantage over the pretrained choice |
|---|---:|---:|---:|---:|
| [Low 015](../reference/lateral/paired/low/full-015.json) | 5 | 1 | 5 | 0.00938 mm |
| [Low 020](../reference/lateral/paired/low/full-020.json) | 3 | 2 | 2 | 0.01672 mm |

Indices start at zero. Both V96 runs passed. The margins are tiny. In Low 020 the respective V96 lateral forecasts were 0.875 mm for plan 3 and 16.980 mm for plan 2. The executed third push left 2.556 mm. A different score on a recorded pool cannot determine the physical result of the other command.

## What happened when both commands ran?

The [restart audit](../lateral_lab/branch_policy.py) reconstructs each checkpoint's forecasts on the original image and checks the action against the [new physical execution](../reference/lateral/forks/results.json). The [results](../reference/lateral/branch_policy.json) keep the three comparisons separate. The disputed command changes once. Each arm then continues with V96 under fresh visual feedback. No restart outcome enters training, calibration or promotion.

### Different approach directions

Across the 12 pairs of directional and standard contacts, the V96 lateral MAE was 2.411 mm across all 24 measurements. The corresponding solver MAE was 2.543 mm. Ten pairs differed by more than 1 mm in actual lateral error. On these ten, both V96 and the solver identified the lower error in eight cases. The pretrained model and the update without branch gradients also scored eight. The apparent MAE advantage did not improve the count of correct orderings.

Only Low 011 had a return gap above 0.1. The standard push succeeded and the directional one missed. Each checkpoint preferred the higher-return action by its return prediction. One separated example cannot establish ranking accuracy. The 1 mm and 0.1 thresholds were fixed before these replays and apply only to the ordering counts.

### Different checkpoint choices

| Restored third push | Lateral error after push | Return from push three | Final goal error | Joint result |
|---|---:|---:|---:|---|
| [Low 015 · updated](../reference/lateral/forks/low/updated-015.json) | 8.030 mm | 0.97349 | 9.450 mm | Pass |
| [Low 015 · pretrained](../reference/lateral/forks/low/seed-015.json) | 7.895 mm | 0.97308 | 9.585 mm | Pass |
| [Low 020 · updated](../reference/lateral/forks/low/trained-020.json) | 2.603 mm | 1.08638 | 1.144 mm | Pass |
| [Low 020 · no direct branch gradient](../reference/lateral/forks/low/control-020.json) | 11.611 mm | 0.98657 | 3.884 mm | Pass |

In Low 020 the direct gradient changed the third command. Starting 22.192 mm off line, Franka finished 9.008 mm closer to the line immediately after that command than in the control continuation. It reached the goal with one fewer push. The control also succeeded and had slightly lower peak drift (14.878 vs 15.306 mm). This is a single selected disagreement. The improved lateral correction did not change the joint verdict.

## Reproduction

Use the archived historical trials through V92, Python and NumPy. The training command rebuilds every label, trains all three checkpoints and compares them with the stored files. Add `--publish` once to train in a checkout without the learning directory. The rehearsal command checks the training-pair objective. The last two commands verify the independent panel and restart forecasts. To generate their reports in a fresh checkout, add `--publish` once to each, after the paired captures and the physical restart audit respectively.

```sh
python -m unittest discover -s tests -p "test_lateral_train*.py"
python -m unittest discover -s tests -p "test_lateral_branch_policy.py"
python -m lateral_lab.train
python -m lateral_lab.learn_audit --rehearsal
python -m lateral_lab.learn_audit reference/lateral
python -m lateral_lab.branch_policy reference/lateral
```
