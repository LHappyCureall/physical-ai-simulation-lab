# V60 · Where the last push fails

[Paired results](BUDGET_RESULTS.md) · [Controller](../budget_lab/planner.py) · [Candidate generator](../budget_lab/search.py) · [Decision audit](../reference/budget/influence.json) · [Finish audit](../reference/budget/finish.json) · [Step through a layout](https://lhappycureall.github.io/physical-ai-simulation-lab/#budget)

**Both controllers passed 51 of the 108 layouts by push four. V60 rescued 11 more, V46 rescued 16.** The larger problem on V60's last push was finding a command that the model expected to finish inside both limits. Changing the ranking alone has little room to help when every retained command already predicts a miss.

## What changed in MPC

The first stroke probes the target. After each stroke Franka updates its state from RGB-D and its physical estimates from past actions and hand impulses. Each cycle executes only the first command of the chosen queue. A geometrically sampled shortlist limits search to three forecast levels even when four actions remain. The planner retains five material hypotheses in the contact check and rejects candidates that exceed its forecast constraints. A forecast can miss a real breach.

The controller keeps the V56 pose and onset corrections at 70% and 45% of their former cost weights. The [return model](BUDGET_LEARNING.md) supplies two additional scores. The action value and policy logit are centered on the current feasible pool. The controller clips their deviations at ±0.7 and ±3. A unit of value reduces cost by 6 mm on pushes two and three, then 14 mm on pushes four and five. The corresponding logit weights are 0.65 and 1.15 mm. These equivalent cost units encode a planning preference.

* **Two strokes left.** Work backward from the goal using the V56 terminal planner. Charge 15 mm to move a neighbor. Reduce this to 3 mm if a verified two-command forecast ends within 10 mm and the predicted hit mass is at least 0.5. Penalize a large miss after the first command and a short final projection.
* **Last stroke.** Propose up to 20 additional target pushes across five headings and four contact offsets. Each tests a few extra millimeters of drive before verification. Penalize predicted longitudinal shortfall above 6 mm, radial error above 8 mm and forecast dispersion. This changes the candidate set and ranking. The arm still replans from its own observations and receives visual feedback in contact.

## What the learned outputs changed

The [fixed-pool audit](../budget_lab/influence.py) reconstructs the two neural outputs from saved pre-action observations, checks the opportunity charge and verifies the selected command. It then removes one or more terms and chooses again from the same feasible finalists. A different second command with the same first command counts as unchanged. The counts overlap.

| Change at scoring time | Push 2 | Push 3 | Push 4 | Push 5 | Total |
|---|---:|---:|---:|---:|---:|
| Executed decisions after probing | 106 | 96 | 57 | 35 | 294 |
| Remove learned value only | 1 | 1 | 11 | 6 | 19 |
| Remove policy logit only | 0 | 0 | 3 | 3 | 6 |
| Remove both learned outputs | 1 | 4 | 14 | 6 | 25 |
| Remove the neighbor charge only | 0 | 0 | 1 | 0 | 1 |
| Remove learned value and neighbor charge | 1 | 1 | 13 | 6 | 21 |
| Remove shortfall cost | 0 | 0 | 2 | 7 | 9 |
| Restore the pre-exploration network | 2 | 2 | 13 | 4 | 21 |

The two learned outputs together changed 20 of the 92 fourth and fifth commands. Updating the network across the two rounds changed 21 of the 294 post-probe commands. These are local choices. Future observations and rewards under the alternative commands are unknown. The separate [physical ablations](BUDGET_RESULTS.md) include subsequent replanning.

## What happened when the arm moved a neighbor

Each controller executed 57 fourth pushes. V46 chose a neighbor four times and finished successfully once. V60 chose a neighbor twice and finished successfully once. Only 17 V60 fourth-push pools had feasible options on both the target and a neighbor. Removing just the explicit charge changes one command, on High 005. Differences in state, proposals, pruning and other scores all matter.

* [Low 022](../reference/budget/paired/low/full-022.json) offered only one distinct feasible first command, a neighbor move. It reduced the target error from 21.41 to 18.91 mm. The last stroke finished at 18.57 mm. A larger charge cannot produce a missing target command.
* [East 016](../reference/budget/paired/east/full-016.json) left the target error unchanged at 19.04 mm on push four. The fifth push reached 5.42 mm and held peak drift to 15.46 mm. A neighbor move with no immediate target progress can still precede a successful finish.
* [High 007](../reference/budget/paired/high/full-007.json) switched from a neighbor to the target relative to the initial ranking. Removing the charge alone or the learned value alone preserves that decision. Removing both changes it. The fifth push registered zero hand impulse. Error remained 12.77 mm. V46 passed on its own trajectory.

## Which fifth pushes could be rescued?

The [finish audit](../budget_lab/finish.py) checks the predicted final center of each physically feasible finalist against the 10 mm goal. For each executed fifth stroke it assigns exactly one row below, in order. Peak drift is measured over the entire trial at 240 Hz.

| Recorded outcome | V46 | V60 |
|---|---:|---:|
| Joint pass | 16 | 11 |
| Neighbor breached the 20 mm limit | 6 | 1 |
| No feasible finalist predicted a hit | 15 | 20 |
| A feasible finalist predicted a hit but the chosen one did not | 0 | 0 |
| Selected forecast predicted a hit and execution missed | 4 | 3 |
| **Fifth strokes executed** | **41** | **35** |

A missing predicted hit refers to the retained finalists only. A discarded candidate or a new contact direction might work. Even a predicted miss can succeed. The heavy pruning that saves time could also remove useful actions. The two policies reached different states by push four, so the conditional counts cannot establish that one ranking rule is superior.

**Longitudinal underpush** measures the signed distance still to go along the original target-to-goal axis. A shortfall above 10 mm occurred on 31 V60 layouts and 22 V46 layouts. Of the 31 V60 cases, 18 stopped before a fifth stroke. Of the remaining 13, one breached a neighbor limit and all 12 others lacked a feasible predicted hit. The East group contributed seven of the nine additional shortfalls. It changed geometry, friction and lane angle together. The [shared probe audit](BUDGET_PROBE.md) also records early contact on other shapes.

The next experiment should reserve some search capacity for a different contact side when all finalist forecasts miss. Check approach clearance on the first probe, then test the new proposal rule on fresh paired layouts under the same deadline. The published V60 measurements remain frozen.
