# V65–V68 · Can push four set up the finish?

[Study](FORK_RESULTS.md) · [Walk through a branch](https://lhappycureall.github.io/physical-ai-simulation-lab/#fork) · [Physics replay](FORK_BRANCH.md) · [Rotation](FORK_ROTATION.md) · [Return learning](FORK_LEARNING.md) · [Reproduction](FORK_REPRODUCE.md)

## Follow a decision

The [V64 crossover](CLEARANCE_CONTROL.md) gave both planners each of 70 recorded four-push histories. They agreed in 69 cases on whether any candidate could reach the 10 mm disk. A neighbor blocking the route can consume the remaining drift allowance before the final action. This motivated changing the search one decision earlier.

| When | Decision | What survives to the next step |
|---|---|---|
| First stroke | Check the [paddle clearance](CLEARANCE_PROBE.md) from the RGB-D registration. Try another run-up if the 8 mm guard fails. | Measured motion and hand impulse |
| Pushes two and three | Search for a direct push, a detour or a neighbor move with a coarse contact model and five material hypotheses at review. | Estimated material parameters, prior moves and an optional continuation |
| Push four | Compare a direct finish with several first contacts followed by predicted fifth pushes. | A single executed command and an optional proposal for the last step |
| Push five | Observe the actual settled poses, check the stored continuation again and search a compressed contact library. | Final measured target error and maximum drift over all physics ticks |

Each search starts from RGB-D observations and previous commands. The controller receives an estimated footprint for each object from a calibrated scan. It has access to its own contact impulses. Simulator pose readback supplies evaluation labels and recorded-state replays. Training and testing share the same tabletop, robot and construction method. The target shape, friction and lane can change together across families.

## Fourth-push search

The [physical intervention study](FORK_BRANCH.md) restored 13 failed V64 episodes. A different verified fourth push produced six smaller final errors, yet zero new passes. Both continuations were executed in Isaac Sim. The much larger online search below uses forecasts and executes just one first action.

1. The [coarse search](../fork_lab/search.py) checks the first-push candidates against drift and ranks plausible staging poses by cost, approach clearance, remaining distance and neighbor motion. An intermediate distance near 26 mm provides one useful option. A direct finish still competes.
2. The [angular residual](FORK_ROTATION.md) adjusts predicted target yaw before generating follow-ups. Up to nine diverse first actions and one obstacle move are considered. At each predicted end pose, five approach angles times five lateral offsets give 25 possible fifth contacts. Geometry checks filter these. The controller expands at most seven parents with up to five child commands each.
3. The implicit rigid-body verifier runs the shortlisted plans under five material hypotheses. At most three one-stroke and four two-stroke finalists receive this review. The physical veto remains active. A predicted neighbor excursion over 20 mm prevents that plan from winning.
4. The [controller](../fork_lab/planner.py) prices an unfinished fourth push using the number of open approach rays, drift beyond a 12 mm reserve, the terminal miss and the mass of hypotheses that predict a joint hit. A missing continuation costs up to 4 mm in the objective. The cost fades to zero as the predicted fourth-push error drops below 8 mm. The number of open rays measures geometric access. It alone cannot establish a hit.
5. Franka executes only the first command. It observes the resulting pose again before push five. The final search subsamples at most 36 initial commands before the local refinement pass and verifies at most four finalists. A stored continuation can contribute to this set only if it still passes geometric screening.

The fourth-push correction changes which fifth commands are proposed. The contact solver still advances its own physical prefix. The learned yaw correction is applied to its reported paths, without overwriting solver state. The five hypothesis trajectories, registered camera feedback and measured execution therefore have different roles.

## What the two late searches changed

In the matched evaluation V68 finished within 100 ms on all 49 fifth searches. The slowest took 85.04 ms. The fourth search became the bottleneck. Its p95 rose from 99.34 ms to 125.54 ms, accounting for all 28 V68 searches at or above 100 ms. Across all 323 V68 searches the p95 was 109.39 ms. These are on-host planning costs, excluding sensing, opening probes and robot motion.

V68 passed 38 layouts by push four and 63 by the finish. V46 went from 47 to 60. This is partly a change in which layouts reach the last step. On the 28 layouts that both policies still needed to rescue, V68 recovered ten and V46 recovered nine. Among 47 pending V68 cases, the controller rescued 23 of 27 with a predicted hit and two of 20 without one. The full fifth-search timing count includes one trial already within tolerance by ground truth and one with an earlier transient breach. Two of the pending searches stopped without an admissible choice. That gives 49 searches and 47 actual fifth pushes.

### Replanning from the same measured history

The [late search comparison](../reference/fork/alternatives.json) takes every V68 fourth and fifth search. It rebuilds each candidate set from the observed poses, hand impulses, previous commands, geometry and material history. We first require agreement with the saved full plan. We then repeat the fourth search with `nofork`, or run the fifth search with the entire frozen V64 planner. Only the logged V68 commands were executed on these particular histories. This comparison measures forecast availability, without rerunning physics or replacing measured latencies.

| Decision | Comparator | Searches | Proposals, comparator → V68 | Feasible finalists | States with a predicted hit | Changed commands |
|---|---|---:|---:|---:|---:|---:|
| Push 4 | V68 without new branching | 73 | 4,422 → 5,112 | 280 → 364 | 36 → 36 | 25 |
| Push 5 | V64 | 49 | 4,935 → 3,014 | 299 → 162 | 28 → 28 | 28 |

The fourth search gained four states with a predicted hit and lost four others. With candidates held fixed, removing just the staging charge changed 10 of 71 selected fourth commands. On push five, both planners forecast a hit in the exact same 28 states. The compressed search reduced proposal count by 38.9% on these histories. The two complete planners also differ in learned weights, so this exercise cannot isolate the effect of shortening the list.

See [West 005](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=action#fork), where the final push succeeded despite the absence of a predicted hit, and [High 002](https://lhappycureall.github.io/physical-ai-simulation-lab/?film=regression#fork), where V68 fell short. Each film replays recorded body and joint states. The [independent camera audit](../reference/fork/scores/replay.json) checks what the controller saw and chose.

## How to interpret the controls

| Intervention | Removed | Kept |
|---|---|---|
| `nofork` | New fourth-push expansion and staging charge | Earlier joint two-push search, new return model, rotation and final shortlist |
| `norotation` | V66 angular correction in branch creation and forecasts | Earlier pose correction, all learned scores and physical checks |
| `nolearn` | Budget cost including the hand-coded obstacle surcharge, actor cost and centered reachability score | Other historical controllers and the V68 branch charge |
| `noadapt` | Two V67 exploration updates | Same network architecture and seed trained on historical decisions |
| `full` | None | All challenger components |

All five modes were executed on the same 12 additional layouts. Small counts limit causal attribution. The [policy audit](FORK_LEARNING.md) instead holds the observed candidate set fixed. The [same-history check](../fork_lab/alternatives.py) regenerates the candidate set. It reconstructs the logged full command before recording an alternative.

## Qualification precedes testing

The [gate](../fork_lab/promotion.py) uses a separate 12-pair schedule. Its evidence threshold adapts to how often the two controllers disagree. For challenger-only wins **w** and baseline-only wins **l**, a uniform prior on the probability of winning a discordant pair gives a Beta(w+1, l+1) posterior. The probability of exceeding one half must be at least 0.80. The rule also requires at least 8/12 joint passes, no additional breaches, 12 executed probes with no early contacts and a fifth-search p95 below 100 ms with at least three observations. These are engineering choices, independent of the test results.

| Qualification | Joint passes | Early contact | Breaches | Fifth searches | Fifth p95 |
|---|---:|---:|---:|---:|---:|
| V46 | 7/12 | 3 | 1 | 4 | 112.02 ms |
| V68 | 8/12 | 0 | 1 | 4 | 65.12 ms |

The challenger gained two layouts and lost one. Its probability was 0.6875, below the required 0.80. **V46 remained the active policy.** The [record](../reference/fork/qualify/promotion.json) binds the decision to the controller code, models and qualification manifests. The launcher falls back to V46 if the saved selection is missing or inconsistent. The formal experiment still executes both arms for every test layout. No test outcome enters the gate.
