# V77 and V80 · Can the next stroke finish the job?

[Travel fit](../drive_lab/travel.py) · [Inverse search](../drive_lab/backward.py) · [Candidate screening](../drive_lab/search.py) · [MPC](../drive_lab/planner.py) · [Matched evaluation](DRIVE_RESULTS.md) · [Reproduction](DRIVE_REPRODUCE.md)

In [V76](STAGE_CONTROL.md#was-the-fifth-push-too-short), 49 placements still needed a fifth push. The observed geometry left a clear path to contact in all 49. Only 19 had a verified prediction inside the 10 mm goal. An arm can reach a surface and still lack the travel needed to place the object. V77 asks how far each feasible stroke can move the target along the goal direction. V80 uses that estimate to rank the previous move.

## Predict effective travel from a scanned shape

The [historical input](../reference/stage/world/windows.json) contains one entry per issued post-probe action. We recover the start of paddle contact by intersecting its swept rectangle with the target tiles. Subtracting the approach from the command length gives the nominal drive after contact. A case is usable when the modeled approach is at least 2 mm and nominal drive lies between 2 and 125 mm. This geometric filter uses only the initial scan and command. A geometric intersection does not prove a clean physical contact.

The training label is the displacement of the measured target center projected onto the stroke axis. A 14-coefficient model estimates the correction to nominal drive from drive length, lateral offset, estimated mass and friction, and the proximity of neighbors ahead of the sweep. Eight iterations of reweighted ridge regression limit the influence of residuals above 6 mm. The fit constrains predicted travel to the interval from zero to 1.3 times drive plus 4 mm.

| V56–V72 historical data | Usable commands | Nominal drive MAE | V77 MAE | V77 P95 error |
|---|---:|---:|---:|---:|
| Fit | 1,139 | 12.15 mm | 6.90 mm | 18.97 mm |
| Held-out layouts | 249 | 12.86 mm | 7.44 mm | 24.08 mm |

The [fit record](../reference/drive/travel/fit.json) identifies the source archive and checkpoint. Entire layouts stay together. A test perturbs every holdout label and checks that the coefficients stay identical. These errors describe one issued stroke. The maximum over unexecuted candidates has no observed ground truth in this dataset.

## Use the fitted law in both directions

**Generate strokes.** For each of seven headings and five lateral offsets, invert the predicted displacement with two residual updates. Test the resulting drive and two nearby alternatives against the scanned geometry. Up to 12 commands enter screening. This fast proposal stage uses the live friction estimate and a fixed nominal mass of 0.23 kg. The later verification and capacity calculation use the inferred mass.

**Work backward from the goal.** At decisions three and four, take the first predicted settled pose of each reviewed trajectory. Evaluate 140 possible successor strokes, combining the 35 contact choices with drives of 14, 32, 63 and 112 mm. Reject geometrically unavailable strokes. Project the predicted travel along the goal line to estimate the maximum forward displacement. For each valid direction, minimize distance to the goal along the segment from zero to its predicted reach. This interpolation accounts for cross-track error. An empty set leaves the full distance unresolved.

After push four, a projected miss above 10 mm indicates a predicted shortfall with one push left. After push three the score discounts the residual by 65% of one more projected reach. That extra allowance is a heuristic. The modeled limit depends on a finite set of commands, the scan and the fitted response. It cannot prove that a goal is unreachable.

**Rank a handoff.** A predicted finish within 9 mm gets an immediate bonus. A fourth-push neighbor move incurs a 17 mm cost unless its verified continuation predicts a finish within 9 mm and its estimated reach leaves at most 10 mm. The combined travel correction is bounded by ±30 mm in the objective. The [V78 model](DRIVE_WORLD.md) changes the predicted pose used in this calculation. [V79](DRIVE_LEARNING.md) contributes policy, value and success scores learned from completed trajectories.

## Risk and runtime

V80 measures paddle clearance on the axes of the world and the three scanned bodies. The initial screen removes starts with less than 6 mm of separating margin. If none survives, it retains the widest opening for verification. Later local refinements can also introduce smaller margins. The clearance screen is a first pass. It cannot guarantee absence of contact on descent.

For each reviewed plan, the additional penalty combines shortfall from 10 mm of start clearance, mean drift of the two worst first-step material hypotheses above 14 mm and predicted spread above 3 mm. The penalty is capped at 25 mm of cost. The inherited multi-hypothesis physics veto still excludes plans outside its drift limit. Replaying the actual trajectory at 240 Hz determines whether either neighbor crossed the 20 mm boundary.

| Adaptive search tier | Target slots with continuation | Final target slots | Final reviews |
|---|---:|---:|---:|
| Light | 16 | 27 | 4 |
| Normal | 18 | 30 | 4 |
| Deep | 20 | 36 | 5 |

The controller reserves separate slots for neighbors and samples diverse target approaches. The GPU screens a batch of strokes. A six-worker CPU contact solver checks the short list. Branches retain at most 11 continuations at depth two and six at later depths. The planner sends only the first stroke, with optional 7.5 or 15 Hz correction from RGB-D. The planner clock includes proposals, model evaluation, physics verification, selection and early stops. It excludes sensing, robot motion and model initialization. No call is discarded for running late.

## Two ways to check what changed

The [interactive viewer](https://lhappycureall.github.io/physical-ai-simulation-lab/#drive) keeps every reviewed candidate and physical veto fixed. For each intervention it recomputes the corrected poses and downstream costs where applicable. The recorded plan can change while its first command stays identical. The comparison counts exact first-command changes separately from switches of the intended body.

| Comparison | What is switched off or replaced |
|---|---|
| `noreach` | V77 travel cost. The physical ablation also removes inverse proposals. |
| `noworld` | The complete learned update on top of the frozen nominal guide, including V74 and V78. |
| `v74` | Restores V74 in place of V78, retaining the travel and learning terms. Fixed pool only. |
| `bare` | Removes both the V77 travel score and learned pose update. Retains other learned costs. Fixed pool only. |
| `nolearn` | The V79 budget, policy and success probability costs. |
| `norisk` | The V80 risk penalty. The physical ablation also removes the initial 6 mm filter. |

The separate [five-controller test](../reference/drive/scores/ablate.json) executes each of four removals and the full policy on 12 additional layouts. It includes changes to the candidate pool, future observations and subsequent actions. The [20 paired restarts](../reference/drive/branches/returns.json) instead use V76 failures for training. They cannot measure V80 generalization.

## What changed on the 108 unseen layouts?

The [executed-stroke audit](../reference/drive/travel_eval.json) takes the live pre-stroke observation and inferred properties. It compares the prediction with the measured center at the next settled physics tick. Of 234 target-directed strokes after probing, 232 passed the same approach and drive filters as the historical fit.

| V80 strokes | Included | Nominal MAE | V77 MAE | V77 bias | V77 P95 absolute error |
|---|---:|---:|---:|---:|---:|
| All target pushes after probing | 232/234 | 13.81 mm | 8.00 mm | +2.01 mm | 24.20 mm |
| Fifth pushes on the target | 26/28 | 10.58 mm | 5.32 mm | +2.71 mm | 16.04 mm |

Positive bias means the fitted predictor still overestimates travel. Across the two controllers, different layouts needed a fifth push. The following counts describe the residual workload of each policy. The two rows are not a paired effect estimate.

| Policy | Still pending after four | Recovered | Short | Crossed drift limit | No issued fifth stroke |
|---|---:|---:|---:|---:|---:|
| V46 | 30 | 5 | 22 | 2 | 1 |
| V80 | 40 | 13 | 13 | 2 | 12 |

A short result means the target was more than 10 mm behind the goal on the direction from its fourth settled position. The V80 controller found no verified stroke in 11 searches and skipped one search. When a feasible candidate forecast a hit, 12 of 13 pending layouts recovered. In the remaining 27 layouts, only one recovered. Earlier action selection needs to leave a feasible finishing stroke.

Of 3,618 inverse proposals, 27 matched the first command of a reviewed plan, 18 passed verification and 11 matched the issued stroke. Other generators can propose the same command. Disabling only the travel score on the fixed pool changed 26 of 281 commands, including 13 changes of body. This isolates the influence of the score from the direct use of an inverse proposal.

### Why a new heading may leave the command unchanged

V78 adjusts yaw while retaining V74 translation. The direct world cost compares XY errors. Heading can still affect the geometric tests downstream. For each of 247 decisions with at least two distinct feasible first commands, [the margin audit](../drive_lab/margins.py) takes the cheapest continuation per command. The median gap to the nearest rival was 7.69 mm of cost. Replacing V78 with V74 never moved that gap by more than 0.000001 mm. Across all 281 commands it changed no first action. Removing the complete learned pose update did change 20 commands.

The [risk term](../drive_lab/planner.py) changed 17 commands at fixed candidates. Even after screening there was a descent contact in [West 018](../reference/drive/paired/west/full-018.json) on push four, with a predicted 6.58 mm of clearance. There was also a 4,036.06 ms third decision in [West 009](../reference/drive/paired/west/full-009.json). We retain the outlier in all latency summaries. The traces do not isolate its cause.

## Physical range test

In a [separate diagnostic](../drive_lab/sweep.py), we restore the first three qualifying states after push three in each V80 family. Each requires a fourth-step property estimate, a visible error over 10 mm and at least four screened rays spanning at least two drive lengths. We use the archived decision frame, with no labels from the fourth or fifth action. We designed this check after seeing some paired runs. It does not change the frozen policy or its evaluation.

For each state, we compare the V77 maximum over up to 140 feasible rays with a simple drive projection on the same set. We execute both maximizers, counting a duplicate once. To reach four commands, we fill the remaining places with the highest predicted progress at other drive lengths, then the highest unused predictions. The order rotates across states. Each restart sets all three body poses and velocities, restores joint positions and estimates joint velocities from the previous two samples. Each stroke runs open-loop. The [archive](../reference/drive/sweep/) stores the schedule, property readbacks, restored sensor frame, arm trajectory, paddle and inter-body impulses, and final RGB-D measurement.

The response is true target displacement projected onto the original observed goal direction. Overshoot counts as forward progress. A drift breach counts even if it occurred before the restart. We compare each method with the largest displacement measured among the four trials. This gives a lower bound on the true achievable maximum. The sampled actions are chosen partly by V77 and include its strongest prediction. The diagnostic cannot establish the global maximum or the safety of a range-maximizing policy.

**The learned model predicted the distance more accurately, but its longest stroke usually broke the drift limit.** Across 12 starts, mean absolute error against the largest displacement in each panel fell from 17.66 mm with nominal drive to 7.24 mm with V77. The two methods chose different commands in four states. Both chose the farthest recorded command six times. Their chosen strokes fell an average of 3.83 and 2.78 mm short of the best recorded advance, respectively.

In [48 open-loop strokes](../reference/drive/sweep/results.json), 38 breached the 20 mm drift limit. Both maximizers breached on 11 of 12 starts. Only one panel's largest measured advance stayed within bounds. Six panels lacked a single compliant action. West 003 includes a state where the controller had declined to issue a fourth push. These are forced geometric probes in simulation, separate from the risk-screened MPC runs.

| Restart | Nominal maximum | Learned maximum | Best measured | Best within 20 mm drift |
|---|---:|---:|---:|---:|
| Low 000 | 60.25 | 46.92 | 45.73 | 3.70 |
| Low 001 | 112.00 | 84.25 | 61.86 | 9.57 |
| Low 002 | 112.00 | 101.37 | 101.94 | 101.94 |
| High 001 | 112.00 | 95.38 | 108.88 | — |
| High 004 | 112.00 | 89.48 | 86.69 | — |
| High 005 | 63.00 | 53.99 | 57.50 | — |
| West 000 | 63.00 | 52.11 | 53.35 | — |
| West 001 | 63.00 | 54.89 | 46.70 | 12.46 |
| West 003 | 107.11 | 96.53 | 88.60 | — |
| East 000 | 63.00 | 53.39 | 55.11 | 7.88 |
| East 003 | 63.00 | 54.66 | 32.14 | — |
| East 005 | 107.11 | 88.46 | 87.08 | 9.46 |

All distances are in millimeters. A dash means every tested stroke exceeded the drift limit. Low 000 illustrates the trade-off. The most effective stroke moved the target 45.73 mm along the desired direction but moved a neighbor 51.04 mm. The best compliant stroke advanced only 3.70 mm.

In the paired study, the fourth-push model still judged 39 of 40 pending goals reachable. Only 13 recovered. A useful next prediction is the greatest goal-directed progress among actions that also respect the drift constraint over the entire trajectory.
