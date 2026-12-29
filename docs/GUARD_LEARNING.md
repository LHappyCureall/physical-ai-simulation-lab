# V121–122 · How much space can Franka spend on the next push?

[Physical results](GUARD_RESULTS.md) · [Training record](../reference/guard/learning/training.json) · [Restored starts](../reference/guard/checkpoints/audit.json) · [Independent audit](../reference/guard/early.json)

In [V120](FINALE_RESULTS.md), 10 of the 15 layouts with excessive neighbor motion had already crossed the 20 mm limit before the fourth push. V121 estimates the exposure of each candidate for pushes two and three. V122 learns a bounded adjustment to the action cost from physically executed alternatives at a shared object state.

## What the controller can see

Each [candidate](../guard_lab/early.py) uses observed RGB-D poses at reset and before the current push, the goal, inferred friction and the remaining action budget. The controller supplies the proposed paddle stroke, the nominal first endpoint and the first-stroke peak drift under each material hypothesis. Features include the nearest neighbor to the likely target sweep, lever arm, goal clearance and disagreement across material hypotheses. The input excludes the executed continuation. Every physically verified candidate receives a score before the command is sent.

| Output | Label |
|---|---|
| Breach | Either neighbor moved more than 20 mm from its original center **during this stroke** |
| Peak | Largest horizontal displacement from reset across both neighbors and all 240 Hz ticks of the stroke |
| Return | Discounted reward from this command until the end of the episode |

The stroke includes approach, push, lift and settling. The [reward function](../budget_lab/train.py) adds progress toward the goal, subtracts an action cost and gives a terminal reward for the joint placement and drift test. Discount is 0.94 per push. A breach at any earlier moment counts against the terminal outcome even if both objects subsequently return. An early stroke can stay safe yet receive low return if a later push fails.

## V121 · Fit the critic and check retention

The [data loader](../guard_lab/early_data.py) verifies the hashes of 3,456 earlier episodes from V60 through V120. They supply 6,373 executed second and third pushes before branch replacement. Within every family and historical version, both arms of layout indices 0–21 enter fitting, 22–23 provide retention and calibration data, and 24–26 remain withheld for diagnostics. These are historical checks. Only the fresh V124 layouts assess independent transfer.

The [trainer](../guard_lab/early_train.py) initializes a 32-unit tanh critic on V60–V92 and adds three waves of experience. The first wave adds V96–V104, the next V108–V112 and the last V116–V120 plus physical interventions. Cross-entropy trains the breach estimate. The peak head learns a residual over the largest first-stroke prediction among the material hypotheses. The peak and reward losses bound the gradient of large errors.

In each new wave, 24 of 96 examples come from recent trials, 60 from the past and 12 from earlier breaches. Inverse sampling weights compensate for the additional breach draws. The retention check measures both earlier and combined retention layouts. A candidate may increase the Brier score by at most 0.004, mean absolute peak error by 0.20 mm and return RMSE by 0.020. Failed updates try fractions of 1/2, 1/4 and 1/8, then restore the previous weights. The final calibration uses monotone affine corrections in breach log odds, peak and return, subject to the same check.

## V122 · Learn from physical alternatives

The [schedule](../guard_lab/branches.py) selects one action per training layout from the previous V120 full arm, favoring actual breaches and failed placements. The alternative must have passed the same physical verifier and differ by at least 4 mm in one start or end coordinate. This biases training toward difficult decisions. The test schedule stays separate.

For each selected layout, [two physical restarts](../guard_lab/checkpoint.py) restore all three objects' positions, orientations and velocities from the same recorded tick. Franka starts parked, with fresh camera and contact caches. One execution repeats the originally selected command and the other uses its alternative. Both continue under V120 after that intervention. The historical observation defines their common decision input. The physical suffix joins the original prefix for terminal reward accounting. The two new labels replace the single historical label at that decision. An alternative’s forecast or outcome never substitutes for a missing measurement.

The policy residual takes the form $a=\tanh((x-\bar x)^\top w)$, centered on the mean fitting features. The planner adds the following millimeter cost to each verified candidate, clipped to [−16, 16].

```text
32 × (breach probability − 0.10) + 0.5 × max(0, peak in mm − 14)
    − 7 × predicted return − 6 × a
```

A lower cost favors a command. A breach estimate of at least 0.20 or a peak estimate of at least 17 mm raises a warning. On the selected action this warning requests faster feedback with [additional braking](../guard_lab/servo.py) when successive observations indicate outward movement. Hard feasibility still uses the underlying solver.

Training holds the critic fixed. A softmax over the negatives of the two bounded cost adjustments, divided by 4 mm, defines a two-action distribution. Each gradient step maximizes its exact expected **measured** discounted return, with quadratic regularization. The paired gradient includes clipping and the saturation of the tanh. Equal measured returns give zero reward gradient. The full planner also considers the other MPC costs and additional candidates, so this paired training objective can improve without changing the final command.

Three shuffled groups arrive in sequence. Each round trains on all arrived pairs, with one extra replay of each pair whose absolute return gap exceeds 0.10. The mean absolute residual on historical retention commands may not exceed 2.5 mm. Expected return on previously seen pairs may fall by at most 0.01 per update. The policy tries smaller steps before restoring the previous residual. These guardrails cannot certify the effect of unexecuted commands.

## What would have changed?

The [audit](../guard_lab/early_audit.py) separately reconstructs per-stroke labels and executed returns. It keeps the visited candidate list, material feasibility and downstream costs fixed while repricing the full controller in two ways.

- Remove the entire early contact fee.
- Remove only the policy residual. This uses a [control checkpoint](../reference/guard/learning/control.npz) with identical critic and calibration parameters.

The physical ablations also allow later observations and actions to change. The hypothetical ranking check isolates a single decision, with no outcome assigned to unexecuted alternatives. On V120 trajectories, all new model predictions are retrospective.

For an additional comparison, both controllers must have issued the same-numbered push on a fresh paired layout. Pre-action object poses must agree within 2 mm and 5° across all three objects. Distinct commands differ by at least 4 mm in a start or end coordinate. Ordering is checked where the absolute return gap exceeds 0.10. These near matches can differ in contact histories and future policies. Treat the comparison as descriptive.

## Measured training outcomes

The 40 matched starts included 24 second-push decisions and 16 third-push decisions. 5 pairs differed in immediate breach status. The return gap exceeded 0.10 on 21 pairs. Before policy training, the lower-cost action had higher measured return on 11 of those pairs. After training it did so on 15.

| Choice on the measured pairs | Mean discounted return |
|---|---:|
| Original command on every pair | -0.008 |
| Greedy critic only | -0.006 |
| Greedy critic with residual | 0.134 |
| Expected return under the critic distribution | 0.006 |
| Expected return after residual training | 0.039 |
| Better measured action in hindsight | 0.243 |

These pairs trained the policy. Expected and greedy returns use the early cost term alone. The accepted fractions of the three critic updates were 1, 1, 1. The calibration fraction was 1. The three policy updates used fractions 0.5, 1, 1. Zero denotes restoration of the previous weights.

There were 5236 fitted and 468 retention examples after branch replacement. On the remaining historical decisions, the warning column counts detected breaches and all alerts.

| Historical diagnostic | Actions | Breaches | Detected / alerts | Brier | Peak MAE, mm | Return MAE |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained | 709 | 52 | 15 / 84 | 0.06491 | 3.040 | 0.583 |
| Updated and calibrated | 709 | 52 | 13 / 59 | 0.06500 | 3.023 | 0.578 |

## Independent outcomes on 108 fresh layouts

Among **201 issued V124 early actions**, removing the whole early adjustment changed 20 winning commands on the fixed pools. Removing only the residual changed 8. These interventions address rankings. A different winner does not imply a better physical outcome.

| Issued decisions | Actions | Breaches | Detected / alerts | Mean breach forecast | Brier | Raw MAE, mm | Learned MAE, mm | Return MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V120 replay | 201 | 14 | 2 / 21 | 0.0594 | 0.06274 | 2.991 | 3.020 | 0.519 |
| V124 second | 108 | 9 | 1 / 7 | 0.0636 | 0.06800 | 3.230 | 3.560 | 0.618 |
| V124 third | 93 | 4 | 0 / 9 | 0.0478 | 0.04072 | 2.400 | 2.361 | 0.469 |
| V124 combined | 201 | 13 | 1 / 16 | 0.0563 | 0.05538 | 2.846 | 3.005 | 0.549 |

The warning caught **1 of 13** early breaches. On [High 010](../reference/guard/paired/high/full-010.json), the risk estimate was 26.25% and the predicted peak was 15.08 mm. The warning fired, yet the measured peak reached 26.29 mm. The other 12 breaches fell among 62 commands with estimated probabilities from 5% up to 20%. All 129 commands below 5% stayed within the limit. This concentration suggests a calibration issue. Lowering the threshold would trigger many more interventions and needs a fresh test.

The raw reference uses the maximum first-stroke peak across the five material hypotheses. Both peak errors compare against the same measured displacements for each row. The two policies can visit different states and stop at different times. Counts cover only pushes two and three.

| Decision | Issued | Multiple feasible actions | Changed without early fee | Changed without residual | Queue changed without residual | Mean absolute fee shift, mm |
|---|---:|---:|---:|---:|---:|---:|
| V124 second | 108 | 99 | 5 | 4 | 4 | 2.030 |
| V124 third | 93 | 89 | 15 | 4 | 4 | 2.359 |
| V124 combined | 201 | 188 | 20 | 8 | 8 | 2.182 |

A different continuation can change a queue without changing the command sent to Franka. The last column averages the absolute contribution of the residual after clipping, first across feasible queues in each decision and then across decisions.

The residual changed the selected command on eight layouts. V124 alone passed [East 008](../reference/guard/paired/east/full-008.json) and [East 017](../reference/guard/paired/east/full-017.json). V120 alone passed [Low 002](../reference/guard/paired/low/full-002.json) and [East 015](../reference/guard/paired/east/full-015.json). Both controllers passed three other layouts and both failed one. These controllers can diverge before the altered decision. The outcomes cannot isolate an effect of the residual.

Both arms reached the same-numbered push on 198 occasions. 152 met the pose limits, 53 of those had distinct commands, and 24 also had a return gap above 0.10. The critic alone ordered 9 of these contrasts correctly. The combined fee ordered 10 correctly. See [the physical ablations](GUARD_RESULTS.md) to compare complete controllers.

## Reproduce

Use the repository Python environment with NumPy and PyTorch available. These commands read the archived physical records, retrain on CPU and compare against the published checkpoints and reports. Run from the repository root.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_guard_early*.py'
python -B -m guard_lab.checkpoint
python -B -m guard_lab.early_train
python -B -m guard_lab.early_audit
```

See [the controller protocol](GUARD_CONTROL.md) for Isaac Sim capture. The complete training command needs the historical archives and matched checkpoint files. The compact offline review covers independent physical outcomes.
