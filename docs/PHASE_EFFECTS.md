# V140 · Did the learned prices change Franka's decisions?

[Controller](PHASE_CONTROL.md) · [Paired results](PHASE_RESULTS.md) · [Audit code](../phase_lab/contact_audit.py) · [All 108 layouts](../reference/phase/effects.json)

The planner reviewed 986 feasible queues in 274 decisions. Removing the next-stroke risk price changed the initial contact in nine decisions. Removing the learned return and cost adjustment changed it in 23. The largest remaining weakness was identifying **which actions would exceed the drift limit**. All ten strokes that moved a neighbor more than 20 mm had predicted peaks below 20 mm.

## Which contacts changed?

The audit recomputes [stroke forecasts](PHASE_CONTACT.md), [calibrated risk](PHASE_RISK.md) and [policy estimates](PHASE_POLICY.md) from the recorded observations. It then removes one or both terms on the same set of verified queues. All unrelated vetoes stay in force. The probability veto never fired on this panel.

| Removed from the logged menu | Changed contacts | Distinct layouts | Original proposal reached execution |
|---|---:|---:|---:|
| Risk price and its veto | 9 | 9 | 8 |
| Return and cost adjustment | 23 | 19 | 22 |
| Both | 27 | 22 | 25 |

Every changed contact moved the start or endpoint of the first command by more than 1 mm. The last column counts cases where the original V140 contact survived the subsequent RGB-D approach check. A changed ranking tells us which command the planner preferred. It cannot tell us where the objects would have gone after a different action. The separate [physical controls](../reference/phase/ablate/) rerun the policies from a shared first push.

* In [Low 000](../reference/phase/low-pair.mp4), removing risk alone changes the third contact by 20.25 mm. Removing both terms gives the original choice. The two terms can offset one another.
* In [West 000](../reference/phase/west-pair.mp4), removing the return adjustment changes the second and third contacts by 14.67 and 9.92 mm respectively. The third comparison uses the measured state reached by the original second contact.

## Could the model identify a breach?

After the shared probes, 271 actions reached physical execution. The robot exceeded the neighbor limit during ten of them. The sum of the calibrated probabilities was 13.40. The remaining three reviews without a dispatched action contribute to menu comparisons only.

| Probability model | Mean risk | Brier score | Negative log likelihood | AUC |
|---|---:|---:|---:|---:|
| Weighted neural classifier | 7.71% | 0.05531 | 0.18730 | 0.806 |
| Combined and calibrated | 4.94% | 0.03455 | 0.14209 | 0.813 |
| Constant historical calibration rate | 4.49% | 0.03560 | 0.15876 | 0.500 |

The 95% bootstrap interval for the difference in Brier score between calibrated and raw predictions was **[−0.03445, −0.00805]**. The corresponding interval against the constant model was **[−0.00368, +0.00114]**. Calibration clearly improved on the raw probabilities here. The small advantage over the historical event rate remains uncertain.

A forecast of at least 5% covered nine of ten breaches and 77 other actions. A forecast of at least 10% covered only three breaches in 31 actions. These are retrospective counts on the commands that ran. A different threshold would also change the selected actions and future states.

## When did the ten violations begin?

Nine began in the last third of the forward push. In [Low 017](../reference/phase/paired/low/full-017.npz) drift reached 15.61 mm during the push, then rose to 22.89 mm as Franka lifted. Five breaches occurred on the second push. Each linked decision log records the forecast before movement.

| Layout | Stroke | First crossing | Calibrated risk | Predicted peak, mm | Measured peak, mm |
|---|---:|---|---:|---:|---:|
| [Low 017](../reference/phase/paired/low/full-017.json) | 2 | Lift | 17.7% | 15.30 | 22.89 |
| [Low 026](../reference/phase/paired/low/full-026.json) | 4 | Late push | 11.0% | 14.00 | 27.96 |
| [High 020](../reference/phase/paired/high/full-020.json) | 4 | Late push | 3.4% | 14.92 | 20.56 |
| [High 026](../reference/phase/paired/high/full-026.json) | 2 | Late push | 5.8% | 9.43 | 23.45 |
| [West 002](../reference/phase/paired/west/full-002.json) | 2 | Late push | 10.5% | 11.70 | 36.96 |
| [West 010](../reference/phase/paired/west/full-010.json) | 2 | Late push | 9.6% | 10.12 | 25.30 |
| [West 011](../reference/phase/paired/west/full-011.json) | 3 | Late push | 5.5% | 14.48 | 27.09 |
| [West 026](../reference/phase/paired/west/full-026.json) | 5 | Late push | 5.1% | 19.84 | 21.34 |
| [East 016](../reference/phase/paired/east/full-016.json) | 3 | Late push | 9.8% | 12.75 | 28.55 |
| [East 019](../reference/phase/paired/east/full-019.json) | 2 | Late push | 8.6% | 6.26 | 29.36 |

## Motion and peak errors

The audit compares both the V137 model and its [nominal guide](PHASE_CONTACT.md) against the same executed actions. XY forecasts start from registered camera positions. The ground truth uses simulated centers, so the errors include initial registration error.

| Mean center error, mm | First third | Second third | Push end | Lift end | Settled |
|---|---:|---:|---:|---:|---:|
| Target, nominal | 4.30 | 5.64 | 4.24 | 4.05 | 4.05 |
| Target, V137 | 0.84 | 3.73 | 3.82 | 4.04 | 4.02 |
| Neighbors, nominal | 0.31 | 1.47 | 1.67 | 1.76 | 1.76 |
| Neighbors, V137 | 0.18 | 0.85 | 1.72 | 1.84 | 1.85 |

The largest target improvement occurred early in the push. At settling the target gain had narrowed to 0.03 mm, and neighbor error had increased by 0.09 mm. Mean absolute peak error increased from 2.37 to 2.50 mm, with a 95% interval of [−0.10, +0.36] mm for the change. On the ten breaches it fell from 15.19 to 13.47 mm. Three actions exceeded 20 mm in prediction. All three stayed inside the limit in execution.

The phase-specific mean absolute errors were 0.06 mm on approach, 2.47 mm in pushing, 2.62 mm in lift and 2.63 mm in return and settling. The large underestimates on the ten failures point to a concrete follow-up. Replay the last third of the push and the transition to lift at the same physical state, and measure whether live drift and velocity improve the remaining-motion forecast.

## Reproduce

The audit recomputes predictions from prior observations, matches the selected commands to the physical traces and checks the stored result. For each of 4,000 bootstrap replicates it samples 27 layouts with replacement inside each family, keeping all their strokes together. It averages paired differences over strokes. The intervals describe this panel under the executed policy.

```bash
python -B -m unittest discover -s tests -p "test_phase_contact_audit.py"
python -B -m phase_lab.contact_audit reference/phase
```

Use the [full protocol](PHASE_CONTROL.md) for the other arms, qualification and controller replay. A fresh result requires a complete paired recording and `--publish`.
