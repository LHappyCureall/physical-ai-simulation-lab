# V155 · Predicting reversals after a contact

[Predictor](../steady_lab/spin.py) · [Training](../steady_lab/spin_fit.py) · [Recorded suffixes](../reference/steady/world/calibration.json) · [Fit and historical check](../reference/steady/world/fit.json)

A fast rotation can stop, continue or reverse before the arm moves away. V155 learns the probability of angular momentum reversing after its peak and a correction to the [V150](BELIEF_SPIN.md) orientation forecast. The first three historical forecast horizons improved slightly. The fourth remained difficult. On the 84 complete sequences the average error increased from 15.48° to 15.61°.

## Three different events

* A **reversal** occurs within one push. We sample the target’s vertical angular momentum at its peak angular speed and at 25, 50, 75 and 100 ms after that peak. We require a peak magnitude above 0.02 mN·m·s and at least one later sample of opposite sign above the same threshold. The [label extractor](../descent_lab/spin_timing.py) clips the sample clock to the stroke interval.
* A **switch** occurs when successive pushes in the forecast have opposite signs of peak angular momentum, both outside the dead band. The first forecast step has no preceding predicted push. We fix its switch probability to zero and exclude it from the switch objective.
* A **severe error** is an endpoint rotation error above 30° in SO(3). This can occur even when the actual turn during the last push was small. Conversely a large physical turn can be predicted accurately. We track both measurements.

## Inputs and contacts

V155 starts with V150's three angular momentum hypotheses, the measured RGB-D pose, completed commands and impulses, target geometry, estimated mass and friction, and a nominal future path. Future physical poses are labels only. The virtual sweep holds the target fixed during each candidate contact and translates the paddle. Projecting the rectangular paddle and every oriented target tile onto four separating axes gives a predicted overlap interval per tile. Early contacts receive larger weights. We estimate the signed torque arm using a closest point on the struck tile and the surface normal on the limiting axis. The resulting lever and contact spread are features. The independent physical contact checks remain active.

The 106 features include 44 signed components. We pair the original inputs with a reflected sequence. Averaging opposite-signed corrections makes the yaw response antisymmetric. Averaging matching event logits makes the probabilities invariant to that reflection. Each 40-unit recurrent network predicts a local endpoint residual, an incremental correction, a recoil angle and three event logits. The recoil target integrates the measured post-peak momentum opposing the peak, divided by estimated rotational inertia. The loss combines circular endpoint and step errors, masked recoil error and binary event losses.

The signed correction uses the first network with a fixed seed. The network keeps V150’s sign probabilities and peak values. It changes the endpoint, the probability of a reversal, and the estimated risk of a severe error. The event logits average three networks. The unscaled residual combines a local term with accumulated step and probability-weighted recoil terms. Its magnitude is capped at 60° and multiplied by a single validation gain of 0.25. The resulting yaw update cannot exceed 15° per forecast endpoint. It preserves V150's predicted roll and pitch. The risk heads combine V150 and learned logits, with a regularized offset for each horizon. V148 validation chose learned weights of 0.125 for reversal, 0.125 for severe error and 0.625 for switches. The first-step online report includes the new reversal probability and angular update. The `nospin` control restores the complete V150 forecast.

## Replay and evaluation split

Each window starts at a post-probe decision and continues through the last issued action. Both policy arms and every suffix of a layout stay in the same split. Incomplete windows are masked beyond the final command. Multiple windows on the same layout are correlated.

| Historical sources | Layouts with commands | One-step windows | Four-step windows | Use |
|---|---:|---:|---:|---|
| Through V144 | 2,458 | 8,146 | 965 | Fit |
| V148 | 107 | 582 | 71 | Select gains and calibrate probabilities |
| V152 | 108 | 604 | 84 | Held-out check |

Across 16,855 valid training endpoints, 3,983 had a reversal, 1,333 had a physical turn over 30° and 383 had a severe V150 error. Their union covered 5,470 endpoints in 4,182 windows. Each epoch visits those windows twice, weighting each occurrence by 0.7. The other windows appear once with unit weight. Horizon weights are 1, 1.25, 1.5 and 2. Each of the three models trains for 32 epochs with AdamW using seeds 155061 through 155063. We compared a single network and an ensemble on V148, then kept the single network for signed output and the ensemble for probability estimates. V152 outcomes did not determine the calibration or checkpoint.

## Historical check on both V152 arms

The two models receive identical commands and initial observations without a future camera refresh. Means are full 3D orientation errors. Lower Brier scores indicate smaller squared probability errors.

| Horizon | Windows | V150 mean | V155 mean | Reversal Brier, V150 → V155 | Severe error Brier, V150 → V155 |
|---|---:|---:|---:|---:|---:|
| 1 | 604 | 5.91° | 5.82° | 0.1619 → 0.1617 | 0.0170 → 0.0188 |
| 2 | 388 | 8.67° | 8.62° | 0.1767 → 0.1751 | 0.0396 → 0.0413 |
| 3 | 210 | 11.64° | 11.49° | 0.1660 → 0.1653 | 0.0741 → 0.0826 |
| 4 | 84 | 15.48° | 15.61° | 0.1760 → 0.1678 | 0.1190 → 0.1152 |

Four-step reversal cases improved from 12.57° to 11.52° across 15 windows. The 30 high-friction four-step cases worsened from 13.26° to 13.70°. The count under 10° fell from 44 to 43 and ten errors remained above 30°. At the fourth horizon the switch Brier score rose from 0.2246 to 0.2302. These measurements do not establish a general improvement in long-range accuracy. They pool both historical controllers, so their denominator differs from the full-policy-only control study.

## Verify

Use the [analysis environment](../CONTRIBUTING.md) with the native contact verifier. The commands rebuild the V152 suffixes from the recorded poses and check source hashes, recompute training deterministically and test the live interface.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m steady_lab.spin_windows
python -B -m steady_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_steady_spin.py'
```
