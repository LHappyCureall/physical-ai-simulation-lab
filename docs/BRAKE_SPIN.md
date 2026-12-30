# V142 · Learning angular momentum reversals under high friction

[Forecast](../brake_lab/spin.py) · [Training code](../brake_lab/spin_fit.py) · [Data receipt](../reference/brake/world/calibration.json) · [Weights](../reference/brake/world/weights.npz) · [Full fit record](../reference/brake/world/fit.json)

All six severe four-step errors in the [V140 main trial](PHASE_WORLD.md) occurred in the High scene. A robot planning its second push has only one completed contact from which to estimate material response. V142 tests whether a friction estimate and two kinds of angular reversal can improve that forecast.

## Three things to estimate

1. **Friction regime.** A small classifier uses the latest completed stroke and the mean of the completed history. It reads the measured turns, displacement, lateral slip, paddle impulse, contact geometry and estimated friction. It learns the probability that a trajectory belongs to the historical High group. At runtime it has no access to scene labels or true coefficients. The score is a probability of group membership. The benchmark varies geometry across groups too, so this cannot uniquely identify a coefficient of friction.
2. **Reversal within a stroke.** As in [V139](PHASE_SPIN.md), vertical angular momentum must exceed 0.02 mN·m·s at peak angular speed and pass the opposite threshold at a sample 25, 50, 75 or 100 ms later. The additional recoil target integrates only the opposing momentum samples by the trapezoid rule and divides by estimated inertia. This gives an approximate signed angle, clipped to ±45° for training.
3. **Sign switch between strokes.** We compare peak momentum at two consecutive future strokes. Both must exceed the same threshold in magnitude. The first forecast step has no earlier predicted peak, so the switch loss and probability are zero there. We score switches from step two onward.

The simulator supplies momentum labels from 240 Hz records. The planner receives the observed prefix and candidate commands. A 12-unit classifier estimates the friction regime. A 32-unit recurrent model estimates reversals, conditional residuals, angular scale and the chance of an orientation error above 30°. During training High endpoints receive double weight. We fit the classifier for 32 CPU epochs and the recurrent model for 18.

## How reversal predictions affect a command

Let $p_H$ denote the friction score, $r_j$ the probability of reversal during push $j$, and $d_j$ the V139 signed change in heading. One candidate correction at horizon $k$ is

$$
- p_H \sum_{j=1}^{k} r_j d_j.
$$

This term damps estimated turns when both kinds of evidence are present. It is a learned adjustment to heading. The original contact solver still determines the physical guide. The saved weights scale this term by 0.25, 1, 0.5 and 1 at steps one through four. The final yaw adjustment is bounded to ±35°. The fitted direct coefficients for the separate recoil and switch residuals were zero. The switch probability contributes to the risk estimate from step two onward. The online planner prices the first step, so a switch between future steps has no direct online charge.

Logs preserve the earlier signed momentum hypotheses and visual gain. They add `high_prob` and `recoil_deg` and record the new `reverse_prob`. In the `nospin` control, calling V139 with exactly the same executed history restores the older outputs.

## Historical data and selection

The [archive builder](../brake_lab/spin_windows.py) checks the V139 archive and joins newly reconstructed V140 examples. The same layout stays in a single partition across controllers and overlapping windows.

| Partition | Layouts | One step | Two | Three | Four |
|---|---:|---:|---:|---:|---:|
| Through V132, fit | 2,134 | 6,470 | 4,121 | 2,099 | 783 |
| V136, tuning | 108 | 575 | 359 | 173 | 62 |
| V140, calibration | 108 | 537 | 321 | 160 | 63 |

There were 13,473 fitting endpoints, including 3,241 High endpoints, 3,249 within-stroke reversals and 2,561 sign switches in 7,003 eligible adjacent pairs. We compared 18, 28, 36 and 50 training epochs. The 18-epoch checkpoint retained the earlier High four-step fit within 0.04° while improving the High mean in both development releases. Longer runs showed more drift on those earlier trajectories.

For each horizon we search bounded combinations of the learned terms, weighting the change in pooled error by 65% and the change in High error by 35%. We minimize the worse of the two development changes with a penalty on regressions in the fit partition. V136 determines probability temperatures and pooled tail-risk coefficients. V140 sets regularized intercepts and calibrates angular radii. Both releases informed selection.

| V140 development | Windows | V139 mean | V142 mean | Reversals observed / expected | Switches observed / expected | Errors over 30° observed / expected |
|---|---:|---:|---:|---:|---:|---:|
| Step 1 | 537 | 6.13° | 6.13° | 126 / 127.64 | — | 11 / 10.55 |
| Step 2 | 321 | 9.38° | 9.28° | 71 / 72.45 | 137 / 136.44 | 9 / 10.06 |
| Step 3 | 160 | 12.61° | 12.56° | 38 / 38.91 | 70 / 68.87 | 14 / 13.38 |
| Step 4 | 63 | 15.30° | 15.24° | 14 / 15.23 | 27 / 27.57 | 11 / 9.85 |

The 63 four-step windows include both controllers in V140. Of these, 30 were High, while the regime classifier expected only 16.12. On that High subset the mean fell from 22.09° to 21.86°. Both models made ten severe errors there. V139 expected 4.58 and V142 expected 6.19. On all 62 complete V136 windows, V142 instead overestimated the severe count at 12.55 against eight measured. These shifts motivate independent evaluation of the probabilities as well as the angle.

## Reproduce

Use the [project environment](../CONTRIBUTING.md), CPU PyTorch and native contact verifier. The commands reconstruct the measurements, refit the model and verify the published outputs.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m brake_lab.spin_windows
python -B -m brake_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_brake_spin.py'
```

The [tests](../tests/test_brake_spin.py) check the momentum thresholds, sign and units of recoil, history padding, independence from layout identifiers at inference, causal mixed-length forecasts and exact restoration of V139.
