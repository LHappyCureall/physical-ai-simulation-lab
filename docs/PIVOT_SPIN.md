# V135 · Signed angular momentum with recursive RGB-D corrections

[Forecast](../pivot_lab/spin.py) · [Supervision](../pivot_lab/spin_windows.py) · [Fit](../pivot_lab/spin_fit.py) · [Checkpoint](../reference/pivot/world/weights.npz) · [Training receipt](../reference/pivot/world/fit.json)

## What happens between pushes?

A momentary spin can reverse before the robot parks. A final image alone cannot tell us how quickly the body turned at peak speed. V135 learns three conditional target trajectories for the vertical component of angular momentum. During fitting we compute world-frame momentum as $R I R^\mathsf{T} \omega$ from measured 240 Hz rigid motion. We sample nine times from 100 ms before to 100 ms after the highest angular speed in a stroke, clipping to the recorded interval. The middle sample defines the class.

| Class | Vertical momentum at peak angular speed | Fitting endpoints |
|---|---|---:|
| Clockwise | Below −0.02 mN·m·s | 5,210 |
| Unresolved | Within ±0.02 mN·m·s | 611 |
| Counterclockwise | Above 0.02 mN·m·s | 5,177 |

The network receives registered poses, previous commands and paddle impulses. It never receives a measured angular velocity or a future observation when forecasting. An encoder with 32 recurrent units updates a latent state from each completed action. It reads the observed turn of each piece, translation, lateral slip and the previous impulse relative to the contact lever. The implementation reconstructs that state from the entire available prefix at each planning call. Unused history slots are masked. A second recurrent network advances the belief over a nominal future command sequence.

For every future step it emits class probabilities and nine momentum samples per class. At the middle sample the three estimates obey the class boundaries by construction. Spins may reverse at other times. Integrating the predicted difference from the V131 profile and dividing by estimated inertia gives a change in yaw. This is a local correction over 200 ms. Earlier motion, tilt and the remainder of each stroke still depend on the inherited forecast. A learned per-class residual and a direct angle estimate supplement the integral. A weighted combination corrects the V131 heading by at most 30° per endpoint. Neighbor positions and the target translation pass through unchanged.

Each call to `forecast` exposes the first command's `angular_mass`, `angular_peak` and `angular_yaw_deg` for each feasible candidate. These three new arrays describe momentum classes. The inherited `mass` and `turns_deg` describe the older yaw-residual mixture. The combined spread uses the root sum of squares of the inherited yaw spread and the dispersion of the new class-conditioned increments. The controller can use this spread and the calibrated chance of an orientation error over 30° in its cost. The published tests check that a padded future command cannot change any earlier forecast and that disabling V135 exactly restores V131.

## Training and development

The [archive receipt](../reference/pivot/world/calibration.json) identifies every added recording. The V119 archive supplies the early profiles. Later measurements are matched against the completed prefix, ordered commands and camera observation. Both policies on a layout always share a partition.

| Development partition | Layouts | One step | Two | Three | Four |
|---|---:|---:|---:|---:|---:|
| Releases through V124, neural fit | 1,918 | 5,281 | 3,363 | 1,717 | 637 |
| V128, temperature and tuning | 108 | 584 | 368 | 177 | 69 |
| V132, retention and calibration | 108 | 605 | 390 | 205 | 77 |

All counts after the layout column are forecast windows. The fit uses 10,998 endpoints from 5,281 overlapping suffixes and 60 CPU epochs with AdamW. The objectives include momentum class likelihood, robust profile regression, circular yaw loss, an extreme-error indicator and log-error scale. During fitting the known class can supervise a conditional increment. Inference averages the three increments using predicted probabilities.

In development, selecting a correction on V128 alone increased four-step error on V132 to 17.40°. The final gain search minimizes the larger change in mean error across the two releases, including a zero-change option. The signed residual coefficients are constrained to a unit absolute-weight budget for the first three terms. At the fourth step the selected gains use the direct recurrent output and part of the V131 correction. The explicit momentum integral contributes to steps two and three. V128 also determines a shared class temperature of 1.5 and a logistic risk combination. V132 updates horizon-specific risk intercepts and calibrates angular radii. These data influenced model selection and are development results only.

| V132 development | Mean V131 | Mean V135 | Correct class | V131 peak MAE | V135 peak MAE |
|---|---:|---:|---:|---:|---:|
| Step 1 | 6.56° | 6.56° | 511/605 | 0.251 | 0.259 |
| Step 2 | 9.77° | 9.64° | 292/390 | 0.256 | 0.265 |
| Step 3 | 12.28° | 12.17° | 144/205 | 0.248 | 0.258 |
| Step 4 | 16.74° | 16.47° | 54/77 | 0.238 | 0.244 |

The peak errors in mN·m·s compare the vertical component at the measured peak-speed tick. Absolute peak error rose on this partition despite the small improvement in average endpoint orientation. On the 77 longest V132 windows the older and newer models expected 14.76 and 15.18 severe errors respectively. Both incurred 15. V135 still missed the 10° target on these sequences. The older fitting partition also regressed at four steps, from 8.98° to 9.68°.

## Reproduce

Use the [repository environment](../CONTRIBUTING.md), the CPU PyTorch analysis environment and the native contact verifier. From the repository root run the following to verify the original measurements, refit the model and compare the result with the frozen weights. The commands leave all published files unchanged.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m pivot_lab.spin_windows
python -B -m pivot_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_pivot_spin.py'
```

The [causality tests](../tests/test_pivot_spin.py) cover the profile signs, short and long batches, inactive history, the V131 restoration path and held-out layout separation. The subsequent independent physical study freezes all V135 coefficients before running Franka on new layouts.
