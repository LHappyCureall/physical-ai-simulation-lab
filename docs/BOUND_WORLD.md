# V82 · Can angular momentum reverse after contact?

[Angular model](../bound_lab/world.py) · [Recorded targets](../bound_lab/windows.py) · [Training](../bound_lab/fit.py) · [Impulse audit](../bound_lab/momentum.py) · [Tests](../tests/test_bound_model.py)

The [V78 model](DRIVE_WORLD.md) applies positive drag to a signed peak. This makes the peak grow smaller without ever changing direction. Franka can drive one side of an object, contact another object and see the target spin back. V82 predicts signed changes at three intervals and uses their integral to correct the estimated orientation of the settled target.

## Accounting for the other two objects and the table

The archived simulator records positions, world velocities, body orientations and angular velocities at 240 Hz. Mass and body inertia come from the per-episode physical readback. For each stroke, find the tick with the target’s greatest angular speed. Use the target center at that tick as a **fixed** inertial origin for all samples of this stroke. Read the peak and the samples 6, 12 and 24 ticks later, clamped to the last tick before the stroke boundary.

For body \(i\), the world-frame spin and orbital angular momentum are

\[
S_i = R_i I_i R_i^T \omega_i, \qquad
O_i = (x_i-x_{\rm ref})\times m_i v_i .
\]

We track the vertical components. At each interval let \(a\) be the change in target spin and \(b\) the change in both neighbors’ spin plus the orbital angular momentum of **all three** bodies. The system change \(e\) is the net external angular impulse inferred from the state trace. This includes the paddle, the table and any numerical residual. These measurements cannot separate individual external torques. The model does not assume the three objects form an isolated system.

The network predicts three values per interval. The following orthogonal projection reconciles the raw predictions before integration.

\[
d=(a+b-e)/3, \qquad
(a',b',e')=(a-d, b-d, e+d).
\]

The residual \(a'+b'-e'\) is zero by construction. Physical accuracy requires an independent check of each predicted component against the measured motion. Assigning every change to a contact partner would miss the external impulse.

## What enters the controller

The [published weights](../reference/bound/world/weights.npz) embed the frozen V78 net. Its XY prediction and all neighbor poses are preserved. The new network sees command speed, geometry, material estimates, predicted motion and a lagged rotation and spin summary. It evaluates reflected inputs as a pair so that swapping the lateral sign reverses each signed output. Each timestep uses only the current and earlier commands and predicted poses.

A corrected peak and the three projected target changes give signed spin estimates at 25, 50 and 100 ms. A trapezoidal integral divided by the estimated polar inertia provides a rotation signal. A learned residual and a gate on the sign of the peak times the last spin feed a recurrent heading correction. The total adjustment to the nominal heading stays within ±0.54 radians. The output is a level pose on the bench. The error metric is the full quaternion geodesic distance. V82 does not predict additional out-of-plane motion.

The training-only labels include all three impulse changes, peak momentum and later spin. A sign change receives 2.7 times the ordinary spin loss if both endpoint magnitudes exceed 0.05 in units of \(10^{-3}\) kg·m²/s. After two or more contact-bearing pushes, the model multiplies the total loss by 1.2. Rotation of the settled target remains the checkpoint selection criterion.

## Historical comparison

The [window archive](../reference/bound/world/windows.json) extends V78 with V80 primary full-controller executions. A window starts after the opening probe or a later action. The verifier replays the subsequent issued commands from the observation at that start. Later camera frames, true state, contact forces and measured material properties are excluded from the forecast inputs. The controller’s estimates of mass and friction and the preceding paddle impulse remain available.

Layouts stay together. The first 46 indices in each V56 family and the first 22 in each later family enter fitting. This gives 1,741 windows from 610 layouts. Of these, 397 windows come from layout numbers divisible by five and form the inner calibration set. Five epochs and four residual gains are compared using the average across horizons of mean angular error plus 0.20 times the 90th percentile and 0.06 times the 95th percentile. The chosen checkpoint uses 80 full-batch epochs, gain 0.5 and seed 82081. The final fit includes the calibration layouts. The remaining 375 windows from 135 layouts form a historical holdout. No V84 layout enters this process.

| Mean rotation error | 1 step | 2 steps | 3 steps | 4 steps |
|---|---:|---:|---:|---:|
| Windows | 375 | 240 | 128 | 51 |
| Frozen V78 | 5.29° | 7.73° | 11.18° | 14.61° |
| V82 | 5.39° | 7.77° | 11.28° | 14.54° |
| Without transient labels or contact weighting | 5.45° | 7.85° | 11.27° | 14.63° |
| Without impulse projection | 5.40° | 7.75° | 11.28° | 14.55° |
| Without the new memory and lagged features | 5.44° | 7.80° | 11.32° | 14.70° |

The [fit report](../reference/bound/world/fit.json) stores the full grid and three separately refitted controls. All retain the V78 predecessor. At four steps the mean improvement was 0.077° with a 95% bootstrap interval from −0.215° to +0.364°. At one step the mean **increased** by 0.097° with an interval from +0.019° to +0.172°. Intervals resample whole layouts 2,000 times, keeping overlapping windows together.

### Can the model detect a reversal?

For this [diagnostic](../reference/bound/world/hold.json) a reversal requires opposite signs at peak and 100 ms with both magnitudes above the training threshold. The same threshold applies independently to observations and predictions. The transient MAE averages the absolute errors at 25, 50 and 100 ms in units of 10⁻³ kg·m²/s.

| Horizon | True reversals | V82 detections | False alarms | V78 transient MAE | V82 transient MAE |
|---|---:|---:|---:|---:|---:|
| 1 | 40 | 5 | 22 | 0.247 | 0.246 |
| 2 | 24 | 1 | 16 | 0.219 | 0.226 |
| 3 | 16 | 0 | 6 | 0.233 | 0.241 |
| 4 | 6 | 0 | 5 | 0.225 | 0.229 |

The exponential V78 control predicts no sign changes. V82 detects some at short range but misses all six at four steps. On four-step samples, its impulse MAEs for target, rest and net are 0.163, 0.152 and 0.215. Predicting zero on each channel gives 0.178, 0.149 and 0.222. The model gets the balance right while still estimating the rest of the system slightly worse than zero. These observations put a limit on what can be inferred from the constrained residual alone.

## Independent V84 executions

The [paired rollout](../reference/bound/rollout.json) holds the V84 observations and commands fixed when comparing V78 with V82. Only the first observation of each window reaches the predictor. The [angular audit](../reference/bound/momentum.json) reconstructs the labels from the physical traces, runs both models and matches the paired rotation error means independently. Each model uses exactly the same XY correction.

| Horizon | Windows | V78 rotation | V82 rotation | V78 transient MAE | V82 transient MAE | V82 reversals detected | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 284 | 4.14° | 4.16° | 0.238 | 0.244 | 3/30 | 5 |
| 2 | 181 | 5.65° | 5.57° | 0.194 | 0.208 | 0/13 | 7 |
| 3 | 100 | 7.23° | 7.21° | 0.237 | 0.243 | 2/10 | 1 |
| 4 | 39 | 9.55° | 9.52° | 0.257 | 0.254 | 0/4 | 1 |

Both four-step means came in below 10°. The V82 result has a 95% interval of 6.66° to 12.86° in the main 5,000-draw evaluation. Its improvement over V78 was 0.031° with an interval of −0.248° to +0.300°. The separate 2,000-draw angular audit gives −0.254° to +0.315° for the same difference. Both intervals include zero. Only 23 of the 39 individual forecasts fell below 10°. Comparing the means from two different trials such as V80 and V84 cannot isolate the contribution of this update.

Of the 39 windows, 38 included at least two pushes with contacts. Their mean errors were 9.19° for V78 and 9.18° for V82. At four steps the V82 95th percentile across all 39 was 23.13°. The system predicted one reversal, a false alarm, and missed all four genuine reversals. Transient MAE still increased on the first three horizons. The most reliable finding is that a small settled angle error can coexist with a poor estimate of the direction of motion during contact.

## Reproduce

From the repository root use the [analysis environment](../CONTRIBUTING.md) with its native verifier. The commands below compare reconstructed windows, model parameters and transient metrics against the archive. Training and diagnostics run on CPU in double precision.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -m bound_lab.windows
python -m bound_lab.fit
python -m bound_lab.momentum --historical
python -m unittest discover -s tests -p 'test_bound_model.py'
```

To build fresh outputs in a checkout with only the earlier records, add `--publish` once to the first three commands in sequence. Once paired V84 scoring and independent rollout are complete, `python -m bound_lab.momentum` reconstructs the V84 execution diagnostics and checks the V78 and V82 angle means against that rollout. It never retrains the model.
