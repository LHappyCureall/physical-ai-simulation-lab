# V78 · How much spin survives a collision?

[Archive and labels](../drive_lab/windows.py) · [World model](../drive_lab/world.py) · [Training](../drive_lab/fit.py) · [Physical audit](../drive_lab/momentum.py) · [Unit tests](../tests/test_drive_model.py)

[V74](STAGE_WORLD.md) predicted the target's angular momentum at peak spin. V78 also asks how much momentum remains 25, 50 and 100 milliseconds later. It keeps the V74 contact solver and XY correction frozen. A new network estimates the angular response during target–neighbor contact and updates the target heading before Franka scores a proposed sequence.

## What the simulator measures

The 240 Hz recordings include all three body orientations and angular velocities, plus scalar normal impulses for each pair. For each body the label builder rotates the measured body inertia into the world frame and calculates **L = R I Rᵀ ω**. It finds the target's peak angular speed in each stroke and samples signed vertical angular momentum six, twelve and twenty-four ticks after that peak. At the stroke boundary it repeats the last available value.

An active contact requires more than 10⁻⁷ N·s of normal impulse between the target and a neighbor in a tick. We sum the changes in angular momentum over these ticks. When both neighbors touch at once the target contributes once, and each active neighbor contributes its own change. A separate label sums the measured normal impulses over both pairs.

**A limitation of the labels** is that simultaneous forces from the paddle and table also affect angular momentum. The data identify net changes during contact. They cannot isolate the torque of an individual impact or establish pairwise conservation. The model fits the signed vertical components of these changes. The other two measured components remain in the archive.

## From predicted poses to spin-down

The [V74 checkpoint](../reference/stage/world/weights.npz) predicts a contact response and a provisional settled pose. V78 uses a stroke-aligned frame and the target and neighbor motions in the nominal path. It evaluates each feature vector together with its lateral reflection. The symmetric outputs determine nonnegative normal impulse and drag. The antisymmetric outputs supply signed effective lever arms bounded by 12 mm, a peak spin correction and a heading residual.

Multiplying the impulse by each lever arm gives estimates of the target and aggregate neighbor changes in vertical angular momentum. The target term contributes to the estimated peak. The neighbor term contributes to the heading correction. Signed peak angular momentum then decays as **Lz(t) = Lz(0) exp(−λt)** with λ above 1 s⁻¹. Dividing the 100 ms integral by estimated polar inertia gives an angle used as a proxy for the measured whole-stroke integral of vertical spin. The learned correction retains a bounded fraction of earlier corrections at each command and limits total heading adjustment to ±0.54 radians.

This exponential cannot reverse direction after a second impact. The output assumes a level target at rest, preserves the frozen XY prediction, leaves both neighbors unchanged from the nominal trajectory, and never modifies the original physics veto. Only the native verifier evolves full rigid poses. The angular network reads the proposed commands, their nominal predictions, scanned target geometry, initial pose, estimated properties and previous paddle impulse. Future measured poses and impulses are loss targets only.

## Training and controls

The [input manifest](../reference/drive/world/windows.json) binds the original [V74 windows](../reference/stage/world/windows.npz) and the V76 full-policy recordings. The earlier archives span V56, V60, V64, V68 and V72. The new trajectories add 314 windows to the original 1,521. A window starts after the probe or a later stroke and follows the remaining commands without inserting new observations.

All overlapping windows from one layout stay together. The first 46 of 54 layouts in each V56 family and the first 22 of 27 layouts in each subsequent family supply training data. This preserves the V74 holdout boundary. There are 524 contributing fit layouts and 115 contributing historical holdout layouts. The V79 exploration and V80 evaluation archives play no role in fitting.

The [fit log](../reference/drive/world/fit.json) records seed 78079, a 1,173-window inner fit and 334 calibration windows from training layouts whose index is divisible by five. Calibration selects the new network's epoch and correction scale. Some calibration layouts also trained the frozen predecessor. The selection criterion averages the mean angular error plus 0.20 times P90 and 0.06 times P95 across the four horizons. The selected 50 epochs and scale 0.5 apply to a fresh fit on all 1,507 training windows and both controls.

* **Without curve supervision** retains the architecture and trains the new network only on pose error.
* **Without physical feedback** retains the auxiliary labels but disables explicit transfer and integrated spin contributions to the heading update. The shared network can still benefit from the auxiliary losses.

## Historical holdout

| Model | 1-step mean | 2-step mean | 3-step mean | 4-step mean | 4-step P95 | Peak L error at step 4 |
|---|---:|---:|---:|---:|---:|---:|
| Nominal verifier | 5.34° | 7.98° | 11.43° | 14.59° | 55.62° | — |
| Frozen V74 | 5.42° | 7.88° | 11.12° | 14.33° | 54.83° | 0.340 |
| V78 | 5.41° | 7.89° | 11.00° | 14.17° | 54.04° | 0.344 |
| Without curve supervision | 5.39° | 7.89° | 11.00° | 14.19° | 54.03° | 0.364 |
| Without physical feedback | 5.42° | 7.90° | 11.03° | 14.19° | 54.13° | 0.342 |

The four horizons have 328, 213, 116 and 49 windows. Angles are full SO(3) distances. Momentum errors below and in the last column use 10⁻³ kg·m²/s. Peak L error is the mean norm of the vector error. The [per-window audit](../reference/drive/world/hold.json) retains the measured and modeled quantities.

* Of the 49 complete windows, 46 include contact on at least two separate pushes. On those 46, mean fourth-step rotation error fell from 14.32° to 14.12°. The overall two-step mean and fourth-step peak momentum error increased slightly.
* At step four, holding the V78 peak constant gave mean absolute Lz error 0.297 across the three later samples. Applying learned decay lowered it to 0.222. The improvement of 0.075 had a 95% interval of 0.034 to 0.121 over 2,000 layout bootstrap draws. Predicting zero immediately gave 0.273.
* The fourth push had target–neighbor contact in 47 windows. Absolute error in the target and combined neighbor changes was 0.209 and 0.093 respectively. A zero-change control achieved 0.188 and 0.074. The fitted exchange estimates still need improvement.
* Six of the 48 fourth pushes with peak |Lz| above 0.05 had the opposite sign at 100 ms with magnitude still above 0.05. A single positive decay rate misses these reversals.

## Transfer to the V80 layouts

The [independent spin audit](../reference/drive/momentum.json) uses commands that the V80 candidate actually issued. Each window starts with a single observation and runs forward on that sequence. Future commands reflect the original closed-loop run. The controls receive the same sequence. The audit reconstructs each nominal path and checks the mean SO(3) errors against the separate [rollout report](../reference/drive/rollout.json) for both V74 and V78.

| Horizon | Windows / layouts | Mean SO(3), V74 → V78 | Peak L error, V74 → V78 | Constant V78 peak → learned decay | 95% interval for decay improvement |
|---|---:|---:|---:|---:|---:|
| 1 | 281 / 106 | 4.78° → 4.80° | 0.433 → 0.426 | 0.348 → 0.268 | 0.056 to 0.104 |
| 2 | 175 / 86 | 7.31° → 7.16° | 0.372 → 0.372 | 0.296 → 0.233 | 0.040 to 0.088 |
| 3 | 89 / 61 | 11.27° → 10.98° | 0.421 → 0.419 | 0.303 → 0.243 | 0.026 to 0.096 |
| 4 | 28 / 28 | 15.10° → 14.80° | 0.503 → 0.503 | 0.317 → 0.276 | −0.016 to 0.100 |

The fourth and fifth columns use 10⁻³ kg·m²/s. The decay comparison holds the V78 peak prediction fixed and measures mean absolute error in vertical momentum across 25, 50 and 100 ms. The intervals come from 2,000 paired bootstrap draws of contributing layouts with all of their windows kept together.

**The clearest gain was in the first three spin-down forecasts.** All 28 four-step windows had target–neighbor contact on at least two pushes. At that horizon the 95% interval for mean rotation improvement spanned −0.052° to 0.646°. P95 fell from 49.16° to 48.21° and the mean remained above 10°. Dropping curve supervision gave 14.803° mean error against 14.802° with supervision. Dropping explicit physical feedback gave 14.860°. Those small differences do not establish a reliable long-horizon benefit.

The fourth push produced target–neighbor contact in all 28 windows. The error in net target ΔLz was 0.394 versus 0.421 for predicting zero. The combined neighbor error increased from 0.106 to 0.125. At 100 ms, three fourth pushes exhibited a substantial sign reversal. Predicting a later impulse that can change the direction of spin remains an open problem.

## Reproduce the historical fit

Use the [analysis environment](../requirements-world.txt), PyTorch and the C++17 verifier. Run these commands from the repository root. They compare rebuilt quantities against the published files and leave the checkpoints intact.

```sh
python -m drive_lab.windows
python -m drive_lab.fit
python -m drive_lab.momentum --historical
python -m unittest discover -s tests -p test_drive_model.py
```

After the [V80 recordings and rollout](DRIVE_REPRODUCE.md) are available, run `python -m drive_lab.momentum` to verify the separate transfer audit. Its control fits read historical windows only.

To inspect the two deployed interfaces, load `drive_lab.world.load()` for V78 or pass `drive_lab.robot.v76.WORLD` for V74. Both support the same `apply` and `batch` calls. The controls are historical refits used for diagnostics only.
