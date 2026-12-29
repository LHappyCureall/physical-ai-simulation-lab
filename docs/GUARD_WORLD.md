# V123 · Can replaying extreme rotations improve ordinary pushes?

[Matched controller trials](GUARD_RESULTS.md) · [Training trace](../reference/guard/world/fit.json) · [Uniform training](../reference/guard/world/uniform.json) · [Forecasts](../reference/guard/rollout.json) · [Diagnostics](../reference/guard/uncertainty.json)

## Locked design

The [V119 model](FINALE_WORLD.md) estimates a 3D angular momentum profile for each body and an orbital term. Its largest four-step errors on the V120 test reached 62.93° and 54.17°. V123 keeps those momentum profiles, the nominal positions and the tilt of the predicted endpoint. It asks how much signed rotation about the table normal to add to the V119 quaternion. A separate output estimates how far each body might tilt **during** the stroke.

1. **Geometry.** The [sweep calculation](../guard_lab/spin.py) intersects the axis-aligned paddle against the target’s scanned tiles in the table plane. For each candidate it estimates the first contact fraction, the contacted faces and the signed lever arms about the target center. It averages contacts within 1% of the sweep duration. For later commands it uses the previous predicted pose. These geometric cues approximate contact onset. The rigid-body solver retains responsibility for verifying candidates.
2. **Memory.** A 48-unit recurrent network reads the sweep, predicted angular response, trajectory features and rotation uncertainty. It carries state forward in the command sequence. A new observation starts a new forecast. The network estimates ordinary heading error, an extreme-event correction and incremental heading error. A learned gate weights the second correction. The gate uses raw network scores and has no probability interpretation.
3. **Orientation.** For each forecast horizon we select three gains from 0, 0.25, 0.5 and 1. The selection objective combines mean SO(3) error, mean excess above 30° weighted by 0.8, and the 95th percentile weighted by 0.05. A gain must preserve or improve the mean on the tuning set. The correction is bounded at ±0.60 radians and applied as a rotation about the world Z axis. The inherited joint XYZ angular momentum curves can therefore remain unchanged even when the final orientation improves.
4. **Tilt.** For the target and both neighbors the recurrent head estimates exceedance at 5°, 15° and 45°. It uses pooled intercept adjustment on the tuning set, then enforces nonincreasing probabilities. Differences give four probability masses, multiplied by smoothed empirical bin means to estimate peak inclination. The labels measure the angle between the local vertical and table normal at every recorded tick. The resulting expected angle can understate rare large tilts. We check event counts and reliability separately.
5. **Risk.** Tail logits are recalibrated on the tuning set against V123 errors above 30° and mixed with V119 probabilities. Each horizon uses the mixture with the lowest tuning Brier score from five equally spaced choices. Before radius calibration, the V119 radius is multiplied by \(1+0.4g+0.3p\), where \(g\) is the specialist gate and \(p\) is the largest predicted 5° tilt probability. The nominal 90% interval uses a separate quantile per horizon of the maximum normalized error within each calibration layout. The planner uses this radius and tail forecast alongside its separate V120 tilt guard and V124 early-contact cost.

## Training and calibration

The [archive builder](../guard_lab/spin_windows.py) adds the complete V120 evaluation arm to the frozen [V119 training archive](../reference/finale/world/windows.json). Every forecast starts after a completed push. All overlapping suffixes of one layout remain in the same partition. The training labels include true orientations, but the network inputs use observations, estimates and predicted motions available before dispatch.

| Role | Versions | Layouts | One step | Two steps | Three steps | Four steps |
|---|---|---:|---:|---:|---:|---:|
| Fit model | V56–V104 | 1,381 | 3,876 | 2,495 | 1,308 | 497 |
| Select gains and probability adjustments | V108–V116 | 321 | 839 | 518 | 243 | 83 |
| Calibrate radii | V120 | 108 | 279 | 171 | 80 | 27 |

The [trainer](../guard_lab/spin_fit.py) found **218 of 8,176** training endpoints above 30° in V119, including 26 above 60°. It found 31 body observations at or above 5° of tilt, including 14 at or above 45°. The same physical event may appear in several windows. Replay adds three copies of a sequence when its maximum error exceeds 30°, another three above 60°, and four for any tilt of at least 5°. Padding never counts. The 3,876 sequences produced 575 extra presentations per epoch over 32 epochs. Ordinary and incremental heading losses use inverse multiplicity. The extreme and event heads receive the oversampled distribution. A second model uses the same seed and epoch count with one presentation per sequence, so it also has fewer optimizer steps.

| Four-step SO(3) mean | V119 | V123 replay | Uniform training |
|---|---:|---:|---:|
| Fit | 10.77° | 7.51° | 8.58° |
| Tuning | 14.61° | 14.49° | 14.55° |
| V120 calibration | 13.07° | 13.33° | 12.91° |

The gains on the fit data shrink sharply on later layouts. V123 replay was retained as the preregistered challenger despite higher four-step error on calibration. The fresh V124 layouts supply the independent comparison. The inherited V119 model has already used some prior layouts for fitting, selection or calibration.

## Independent checks

We compare the inherited V119 prediction with V123 at every executed suffix, with the same commands and initial observation. A complete four-step window starts immediately after the probe and ends at push five. Refreshing the start shortens the horizon as well as changing the observed state, so only the first forecast in each trajectory addresses the four-step goal.

The full study compares two physical controllers. The forecast ablations keep the inputs fixed and run the same sequences through different models. **Uniform training** removes oversampling and retrains from the same initialization. **No gate term** removes the gated residual from the orientation sum while keeping the other outputs. **No memory** sets the recurrent matrix to zero. **No sweep cues** replaces the seven new features with their fitting-set means. Only the rolled-out policy comparison measures physical success.

## Results on 108 new layouts

**Extreme-event replay did not meet the four-step goal.** V124 executed all five pushes on 30 layouts. On those paths the V123 target error averaged **14.52°** with a 95% interval of 9.68° to 19.50°. V119 averaged 14.04° on exactly the same commands. V123 finished below 10° on 16 of the 30 layouts. All intervals here use 5,000 bootstrap draws by layout so overlapping windows stay together.

| Steps | Windows / layouts | V119 mean | V123 mean | V123 P95 | 95% interval for reduction | Layouts inside radius |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 287 / 108 | 7.38° | 7.27° | 29.08° | −0.01° to +0.22° | 100 / 108 |
| 2 | 179 / 93 | 9.86° | 9.71° | 35.54° | −0.06° to +0.37° | 84 / 93 |
| 3 | 86 / 56 | 11.92° | 12.05° | 43.24° | −0.77° to +0.50° | 48 / 56 |
| 4 | 30 / 30 | 14.04° | 14.52° | 41.25° | −2.76° to +1.77° | 29 / 30 |

A layout counts as covered only if every window of that length fits its predicted radius. The four-step radius averaged **83.99°**, with three forecasts reaching 180°. Such a wide interval gives little guidance for control. [High 012](../reference/guard/paired/high/full-012.json) fell outside its 34.82° radius at 43.41°. Its estimated chance of exceeding 30° was only 3.7%. Across 287 one-step forecasts the probabilities summed to 7.00 expected errors above 30°. We observed 14.

![Measured orientation errors by horizon, uncertainty and event frequency](../reference/guard/uncertainty.png)

### Where the long forecast breaks

- **Repeated contacts.** In 28 of the 30 complete V124 paths, at least two pushes registered contact. V119 and V123 averaged 14.77° and 14.97° on this subset. Switching to the 32 complete paths executed by V120 changes the comparison to 16.14° and 14.91°. The policies reach different states and often use different numbers of pushes. Neither paired interval for the reduction excludes zero.
- **Scene differences.** Four-step means ranged from 9.13° on six low-friction layouts to 20.77° on seven high-friction layouts. West averaged 12.29° on seven and East 14.92° on ten. These small groups cannot isolate friction from shape or layout.
- **Errors above 30°.** Replay reduced East 021 from 36.41° to 23.63°, but raised Low 002 from 26.18° to 32.55° and West 015 from 19.47° to 40.62°. The four-step count rose from five to six.
- **Forecast ablations.** Uniform training averaged 13.53°. Removing the gated term gave 13.96°, removing memory gave 14.46° and suppressing sweep cues gave 14.70°. Every paired 95% interval for comparison with V123 includes zero. Uniform training also used fewer updates.

Keeping the final state fixed on these 30 layouts and starting just before pushes three, four or five gives 7.77°, 5.78° and 4.20°. Starting before the fifth push brings 29 of 30 below 10°. These shorter forecasts explain the value of replanning while leaving the original four-step miss intact.

![Terminal errors after refreshing the state, compared with fixed-command ablations](../reference/guard/refresh.png)

### A warning before the red neighbor tips

In [High 001](GUARD_VIDEO.md#high-001--the-neighbor-tips-before-franka-advances), V123 estimated **72.32°** of peak tilt on the red neighbor before push four. V119 estimated 0.0013°. The actual peak reached 90.15° while the arm descended. The V123 probabilities of reaching 5° and 45° were 98.02% and 69.69%. The 45° estimate came from replaying the frozen forecast with the observations available at dispatch. It did not directly reject the command. The separate controller tilt score was 0.608. The first feedback sample came 90 physics ticks after drift crossed the limit. The red pose was missing at every feedback check during this stroke and at its end.

[![Watch the recorded poses in slow motion](../reference/guard/tip-pair.png)](../reference/guard/tip-pair.mp4)

This was the **only** body reaching even 5° across 861 one-step body observations. The three thresholds below all count that same event. For the other 860, mean absolute tilt error rose from 0.004° to 0.121°. The single event supports testing a risk check before descent. It leaves its false-alarm rate and usefulness for control uncertain.

| Tilt threshold | Sum of probabilities | Observed | Brier score | Forecasts at or above 10% |
|---|---:|---:|---:|---:|
| 5° | 3.66 | 1 | 0.001413 | 7 |
| 15° | 1.71 | 1 | 0.000294 | 3 |
| 45° | 1.52 | 1 | 0.000214 | 2 |

### Momentum and online checks

The inherited V119 momentum model identified 208 of 255 resolved peak directions. It detected 69 of 92 reversals and made 34 false reversal calls. On 2,575 valid one-step time samples the target Z component had 0.270 mN·m·s root mean squared error, compared with 0.359 for a zero forecast. The transverse components showed little improvement. The examples below use the V119 momentum curves and V123 orientation errors on V124 commands.

![Three-dimensional momentum errors and two observed reversals](../reference/guard/momentum.png)

The [audit](../reference/guard/uncertainty.json) reproduces all 287 post-probe V124 warnings to within 10⁻¹²° in radius and 10⁻¹⁴ in tail probability. Ranking used the angular model on 132 decisions. The remaining 144 shortcut and 11 single-option decisions checked only the winner. In `timing.rows`, the row with `split=high` and `case=1` holds the tipping event. Its final `steps` entry includes `tilt_prob[1][2]` for the red neighbor at 45°. The recorded physics states preserve the terminal measurement even when vision loses that pose.

## Reproduction

Use a CPU PyTorch environment with the native verifier described in the [contribution guide](../CONTRIBUTING.md). Build the [controller scores and matched angular forecasts](GUARD_CONTROL.md#reproduction) before running the final diagnostic. The commands verify existing results and write only the three requested plots.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B -m guard_lab.spin_windows
python -B -m guard_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_guard_spin*.py'
python -B -m guard_lab.spin_audit --figure runs/v123-uncertainty.png --refresh-figure runs/v123-refresh.png --momentum-figure runs/v123-momentum.png
```

The [online tests](../tests/test_guard_spin.py) check stroke-prefix equality, rotation composition, contact geometry, replay thresholds and separation by layout. The [diagnostic tests](../tests/test_guard_spin_audit.py) check tilt reliability, ablations and memory. The [audit](../guard_lab/spin_audit.py) verifies every post-probe warning against the first prediction in a fresh replay of the actual suffix. The [timing checks](../guard_lab/spin_timing.py) compare against measured peak tilt and the clock used for the inherited angular momentum profiles.
