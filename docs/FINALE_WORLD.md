# V119 · How a push changes the spin of three bodies

[Paired results](FINALE_RESULTS.md) · [Films](FINALE_VIDEO.md) · [Forecasts](../reference/finale/rollout.json) · [Angular audit](../reference/finale/uncertainty.json)

When Franka pushes the target into a neighbor, some angular momentum can become spin of the neighbor and some can become motion of the bodies around a common point. Contact with the arm and table can change the total. V119 predicts the three components of each body's spin and the system's orbital angular momentum. The independent V120 experiments check how much of this motion the model can predict and whether it helps the final orientation.

## From recorded states to training labels

The [archive builder](../finale_lab/spin_windows.py) reads the 240 Hz physics states from earlier Isaac Sim executions. At every stroke it identifies the instant of maximum **target angular speed**. All three objects share this clock and a fixed world-space origin at the target center at that instant. At nine offsets from −100 to +100 ms in 25 ms steps, it reconstructs

$$
L_i = R_i I_i R_i^T \omega_i, \qquad
L_{\mathrm{orbit}} = \sum_i (x_i-x_*) \times m_i v_i .
$$

Here $I_i$ is the body-frame inertia. $R_i$ rotates local vectors to world coordinates. The diagnostic compares increments over the intervals 0–25, 25–50 and 50–100 ms relative to the peak. It reports target spin, the other spins plus the orbital term, and their sum. The sum is the change in angular momentum of this open system. It includes contributions from the table and the tool. These measurements cannot uniquely separate individual contact torques.

Only the **training labels and evaluation** use the recorded states, clock and true mass properties. The [online model](../finale_lab/spin.py) receives the observed RGB-D pose, commands, candidate trajectories, inferred contact properties and completed-stroke history. It predicts the profile relative to peak speed without access to the true time of that peak. Accuracy of the profile shape and accuracy of first-contact timing are distinct tests.

## What changed since V115

- **Joint angular profiles.** The [V115 model](RESERVE_WORLD.md) supplies the initial target spin and three signed hypotheses. A 72-unit hidden layer predicts 108 angular values, covering four vector quantities at nine times, plus peak tilt for each body. The target’s vertical channel predicts a residual relative to V115. Training uses an inverse hyperbolic sine transform for each component, with extra weight on vertical motion and a loss on post-peak changes.
- **Three-dimensional orientation.** The target label is the principal rotation vector of the measured orientation relative to the V115 heading. A robust regression combines predicted profile features, endpoint and per-stroke corrections, and a time integral of vertical target spin divided by estimated inertia. A learned transverse correction supplies roll and pitch. The model composes the rotation vector exponential with the reference heading and scores the shortest quaternion angle, invariant to a quaternion sign flip. Neighbor orientation outputs stay at the nominal forecast.
- **Limits of tilt prediction.** Most targets settle flat. The endpoint fit clips transverse labels to ±0.0005 radians and caps each predicted transverse correction at 0.01745 radians. The separate transient tilt outputs estimate the maximum angle during a stroke. V120 also uses a [different predictor](../finale_lab/tip.py) to score tipping risk during planning. That ranking score is not a probability.
- **Uncertainty.** A classifier estimates the chance that angular error exceeds 30°. A second head estimates error scale. A multiplier at each horizon calibrates the nominal 90% radius on the largest scaled error per layout. A radius is a forecast and offers no guarantee on a new family of scenes.

## Frozen training data

Every suffix starts after a completed stroke and stops at the last issued command. All overlapping windows from one layout remain together. The [manifest](../reference/finale/world/windows.json) lists the archived measurements and their hashes.

| Use | Source | Layouts | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---:|---:|---:|---:|---:|
| Fit profiles, corrections and risk | V56–V100 | 1,274 | 3,593 | 2,319 | 1,220 | 468 |
| Choose gains and calibrate probabilities | V104, V108, V112 | 320 | 847 | 527 | 259 | 89 |
| Calibrate radii | V116 | 108 | 275 | 167 | 72 | 23 |

The [profile network](../reference/finale/world/fit.json) trained for 26 epochs on CPU. Of 7,600 fitted endpoints, V115 missed 194 by more than 30°, including 21 by more than 60°. The heading regression assigns those groups weights of three and five respectively, equivalent to 8,030 samples before robust downweighting. Risk learning keeps the original frequencies. V115 already used some of these historical layouts. Only V120 supplies new independent trajectories.

At horizons three and four, tuning selected only the integrated correction for heading, with gain −0.10. This is a small empirical adjustment to the inherited estimate. On the 23 V116 calibration windows, mean four-step error rose from 14.68° to 14.86°. Both models had two errors over 30°. The calibrated V119 radius covered 22 of the 23. These data remain separate from the comparison below.

## Independent V120 test

For each of the 108 V120 trials, the forecasters begin at the same observed states and receive the same executed commands. They then advance without intermediate observations. This evaluates orientation conditional on the recorded commands. The physical comparison of the two control policies is a separate experiment.

![Matched orientation errors, warnings and uncertainty](../reference/finale/uncertainty.png)

| Steps | Windows | Mean V115 | Mean V119 | 95% interval for reduction | V119 P95 | Above 30°, V115 to V119 | Layouts inside radius |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 279 | 6.43° | 6.44° | [-0.07°, +0.05°] | 21.43° | 4 → 4 | 92/108 |
| 2 | 171 | 9.60° | 9.75° | [-0.30°, -0.01°] | 30.12° | 10 → 9 | 80/91 |
| 3 | 80 | 11.38° | 11.35° | [-0.20°, +0.26°] | 34.04° | 5 → 5 | 49/53 |
| 4 | 27 | 13.60° | 13.07° | [+0.16°, +0.93°] | 45.16° | 2 → 2 | 25/27 |

Each interval uses 5,000 paired bootstrap samples of whole layouts. A positive reduction favors V119. A layout counts as covered only if every eligible forecast at that horizon lies inside its radius.

**Four-step accuracy improved by 0.53° in this sample. Two-step accuracy declined by 0.15°.** Only 27 layouts used all five pushes. Of those, 15 had four-step errors below 10°. The interval for mean error was 8.13°–19.08°. The stability criterion requires at least 30 complete layouts and an upper bound below 10°. On 26 complete windows with at least two contact strokes, mean error went from 12.04° to 11.48°.

The [online checks](../finale_lab/spin_audit.py) matched 279/279 V120 warnings and 288/288 V116 warnings. V120 evaluated 126 during ranking, 139 after the cost gap settled the ranking, and 14 for a single feasible queue. The independent reconstruction compares V116 and the angular ablation to V115, the model used on those arms. Applied to the 32 complete command sequences from V116, the same comparison gave mean errors of 14.00° for V115 and 13.88° for V119. Those sequences have different states and actions from the 27 V120 sequences.

Across the four-step windows, V119 predicted 3.77 errors above 30°, with 2 observed. The mean 90% radius was 52.46°. Against the same V119 error labels, V115 and V119 warning probabilities scored 0.1097 and 0.1062 respectively on the Brier score. Lower is better. Against its own errors V115 scored 0.1097.

### How the worst four-step errors developed

| Layout | V119 error after each stroke | V115 final | V119 radius | V119 probability above 30° |
|---|---|---:|---:|---:|
| [East 023](../reference/finale/paired/east/full-023.json) | 14.40° → 50.26° → 58.97° → 62.93° | 63.11° | 41.85° | 5.6% |
| [East 010](../reference/finale/paired/east/full-010.json) | 0.73° → 15.05° → 43.32° → 54.17° | 54.01° | 37.99° | 8.3% |
| [High 007](../reference/finale/paired/high/full-007.json) | 21.41° → 20.22° → 33.57° → 24.14° | 24.67° | 56.77° | 8.8% |

Both errors above 30° exceeded the forecast radius. In East 023, restarting before push three reduced the final error to 3.02°. In East 010 that restart still left 43.01°. Waiting until push five to restart reduced it to 1.42°. These are retrospective restarts at the same endpoint.

## Can the model recover a change of spin?

![Momentum profile errors on three axes and two reversal examples](../reference/finale/momentum.png)

The model got 204 of 254 resolved target spin signs right, compared with 210 for V115. A peak is resolved when its vertical magnitude exceeds 0.02 mN·m·s. V119 detected 66 of 94 measured reversals, with 24 false alarms. The two examples show the smallest and largest one-step orientation errors among the reversals. The rest curve combines both neighbors' spin with the orbital term.

The table reports one-step angular momentum RMSE in mN·m·s over 2,504 valid time samples. Each value in parentheses is the error from predicting zero. A lower value indicates a more accurate prediction.

| Component | X | Y | Z |
|---|---:|---:|---:|
| Target | 0.00165 (0.00165) | 0.000924 (0.00092) | 0.245 (0.335) |
| First neighbor | 0.0201 (0.0201) | 0.0308 (0.0308) | 0.165 (0.187) |
| Second neighbor | 1.47e-05 (9.38e-06) | 1.38e-05 (8.25e-06) | 0.0266 (0.0314) |
| Orbital | 0.228 (0.234) | 0.0874 (0.187) | 0.37 (0.409) |

Peak inclination estimates have a pronounced limitation. The largest measured angles for the target and two neighbors were 0.0764°, 16°, 6.38e-05°. The corresponding maxima of predicted inclinations were 0.0217°, 0.00319°, 0.000503°. These maxima can occur on different strokes.

In [East 002](../reference/finale/paired/east/full-002.json), the first neighbor reached 15.99° on push three. The angular network estimated 0.0021°. In [East 022](../reference/finale/paired/east/full-022.json), it estimated 0.0024° for a measured 8.07° on push four. The separate controller guard produced scores of 0.441 and 0.424. Both exceeded the 0.15 trigger for faster feedback. Neither of these scores measures tilt in degrees.

## Which updates change the final error?

![Same endpoints after later starts and angular model ablations](../reference/finale/refresh.png)

Restarting before pushes two through five gave mean endpoint errors of **13.07°, 8.29°, 6.63°, 3.21°** on the same 27 endpoints. These restarts combine shorter forecasts and later RGB-D observations. Only the first value is a four-step forecast.

The [direct control](../reference/finale/world/direct.json) refits the orientation head without the joint profile features or integral. It retains the V115 inputs. The other [diagnostics](../finale_lab/spin_timing.py) modify inference on the same four commands. The last row uses recorded angular momentum in place of the forecasts and keeps the fitted gains unchanged. This diagnostic can reveal sensitivity to profile errors, but cannot serve as a performance bound.

| Fixed-command comparison | Four-step mean | 95% interval for reduction with V119 |
|---|---:|---:|
| Direct control | 13.60° | [+0.16°, +0.93°] |
| Omit completed history | 13.26° | [-0.17°, +0.55°] |
| Zero the spin observer | 13.14° | [-0.06°, +0.22°] |
| Zero neighbor and orbital inputs to the angle head | 13.07° | Both bounds within 10⁻⁶° of zero |
| Omit the spin integral | 13.60° | [+0.16°, +0.93°] |
| Omit transverse correction | 13.07° | Both bounds within 10⁻⁶° of zero |
| Substitute measured profiles offline | 14.52° | [+0.81°, +2.12°] |

The four-step difference comes from the integrated target correction. The tuned direct and incremental gains were zero at that horizon. Removing the separate neighbor and orbital channels from the angle head had less than 10⁻⁶° of effect there. At shorter horizons their effect changed sign. Mean one-step error was 6.41° without them and 6.44° with them, while the two-step means were 9.79° and 9.75°. This comparison leaves the shared profile network and inherited V115 inputs in place.

Substitution of measured angular profiles increased the four-step error to 14.52°. The fitted gain appears to compensate for properties of the predicted curves. Accurate momentum measurements alone did not fix the orientation mapping. A useful next test would refit the mapping with held-out profile predictions and evaluate the rare tipping cases in their own physical trials.

## Inspect a case

In the [audit JSON](../reference/finale/uncertainty.json), `timing.rows[i].steps[j]` gives one prediction made immediately before a post-probe action. The first entry describes push two. `timing.four_steps` instead keeps a single forecast from before push two through the final push.

- `angular` and `angular_measured` have shape 9 × 4 × 3 in mN·m·s. The middle index runs over target, first neighbor, second neighbor and the combined orbital component. The last index is world X, Y, Z. The vertical target series also appears as `profile`.
- `profile_valid` identifies actual recorded instants. Training uses the nearest boundary sample outside a stroke. The component and impulse tables omit such clipped samples. `complete` marks full post-peak coverage. `profile_complete` requires both sides of the peak.
- `tilt` and `tilt_measured` hold the three peak inclinations in degrees. `quaternion` uses XYZW order. `mode_prob` and `mode_profile` describe the three hypotheses inherited from V115 before applying the V119 correction.
- `alternatives.oracle_angular` substitutes measurements from the future in an offline diagnostic. The model selection, controller, figures of online performance and deployment checks use causal forecasts.

## Reproduce

Use a CPU PyTorch environment and the native verifier described in the [contribution guide](../CONTRIBUTING.md). From the repository root run

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -m finale_lab.spin_windows
python -m finale_lab.spin_fit
python -m unittest discover -s tests -p 'test_finale_spin*.py'
python -m finale_lab.spin_audit --figure runs/v119-uncertainty.png --refresh-figure runs/v119-refresh.png --momentum-figure runs/v119-momentum.png
```

The commands compare rebuilt data, checkpoints and measurements with the published artifacts. Use `--publish` only when creating new files in empty output locations. Rebuild the [command forecasts](../finale_lab/score_rollout.py) before publishing a fresh audit.

The [model tests](../tests/test_finale_spin.py) check quaternion composition, impulse balance, disjoint splits, batch equivalence and prefix causality. The [audit tests](../tests/test_finale_spin_audit.py) verify missing observations, clipping, oracle isolation and the separation of intrinsic and orbital momentum.
