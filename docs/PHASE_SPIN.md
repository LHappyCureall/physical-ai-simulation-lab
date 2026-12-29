# V139 · Can a turn reverse before the push ends?

[Predictor](../phase_lab/spin.py) · [Training data](../phase_lab/spin_windows.py) · [Fit](../phase_lab/spin_fit.py) · [Weights](../reference/phase/world/weights.npz) · [Training record](../reference/phase/world/fit.json) · [Previous study](PIVOT_WORLD.md)

In V136, the observed pose after push two sometimes made a prediction worse. On [Low 026](../reference/pivot/paired/low/full-026.json) the error in the final orientation rose from 4.35° to 138.11°. V139 tests whether the model can limit a surprising observation's influence and anticipate sudden reversals of angular momentum.

## What counts as a reversal?

We reuse [the V135 momentum measurements](PIVOT_SPIN.md). For every executed push, the simulator records angular velocity and orientation at 240 Hz. We compute the vertical component of angular momentum at peak angular speed and again 25, 50, 75 and 100 ms later. Samples outside a stroke use the nearest tick within that stroke. A reversal requires a peak magnitude above 0.02 mN·m·s and at least one later sample of the opposite sign beyond the same threshold. This definition can miss brief reversals between samples or late turns.

V139 inherits the V135 distribution over negative, unresolved and positive peak momentum. A separate head estimates the probability of a reversal within the stroke. Two additional outputs estimate corrections to yaw conditional on a reversal or no reversal. During training we score the observed branch, the probability-weighted correction and a direct estimate against the wrapped angular residual. At inference the model only sees predicted probabilities.

## How the visual update works

A robust linear fit predicts the target's expected turn from the completed stroke's lateral motion, tool lever arm, impulse, displacement, neighbor motion and estimated material properties. The target's measured angle is withheld from this prediction. We then compare the observed RGB-D turn to the expected turn plus a decayed bias from earlier observations.

For a wrapped innovation $e$ in radians, the update is $u=e/\sqrt{1+(e/c)^2}$. Six iterations of weighted least squares on the historical fit partition set $c$ to 0.3843 radians, about 22°. The next bias is $0.55 b + 0.60 u$ where $b$ is the previous bias. The bounded update limits the effect of an extreme innovation on this new state. Earlier model stages still receive the original pose measurements. A large innovation can also indicate real motion.

The planner reconstructs the state from the completed history before every search. Padded frames leave the filter untouched. A 40-unit recurrent network uses this state to initialize a rollout over the candidate commands. V139 combines the two conditional corrections with a direct estimate, the discrepancy from the physical guide and a term that can undo part of the earlier learned correction. The endpoint adjustment is bounded to ±40°. Translation, neighboring poses and tilt predictions pass through unchanged. The planner uses only the first projected step. Its price includes angular spread and the chance of an orientation error above 30°. The logs include `reverse_prob` and `visual_gain` for each reviewed candidate. The `nospin` control restores V135 with the same observation history.

## Data and selection

The [data receipt](../reference/phase/world/calibration.json) links the V135 archive to the newly added V136 recordings. Both controllers for any layout share a partition. The step columns count eligible forecast windows, including overlapping prefixes.

| Partition | Layouts | One step | Two | Three | Four |
|---|---:|---:|---:|---:|---:|
| Through V128, neural fit | 2,026 | 5,865 | 3,731 | 1,894 | 706 |
| V132, tuning | 108 | 605 | 390 | 205 | 77 |
| V136, calibration and retention | 108 | 575 | 359 | 173 | 62 |

The training set contains 2,960 measured reversals across 12,196 endpoints. We ran 55 CPU epochs with AdamW. V132 determines the reversal temperature of 1.25 and the pooled large-error classifier. V136 updates horizon-specific intercepts and calibrates angular radii. For each horizon, the final correction weights minimize the worse of the two mean-error changes on V132 and V136 plus a penalty for drift on the fit trajectories. Both V132 and V136 influenced model selection.

| V136 development | Mean V135 | Mean V139 | Reversals observed / expected | Large V139 errors observed / expected |
|---|---:|---:|---:|---:|
| Step 1 | 5.75° | 5.61° | 128 / 130.23 | 10 / 10.74 |
| Step 2 | 8.92° | 8.37° | 78 / 80.19 | 18 / 19.27 |
| Step 3 | 12.70° | 12.46° | 33 / 34.88 | 15 / 16.23 |
| Step 4 | 16.32° | 14.30° | 9 / 11.43 | 8 / 10.09 |

The four-step mean fell from 16.47° to 15.50° on V132 but rose from 10.53° to 11.23° on the earlier training data. V132 also showed risk underestimation with 7.49 severe errors expected and 16 observed. V136's four-step mean was 14.28° without the extra visual state, 14.29° with an unrestricted innovation and 14.33° when forced to use the no-reversal branch. These changes are small compared with the two-degree difference from V135. The independent study must test the contribution of each term separately.

## Reproduce

Use the [project environment](../CONTRIBUTING.md), CPU PyTorch and the native contact verifier. From the repository root these commands rebuild the historical data, train from scratch and compare against the published records without changing them.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m phase_lab.spin_windows
python -B -m phase_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_phase_spin.py'
```

The [tests](../tests/test_phase_spin.py) check reversal thresholds, angular wrapping, bounded innovation, invalid history masking, causal prediction under command padding, release separation and exact restoration of V135.
