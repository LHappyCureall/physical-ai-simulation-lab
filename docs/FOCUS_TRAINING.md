# V131 · How likely is a large rotation error?

[Historical study](DESCENT_WORLD.md) · [Forecast code](../focus_lab/tail.py) · [Training code](../focus_lab/tail_fit.py) · [Training receipt](../reference/focus/world/fit.json) · [Weights](../reference/focus/world/weights.npz)

In V128, the V127 forecast expected 2.57 four-step errors above 30° on 33 trajectories chosen by the challenger. Nine occurred. V131 uses those records and the matched V124 runs to learn how much risk to assign to a proposed sequence. All numbers below come from historical training, tuning or calibration. The independent V132 comparison uses new layouts.

## What changes before a command?

The [V127 model](../descent_lab/spin.py) supplies the position, orientation, candidate turns, tilt probabilities and predicted angular momentum profiles. V131 reads the latest completed motion and its measured impulse. For each proposed action it combines these data with the predicted stroke, tile geometry, contact timing and changes in spin around the predicted speed peak. Its 100 inputs include the running maximum of seven features, so an earlier shock can raise risk later in the same queue. A 32-unit recurrent layer propagates a hidden state through up to four proposed pushes.

Three bounded terms contribute to a residual yaw angle. One predicts the signed endpoint error directly. A second accumulates signed increments. The third accumulates the predicted contact lever arm weighted by how directly the paddle strikes the contact face. The model applies the resulting rotation about the table normal, capped at ±30°. It keeps the V127 positions, tilt estimates and three signed mixture components. The V131 point forecast adds a correction to the V127 orientation.

| Forecast horizon | Direct term | Accumulated increments | Contact lever term |
|---:|---:|---:|---:|
| 1 | 0.10 | 0 | 0.10 |
| 2 | 0.10 | 0 | 0.10 |
| 3 | 0 | 0 | 0.25 |
| 4 | 0 | 0.10 | 0.25 |

The gain search allows all three terms to be zero. It minimizes mean SO(3) error plus a penalty on error beyond 30° and the size of the correction. Each selected combination must match or improve V127 mean error on its tuning horizon.

## Training and calibration

[Window reconstruction](../focus_lab/tail_windows.py) checks input hashes and rebuilds each nominal contact trajectory from the measured prefix, the issued commands and the same physical verifier. Both arms of a matched V128 layout share one key. Overlapping windows stay with their source layout.

| Partition | Layouts | Post-probe windows | Four-step windows | What it determines |
|---|---:|---:|---:|---|
| Historical data through V116 | 1,702 | 4,715 | 580 | Recurrent network and input normalization |
| V120 and V124 | 216 | 566 | 57 | Correction gains and logistic slopes |
| Both arms in the V128 panel | 108 | 584 | 69 | Event base rates and radius calibration |

The training partition has 9,859 prediction endpoints. Of these, 204 V127 orientation errors exceeded 30° and 20 exceeded 60°. Each of 50 epochs adds 309 repeated sequences. A window receives two extra copies if any error exceeds 30° and three further copies above 60°. The heading loss uses a smooth robust penalty on circular residuals. Inverse square-root replay weights retain some extra emphasis on the hardest turns. The other losses predict a >30° event and log error magnitude with inverse replay weights. The event head also upweights positives by five. Training uses one CPU thread and seed 131039.

The reported event is a **prediction error**, measured as the shortest rotation between the forecast and measured target orientations. A large intentional turn can have low error. Each forecast is assessed against its own event label.

- **Probability.** A logistic model combines the new event score, its running maximum, V127 and V123 log odds, V127 mixture spread and the new error-scale score. The slopes are common to all horizons and constrained to be nonnegative. Tuning selected zero weight for the instantaneous event score but a positive weight for its running maximum. V128 updates just the four intercepts with a penalty toward their tuning values.
- **Radius.** The predicted scale blends V127 scale with the new log-scale output. For each horizon the calibrator keeps the largest standardized error over all windows and both arms for each physical layout. The nominal 90% radius uses the corresponding finite-sample order statistic. Only 44 distinct V128 layouts contribute at four steps.

### Historical checks

| V128 calibration windows | V127 mean | V131 mean | V127 observed / expected >30° | V131 observed / expected >30° | Log loss, V127 → V131 |
|---|---:|---:|---:|---:|---:|
| 584 at one step | 6.29° | 6.22° | 15 / 10.39 | 15 / 15.26 | 0.0855 → 0.0893 |
| 368 at two steps | 9.15° | 9.08° | 31 / 18.96 | 31 / 29.94 | 0.2483 → 0.2330 |
| 177 at three steps | 11.42° | 11.56° | 17 / 14.75 | 17 / 16.04 | 0.3002 → 0.2840 |
| 69 at four steps | 18.64° | 18.68° | 16 / 6.22 | 15 / 12.95 | 0.7298 → 0.5406 |

At four steps the calibration Brier score fell from 0.2089 to 0.1793. Point accuracy did not improve on these windows. The final model expected 13.40 extreme errors on the 57 older four-step tuning windows where only six occurred. This illustrates the risk of transferring a new base rate to another controller or scene. The V128 windows were used to fit the intercepts and radii, so these figures cannot establish generalization.

## Reproduce

Use [the repository setup](../CONTRIBUTING.md), including the native contact verifier, PyTorch, SciPy and NumPy. Run from the repository root. These commands recalculate the archived arrays and the 50 training epochs and compare the results with the saved files.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_focus_tail.py'
python -B -m focus_lab.tail_windows
python -B -m focus_lab.tail_fit
```

The [tests](../tests/test_focus_tail.py) check separation by layout, recurrent memory, invariance to padding and future commands, and exact recovery of the V127 path when the V131 update is disabled. [Source records](../reference/focus/world/calibration.json) identify all 216 V128 trajectories.
