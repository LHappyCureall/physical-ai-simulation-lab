# V167 · Can a memory of extreme turns improve four-push forecasts?

[Model](../carry_lab/spin.py) · [Fit and validation](../carry_lab/spin_fit.py) · [Checkpoint](../reference/carry/world/weights.npz) · [Measured results](../reference/carry/world/fit.json) · [Online state reconstruction](../carry_lab/rebuild.py)

On 54 complete V164 paths kept out of V167 fitting, the mean four-step SO(3) error fell from **13.77° to 12.85°**. The paired 95% interval for the improvement was 0.16° to 1.71°. The P95 error rose from 34.79° to 36.31°. Four errors remained above 30°, and 31 of 54 were below 10°. The model improved the average on this recording set. The long-horizon target remains open.

## What the memory stores

Every entry has a short description of the predicted contact, a signed yaw residual and an extreme-event label. An extreme event is a target turn exceeding 30° in absolute yaw or a V159 orientation error exceeding 30°. Keeping the [V163 event definition](EVIDENCE_SPIN.md) lets us compare the camera requests. The residual is the measured yaw minus the V163 yaw, wrapped and clipped to ±18°. Only the labels use realized motion.

The archive contains both controllers from V152 and V156. For each horizon, each layout has total weight one across both arms and all eligible suffixes. These windows overlap and must stay together for training and evaluation.

| Horizon | Memory entries | Extreme events |
|---|---:|---:|
| One | 1,204 | 213 |
| Two | 772 | 80 |
| Three | 417 | 58 |
| Four | 164 | 32 |
| Total | 2,557 | 383 |

The 19 query features use the current observation, the proposed command prefix and V163 predictions. They include the paddle lever, progress, friction estimate, angular disagreement, predicted risk and risk-weighted summaries of preceding predicted turns. A separate visual history uses only completed pushes and weights newer observations more strongly. At a given step, appending more commands leaves the prediction unchanged.

## How retrieval changes a forecast

The model compares the query to stored contacts using Gaussian weights and a reflected copy of each contact. Reflection preserves the event and reverses the residual. The sum of the weights determines local support. Adding one unit of zero correction shrinks the result for unfamiliar contacts. Separate reads from the ordinary and extreme contacts let us remove just the latter contribution in the ablation.

The yaw adjustment grows with elapsed forecast depth, from one quarter of the fitted gain on the first step to the full gain on the fourth. It cannot exceed 18° at any step. We rotate the V163 target quaternion about the world vertical and keep its other predicted positions, other bodies and angular intervals.

V160 provided 296 immediate and 33 complete four-step development examples. We compared kernel bandwidths and gains using mean SO(3) error plus a quarter of the excess above 30°. The four-step horizon received twice the weight of each shorter horizon. A development run with the same gain at every depth hurt short forecasts, so we added the ramp and widened the gain grid before opening V164. The selected bandwidth was 1.8. Both gains reached the grid maximum of 3.0, so the fitted model weights event and ordinary residuals equally.

The V163 event probability receives a correction toward the retrieved event frequency. Its mixing coefficient of 0.125 is multiplied by local support. The 80th percentile of V160 immediate scores set a request threshold of 0.27772. Only the selected contact can request extra camera frames. The V168 controller also reads memory risk and support when guarding an occluded neighbor's estimated displacement.

## Historical check on V164

V164 supplied 108 layouts after fitting. Both orientation models received the same initial observation and the same future command sequence, with no later observations in the open-loop comparison. Errors are measured against the final quaternion at each horizon. The ablation zeros the extreme residual contribution while keeping all other memory weights and normalization fixed.

| Steps | Windows | V163 | V167 | V167 without extreme residuals | Events detected | Requests |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 325 | 4.92° | 5.00° | 4.96° | 41/47 | 52 |
| 2 | 217 | 8.23° | 8.14° | 8.12° | 7/14 | 16 |
| 3 | 123 | 10.85° | 10.34° | 10.28° | 2/13 | 8 |
| 4 | 54 | 13.77° | 12.85° | 13.06° | 1/5 | 2 |

The immediate detector caught 41 of 47 events, down from 44 with V163. It requested 52 refreshes, down from 57. These are replayed decisions. V164 physically executed its own policy. The separate V168 experiment checks live camera requests, state reconstruction and motion.

Allowing **one later observation** for an offline restart reduced the overall endpoint error to 7.89°. Thirty of the 54 paths restarted. Twenty-one improved and nine worsened. The expected error under random timing with matching restart frequencies per scene was 9.01°. The paired interval for the timing advantage ranged from −0.66° to 2.88°, so the benefit of this particular trigger remains uncertain.

## Reproduction

Run from the repository root in the [analysis environment](../CONTRIBUTING.md). The default command rebuilds the memory, recalibrates it, verifies the earlier input hashes and reproduces the held-out metrics. Use `--dry` for development only, stopping before the historical V164 panel.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m carry_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_carry_spin*.py'
```

To check the four-step comparison directly from the recordings, run the following Python code. It pairs outcomes by layout, then resamples complete layouts within scenes using the same 5,000 draws as the experiment.

```python
import json
import numpy as np
from pathlib import Path
from anchor_lab.spin_timing import comparison
from refine_lab.score_metrics import indices

def load(path):
    return json.loads(Path(path).read_bytes())

before = load('reference/evidence/uncertainty.json')['adaptive']['rows']
after = load('reference/carry/world/fit.json')['historical']['adaptive']['rows']
cases = load('reference/evidence/rollout.json')['paired']['full']['cases']
keys = ('split', 'case', 'index')
assert all(all(x[k] == y[k] for k in keys) for x, y in zip(before, after, strict=True))
values = [np.array([r['open_deg'] for r in rows]) for rows in (before, after)]
print(comparison([r['index'] for r in before], *values, indices(cases)))
print('P95', np.percentile(values, 95, axis=1))
```

The [V168 audit](../carry_lab/spin_rollout.py) checks retrieved probabilities, angular corrections and camera requests against issued commands. Run `python -B -m carry_lab.spin_rollout reference/carry` after V168 scoring to verify its stored forecasts and diagnostics.
