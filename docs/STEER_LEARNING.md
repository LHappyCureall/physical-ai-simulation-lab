# V43 · Which poses still leave a way to finish?

[Training code](../steer_lab/viability_fit.py) · [Online inference](../steer_lab/viability.py) · [Source index](../reference/steer/learning/records.json) · [Samples](../reference/steer/learning/samples.npz) · [Checkpoint](../reference/steer/learning/weights.npz) · [Scores](../reference/steer/learning/scores.json)

**On 32 held-out layouts, adding shape and orientation features reduced the Brier score from 0.2182 to 0.1294.** The model estimates how often the historical controllers finished successfully from a given pose and push budget. An unfavorable score can reflect the behavior of those controllers even when a different maneuver could still succeed. The separate robot trials measure what happens when a planner uses this estimate to choose a new action.

## From executions to labels

We used all 168 [V40](HORIZON.md) executions and the 208 [V42 paired](REFINE_PROTOCOL.md) executions. Each state after a completed push, including the common probe, can contribute one sample if there is at least one push left. Eligible states have a complete pose estimate, a target outside the 10 mm XY tolerance, and both neighbors within 20 mm of their respective settled centers. Any earlier physical excursion beyond 20 mm excludes subsequent states. An early stop with no feasible continuation can still contribute a failure label.

Each eligible state receives its own episode's final joint outcome. A positive label requires a final goal miss of at most 10 mm and a peak neighbor displacement of at most 20 mm over all 240 Hz physics ticks. Simulator state supplies the outcome and the check on earlier violations. Feature construction sees only the current and starting RGB-D poses, the scanned tile geometry, the goal and the remaining push count.

| Partition | Layouts | Executions | Successful executions | Eligible states | Positive states |
|---|---:|---:|---:|---:|---:|
| Train | 160 | 264 | 100 | 912 | 335 |
| Validation | 32 | 48 | 18 | 173 | 61 |
| Historical test | 32 | 64 | 26 | 220 | 81 |

The split keeps all policies and all intermediate states from a reset together. Within each friction group, V40 contributes its original paired set and the first 40 extension cases to training, the last eight extension cases to validation and its separate reserve study to the test. V42 contributes cases 0–33, 34–41 and 42–51 to training, validation and testing respectively. The builder checks for repeated reset-and-goal tuples. This evaluates a new fit on archived layouts from familiar shape families. No V44 trials entered the fit.

## Geometry and remaining motion

The four-feature baseline uses goal distance, maximum current neighbor displacement, remaining pushes and distance per remaining push. The 22-feature model also measures signed and transverse goal errors, available neighbor travel, relative yaw and shape clearance.

For each candidate pose the model takes the neighbor nearest the goal. It places a copy of the target footprint 7 mm from the goal center on the side away from that neighbor. The copy retains the predicted yaw. Four separating axes for each pair of square tiles give a signed clearance. A second test projects both shapes onto the line between the goal and the neighbor. A negative projected gap can become positive if the neighbor moves outward within its remaining displacement allowance. These are geometric features, with the following limitations.

* A single offset and a single close neighbor approximate one possible finish. Both neighbors still enter the measured displacement criterion and the planner's physical checks.
* The overlap feature sums projected penetration depths over a fixed seven-slot neighbor representation with repeated edge tiles for shorter shapes. Its units are metres. It does not measure physical overlap area.
* A pose alone cannot detect an earlier excursion that recovered. The model conditions on no previous breach. The independent physical score retains any excursion.

Both models use logistic regression. Training-set feature means and standard deviations define a normalization clipped at four standard deviations. We minimize the sum of logistic losses plus half the selected penalty times the squared slope norm. The intercept is unpenalized. We select among penalties 1, 4, 16 and 64 by validation Brier score, then select the best model by that same validation criterion. Penalties 1 and 16 won for the baseline and geometry respectively. The released geometry checkpoint uses the training partition alone.

## Prediction checks

| Historical test | Basic | Geometry |
|---|---:|---:|
| Brier score, lower is better | 0.21819 | 0.12942 |
| ROC AUC, higher is better | 0.64198 | 0.88196 |
| Mean predicted success | 38.41% | 36.50% |
| Observed state-weighted success | 36.82% | 36.82% |

The paired Brier reduction is 0.08877 with a 95% percentile interval of 0.05320–0.12460 from 5,000 bootstrap draws of entire layouts with seed 43084. Scores weight eligible states equally. The interval keeps all policies and repeated states within a sampled layout together. The 220 state examples come from 32 independent layouts.

A separate breakdown by remaining budget checks whether an advantage is present immediately after the probe. The four rows come from the same checkpoint, with no refitting by stage.

| Remaining pushes | Eligible states | Baseline Brier | Geometry Brier |
|---|---:|---:|---:|
| 4 | 64 | 0.23825 | 0.16086 |
| 3 | 63 | 0.24165 | 0.14526 |
| 2 | 52 | 0.20851 | 0.11645 |
| 1 | 41 | 0.16310 | 0.07248 |

At inference, the planner can supply a batch of hypothetical poses. A current displacement above 20 mm receives zero, a legal goal hit receives one and a miss with no remaining pushes receives zero. Other states use the fitted probability. These terminal rules do not contribute to the held-out predictive scores. The input distribution can shift when predicted poses replace measured ones.

## Reproduce

Run from the repository root with the earlier reference recordings present. The first command hashes the recordings, recovers the shapes from the canonical RGB-D scans, rebuilds the examples, refits both models and verifies the saved artifacts. The second command includes a test that flips all test labels and checks that the chosen checkpoint stays fixed.

```powershell
python -m steer_lab.viability_fit reference/steer/learning
python -m unittest discover -s tests -p test_steer_viability.py
```

To generate a fresh copy, pass an unused destination such as `runs/viability-new` and add `--publish`. The following optional check reconstructs the budget breakdown.

```python
import numpy as np
from steer_lab import viability as net, viability_fit as fit

with np.load(net.DEFAULT.parent/'samples.npz') as d:
    x, y, split, stroke = (d[k] for k in ('x', 'y', 'part', 'stroke'))
base = fit.fit(x[split == 0], y[split == 0], len(net.BASIC), 1.)
model = net.load()
for k in range(1, 5):
    ix = (split == 2) & (stroke == k)
    print(5-k, ix.sum(), *(fit.metrics(y[ix], net.estimate(m, x[ix]))['brier']
                          for m in (base, model)))
```
