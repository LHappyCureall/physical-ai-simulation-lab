# V148 · Can a contact patch predict the next turn?

[Forecast code](../repeat_lab/spin.py) · [Training record](../reference/repeat/world/fit.json) · [Paired forecasts](../reference/repeat/rollout.json) · [Reversal and refresh audit](../reference/repeat/uncertainty.json)

A push across the left edge of an irregular piece can rotate it in the opposite direction from a push across its right edge. Slight changes to the approach can also bring several tiles into contact together. V148 estimates the patch of tiles touched by the tool, then learns a signed correction to [V142](BRAKE_SPIN.md).

![V142 and V148 on matched commands, split by horizon, scene and complete sequence](../reference/repeat/spin.png)

## What the held-out test measures

The primary comparison uses the commands actually issued by the V148 controller. For each recorded start, both models receive the same RGB-D pose, history of completed pushes, registered tile geometry, property estimates, nominal trajectory and upcoming commands. The nominal trajectory comes from a fresh run of the contact solver. The two models receive no later observations or future servo corrections. The [evaluator](../repeat_lab/spin_rollout.py) checks the first-step risk and angular radius against the proposal that passed the visual approach check. It also evaluates both models on the commands issued by V144 as a separate sensitivity check.

The four-step population contains only layouts where Franka executed **all five pushes including the probe**. The endpoint error is the shortest SO(3) angle between predicted and simulated target orientations. The forecast corrects yaw alone. Large errors from tilt can remain. The promotion test requires at least 30 complete sequences and a 95% upper bound on the mean below 10°. Each of 5,000 bootstrap draws resamples layouts within each of four scenes, preserving the paired predictions and overlapping windows. Shorter forecasts after restarting from later images have their own denominators.

The following command reads the published metrics without running a simulator.

```python
import json
from pathlib import Path

root = Path("reference/repeat")
report = json.loads((root / "rollout.json").read_text())
for arm in ("full", "v144"):
    for h, row in report["paired"][arm]["reference"]["all"].items():
        if row["windows"]:
            r = row["rotation_deg"]
            print(arm, h, row["windows"], r["before"], r["after"], r["ci95"])
print(report["targets"])
```

Each row gives the controller, horizon, count, V142 and V148 mean error in degrees and the paired interval for the reduction. A negative reduction means the new model had a larger error. The uncertainty file separates the High scene and final-stroke reversals. Those subsets can be small. They share layouts with the main test.

## How the model changes a prediction

1. Project the oriented target tiles and the tool onto axes along and across the nominal push. Soft weights favor early contact with overlapping tiles. Compute signed lever arms, overlap, depth and asymmetry. The physical collision verifier still decides feasibility.
2. Add the latest measured turn and slip, the estimated friction regime, momentum hypotheses and reversal probabilities from V142. Four independently initialized recurrent networks process the sequence using shared weights for the original features and their reflections. Flipping the signed features flips the learned yaw correction and preserves the event logits. This symmetry applies to the residual network. The underlying robot and contact solver have their own geometry.
3. Combine an accumulated per-push correction with a direct endpoint correction. Average over the four networks and apply the tuned gain of 0.25, clipping the correction to ±35°. Estimate a radius from the V142 radius and ensemble disagreement, with horizon-dependent scaling.
4. Train auxiliary outputs for momentum reversal and the probability of a V142 error exceeding 30°. Tuning assigned half the reversal probability to the ensemble. It assigned zero weight to the new severe-error logit, so V148 retains the V142 logit with a separate fitted offset per horizon. Calibration can still drift with scene changes.

Online planning evaluates only the first action of each feasible candidate. The planner receives the risk and radius for this first action. The longer predictions in the figure measure open-loop behavior on recorded actions. In the physical `nospin` control the entire angular forecast reverts to V142.

## What training showed

The [window archive](../reference/repeat/world/calibration.json) groups both controllers and all suffixes from a single layout together. The recurrent networks trained on 7,045 suffixes from 2,242 historical layouts through V136. Training gives High-scene cases 1.5 times the weight of other cases. The scene label is unavailable at inference. V140 supplied 537 tuning suffixes and guided the choice of 72 epochs after comparisons at 4, 8, 12, 16, 24, 36, 48 and 72 epochs. The V144 archive supplied 564 diagnostic suffixes. No V148 qualification, paired or ablation measurements entered training or calibration.

| Historical four-step sample | Windows | V142 mean | V148 mean |
|---|---:|---:|---:|
| Training | 845 | 11.84° | 9.42° |
| V140 tuning | 63 | 15.24° | 14.99° |
| V144 both policies | 57 | 14.04° | 14.17° |
| V144 High scene | 21 | 12.49° | 12.24° |
| V144 reversal on the last push | 12 | 8.05° | 8.45° |

The training improvement shrank substantially on V140. On V144, 28 of 57 errors fell below 10° versus 25 before, yet the mean increased. These historical checks show why an independent test and an uncertainty bound matter.

## Reproduce

Use the [analysis environment](../CONTRIBUTING.md) with the native verifier. The commands below compare results to the published files. The final command requires the recorded paired test and its score table.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m unittest discover -s tests -p 'test_repeat_spin.py'
python -B -m repeat_lab.spin_windows
python -B -m repeat_lab.spin_fit
python -B -m repeat_lab.spin_rollout reference/repeat
```

For a freshly scored paired run, pass the new directory to `repeat_lab.spin_rollout` and add `--publish`. It writes the matched forecasts, diagnostics and figure once in that directory.
