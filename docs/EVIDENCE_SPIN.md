# V163 · Which pushes warrant another look?

[Forecaster](../evidence_lab/spin.py) · [CPU training](../evidence_lab/spin_fit.py) · [Weights](../reference/evidence/world/weights.npz) · [Historical scores](../reference/evidence/world/fit.json) · [Restart analysis](../evidence_lab/spin_refresh.py)

Before each push the model estimates the likelihood of a large turn or a large orientation error. On the V160 historical check it requested extra feedback for **70 of 296 pushes** and caught **45 of 49 events**. Four-push open-loop error averaged **11.34°**. A separate offline replay allowed one forecast restart and averaged **6.28°**. The open-loop goal of 10° remains unmet on this check.

## What the model can see

The model starts from the [V159 forecast](CHOICE_SPIN.md), the planned paddle path and RGB-D measurements from completed pushes. It pools measured turn, lateral slip and signed visual innovation with twice the weight for each more recent stroke. The angular momentum mixture, uncertainty and friction estimates come from the existing forecaster. A candidate's immediate decision is invariant to any commands appended to its queue.

An event is the union of two possible outcomes on the predicted step.

* The magnitude of the target's wrapped yaw change exceeds 30°. For the first step the starting yaw comes from the observed pose. Subsequent labels use consecutive measured simulation poses.
* The V159 endpoint rotation error exceeds 30° on SO(3).

Realized motion and simulation poses supply labels only. A logistic model uses 19 features to estimate the event probability. Each horizon receives a regularized intercept. The request threshold is **0.18922**. The planner receives the first-step probability and Boolean request for each candidate. Only the selected command can change the servo schedule. The earlier tail probability and interval radius retain their V159 values, so a predicted large turn can request another observation even when its predicted endpoint error is small.

A second model corrects yaw using 12 signed features. It interpolates between a regular linear response and an additional correction weighted by the event probability. Iteratively reweighted least squares uses a 4° Huber transition and ridge regularization. The correction is clipped to ±12° before applying the selected gain of 0.75. V163 keeps the V159 estimates of translation, roll, pitch and neighboring bodies.

## Separating learning from evaluation

All suffixes of a layout stay together, including both arms where available. Counts include only layouts with issued post-probe commands. The [historical archive](../reference/choice/world/calibration.json) links the preceding releases.

| Source | Role | Layouts | 1 step | 2 steps | 3 steps | 4 steps |
|---|---|---:|---:|---:|---:|---:|
| Through V148 | Fit the event detector | 2,565 | 8,728 | 5,517 | 2,783 | 1,036 |
| V152 | Fit the intercepts and angular correction | 108 | 604 | 388 | 210 | 84 |
| V156 | Choose the gain and request threshold | 108 | 600 | 384 | 207 | 80 |
| V160 full arm | Historical check | 108 | 296 | 188 | 92 | 33 |

In development, fitting the correction across the parent model's training period led V156 validation to choose zero gain. Restricting the correction to V152 gave a better validation score. V152 had also served for V159 calibration. The final gain minimizes the mean of four horizon losses, each equal to mean SO(3) error plus a quarter of the mean excess above 30°. The 80th percentile of the 600 immediate V156 scores sets the threshold. This is a calibration target, so the request fraction can change on another release. The training script opens V160 trajectories only after fitting both models and freezing these settings.

## V160 historical check

Every model sees the same starting observation and issued commands. Each row scores all eligible suffixes at that horizon. A layout can contribute multiple shorter suffixes. The ablation removes just the probability-weighted angular term.

| Horizon | Windows | V159 | V163 | V163 without event term | Events caught | Requests |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 296 | 6.09° | 5.93° | 5.95° | 45/49 | 70 |
| 2 | 188 | 8.12° | 7.96° | 7.96° | 8/11 | 23 |
| 3 | 92 | 8.49° | 8.58° | 8.56° | 5/6 | 15 |
| 4 | 33 | 11.47° | 11.34° | 11.33° | 3/3 | 5 |

Immediate precision was 64.3% and recall was 91.8%. The detector expected 53.4 events and observed 49. At four steps the count below 10° fell from 22 to 20. Both models had three errors above 30°. The final row's three detected events use the union definition above. The small sample and mixed ablation results give limited evidence of long-horizon improvement.

## What changes after a restart?

For the 33 complete paths we compare forecasts of the **same final pose**. Starting after the probe, the policy reads only the predicted risk for each successive push in the original forecast. At the first crossing after push 2, 3 or 4, it switches once to the recorded forecast from that boundary. The new start uses the RGB-D history, property estimates and guide available at that time. The remaining issued commands stay fixed. With no crossing, the original four-step forecast stands. Every mean below includes all 33 layouts.

| Forecast policy | Mean final error |
|---|---:|
| V163 open loop | 11.34° |
| Random assignment of the same restart times within each scene, in expectation | 7.63° |
| First predicted event | 6.28° |

The policy restarted 20 paths, with 12 after push 2, four after push 3 and four after push 4. Fifteen endpoints improved and five worsened. The mean over just the triggered paths fell from 13.01° to 4.66°. The 95% paired bootstrap interval for the all-layout gain over open loop was 1.35° to 9.39°. Against randomized timing the interval was −0.92° to 4.21°, so the advantage of the trigger over equally frequent random restarts remains uncertain. The randomized control holds each scene's observed timing distribution fixed when resampling layouts.

This replay measures the value of restarting a forecast with newer information. The trajectories already contain visual feedback. Camera costs and changes in executed actions require the separate V164 closed-loop experiment. Its `noeyes` ablation keeps the nominal RGB-D schedule and suppresses the requested extra exposures.

## Reproduce

Run from the repository root in the [analysis environment](../CONTRIBUTING.md) with the native verifier available. Training uses CPU linear algebra. The default command checks the frozen checkpoint, reads the V160 recording hashes, rebuilds the forecasts and compares the historical metrics. Add `--dry` to stop before opening V160.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m evidence_lab.spin_fit
python -B -m unittest discover -s tests -p 'test_evidence_spin*.py'
```

After V164 paired scoring, `python -B -m evidence_lab.spin_rollout reference/evidence` verifies both arms against the saved evaluation. The primary four-push error is in `rollout.json` under `paired.full.reference.all.4.rotation_deg.after`. In `uncertainty.json`, `components[0].all.event` reports immediate detections, `components[0].all.servo` counts recorded extra frames and `adaptive` reports offline restarts separately.
