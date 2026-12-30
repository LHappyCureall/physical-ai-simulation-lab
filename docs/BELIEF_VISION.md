# V149 · How much can a camera correction be trusted?

[Estimator](../belief_lab/vision.py) · [Training](../belief_lab/vision_fit.py) · [Historical evaluation](../reference/belief/vision/fit.json) · [Weights](../reference/belief/vision/weights.npz)

In the [V148 repeat study](REPEAT_RESULTS.md), each pair of full-policy trials shared a reconstructed probe. All 12 pairs agreed on pass or fail, yet a difference in the rendered observations preceded or coincided with a difference in the control request. V149 measures that noise and tests a recursive estimate of each object's tabletop pose.

## Learning from repeated views

The historical training set contains 108 full-policy runs each from V140 and V144 plus the two independent executions of the full policy on each of 12 V148 control layouts. The V148 paired panel contributes 108 separate full-policy recordings for evaluation only. The [source list](../reference/belief/vision/fit.json) includes every NPZ digest. No V152 evaluation record enters the fit.

To estimate repeat noise, the trainer matches the physics tick and requires equal positions, orientations and velocities for all three bodies. It then compares only rows visible in both executions. This leaves 144 paired object estimates with a mean XY separation of **0.050 mm**. Half the mean squared difference per coordinate, clipped at 0.4 mm before squaring, sets a lower bound on the estimated measurement variance. The half factor assumes independent, equally noisy views of a fixed state. Correlated rendering errors can make this bound optimistic.

The trainer also compares registered poses to the physical state at the same tick. A robust linear model predicts the two XY bias components from the measured pose, the pre-stroke observation and whether the arm is descending. The 18 features include the measured face normal, height change, position and small displacements from the anchor. The normal helps distinguish noisy oblique fits. It cannot uniquely identify the camera. Five weighted ridge solves reduce the influence of residuals over 0.45 mm. Four diagonal measurement covariances split descent and servo observations by the tilt proxy. Fitting those covariances caps each residual at 1 mm. This is a model of routine registration error and does not cover rare silhouette swaps.

## Recursive update

The estimator accepts measured RGB-D pose rows, the known stroke command and the current exposure tick. Physics labels enter training and scoring only. Every new push initializes three independent XY positions, velocities and variances from the pre-stroke observation. The estimator uses millimeters and physics ticks at 240 Hz.

1. Predict motion using damped velocity with at most 16 ticks of extrapolation. Reduce its weight during lift.
2. Subtract the learned camera bias from the visible XY measurements. A larger innovation increases process variance to allow for a sudden contact. The diagonal measurement gain is the predicted variance divided by the sum of predicted and measurement variances.
3. Bound the smoothing displacement to 0.45 mm and the total change to 0.80 mm per axis. For small attitude changes under slow motion, blend quaternions on a common hemisphere and renormalize.
4. Keep absent rows missing. The estimator carries the previous state forward with growing uncertainty and uses the measured time gap when a body reappears.

During descent the anchored update affects only XY shifts smaller than 1.2 mm. Missing observations and shifts over the inherited 4 mm stale-state threshold pass through unchanged. This preserves the larger clearance for hidden bodies and the measured stale-state veto. During servoing the monitor reports the largest square root of the summed XY variances, the largest applied XY shift and the number of missing bodies. The uncertainty estimate has no guaranteed coverage level.

## Held-out V148 paired layouts replayed offline

Each row below counts visible **object observations**, including repeated measurements of the same body within a stroke. Errors are Euclidean distances in the table plane.

| Observation subset | Samples | Raw mean | Estimated mean | Raw P95 | Estimated P95 |
|---|---:|---:|---:|---:|---:|
| Descent | 844 | 0.237 mm | 0.058 mm | 0.648 mm | 0.185 mm |
| Push and lift | 6,299 | 0.273 mm | 0.111 mm | 0.674 mm | 0.349 mm |
| More than 2 mm from the observed stroke start | 2,643 | 0.292 mm | 0.141 mm | 0.702 mm | 0.363 mm |
| Within 2 mm of the observed stroke start | 3,656 | 0.258 mm | 0.090 mm | 0.652 mm | 0.323 mm |

The last two groups use physical position for scoring only. The raw stream had 26 missing descent rows and 1,996 missing servo rows. Neither enters visible-pose error counts. Visibility stayed unchanged. Two servo rows still exceeded 2 mm and one orientation error still exceeded 30°. Mean servo orientation error rose slightly from 0.1094° to 0.1098°. Large apparent turns remain visible to the controller.

These estimates come from processing the recorded observations in time order. They establish a change in pose error on fixed observations. Testing whether the updated controller succeeds more often requires new closed-loop execution.

## Reproduce the fit

Use the [analysis environment](../CONTRIBUTING.md) from the repository root. The default trainer recalculates coefficients and evidence, then checks them against the published files.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m belief_lab.vision_fit
python -B -m unittest discover -s tests -p test_belief_vision.py
```
