# V16 · One world model for unfamiliar shapes and robot pushes

[Watch the simulated Franka](../reference/unified/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/unified/replay.html) · [Protocol](UNIFIED_PROTOCOL.md) · [Training trace](../reference/unified/model/train.json) · [Scorecards](../reference/unified/scores/) · [中文](README.zh-CN.md)

**When should the arm keep its previous plan?** Over 12 layouts, always replanning after a push left the target farther away than planning once in seven cases. Requiring a predicted gain before changing course reduced that count to five. The worst regression grew. The sample is too small to conclude that either closed-loop policy reliably beats a fixed queue.

**What stops rotation drift?** Moving from one to five RGB-D observations per second cut mean angular error over 24 seconds from 20.83° to 10.99°. Simply holding the latest measured angle did even better at 9.20°. That finding prompted a [separate test of short-term angular motion](#a-follow-up-on-rotation).

![Franka and the three policy results, with position and rotation forecasts on two held-out shape sets](../reference/unified/results.png)

## What changed from V15

[V15](POSE.md) used known templates, coordinate-colored surfaces for tumbling, and different networks for free motion and robot actions. V16 uses one **102,994-parameter GRU** with a shared encoder and SE(3) decoder. We train it jointly on external forces and paddle strokes. The [same weights](../reference/unified/model/weights.npz) run inside the robot planner and the free-motion evaluation. The [checkpoint, cameras, controllers and protocol](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/902715f1b253732bd1e8477799e79a2fb594c690) were published before recording the primary tests.

| Split | Shapes | Free motion | Kinematic strokes |
| --- | --- | ---: | ---: |
| Training | 62 geometries sampled in triples | 2,304 × 12 s | 9,216 × 1 s |
| Validation | 3 more | 96 × 12 s | 288 × 1 s |
| Primary test and robot | 3 more | 128 × 12 s | 288 × 1 s |
| Long test | 3 more | 8 × 24 s | — |

All 71 [shapes](../unified_lab/shapes.py) are connected, asymmetric sets of five to seven tiles, each 26 mm square and 32 mm tall. Rotations and reflections of one footprint belong to the same group. A single body can tumble freely in three dimensions. Paint identifies the yellow, red and green bodies with fixed masses of 165, 195 and 220 g. The evaluation concerns previously unseen footprints within this family. Thickness, tile pitch, color order, material and camera calibration are known.

### What the camera sees

![A single overhead frame of the three uniformly painted test shapes before the robot trials](../reference/unified/robot/scan.png)

The [observer](../unified_lab/vision.py) infers tile occupancy from an isolated, upright zero-yaw scan. It receives no test mesh or vertex labels. All three recovered footprints in the robot scan matched the physical tile centers exactly. The calibrated overhead camera registers nearly upright pieces from a fitted plane and silhouette. For tumbling, the solver also considers flipped faces and different assignments of the observed surface axes. It compares the first ray hits of the scanned compound to depth measurements.

The robot camera operates inside the running simulation. Free-motion observations are RTX renders of recorded trajectories. The latter use a timing strip outside the cropped images solely for checking frame synchronization. The object surfaces have uniform paint. No timing pixels enter the estimator. The [camera archives](../reference/unified/data/atlas.json) store non-background pixels losslessly with calibration and per-frame offsets. No learned image encoder or hardware camera was tested.

### What the predictor receives

The [world model](../unified_lab/model.py) consumes the three body states, footprint support values and second moments. Body state includes position, two rotation rows, linear velocity and angular velocity. For free motion it receives the prescribed impulse of each 100 ms block up to the prediction time. For pushing it starts from a settled scene with the target as XY origin and receives the stroke plus gaps along the paddle's path. Both tasks use the same recurrent cells and decode 3D displacements and rotation vectors composed onto the starting orientation. Output scales and the encoding of controls depend on the task.

On an RTX 4090, [training](../unified_lab/train.py) used 60,000 AdamW updates in PyTorch 2.11. Each step includes 48 free-motion windows and 128 strokes. Half of each motion batch starts at time zero. The other half uses random starting points to train state refresh. We selected step 6,000 on the validation score of 168.41, computed as position error in mm plus 0.6 times angle in degrees plus four times target endpoint error in mm. Validation worsened to 182.00 at step 60,000. RGB-D enters at inference. Training supervision comes from the simulator.

## Robot decisions

[![The simulated Panda pushes the yellow target with its wrist paddle](../reference/unified/launch.jpg)](../reference/unified/franka.mp4)

A [beam search](../unified_lab/planner.py) evaluates up to 270 strokes per state and keeps eight sequences per depth. The cost considers intermediate progress, target position, neighboring motion and contact offset. The target is a final XY centroid location. The arm follows joint targets at 240 Hz, then parks for a fresh 640 × 360 RGB-D image. In all 108 executed pushes, the simulated hand contacted the target. No observation loss or early stop occurred. The observer recovered 432 of 432 poses, averaging 0.070 mm and 0.046° in the clean tabletop setting.

* **Plan once** executes the initial queue of three commands.
* **Replan** executes one command and recomputes the remaining queue after each observation.
* **Guarded** also scores the previous queue. It tests the current pose and six alternatives with ±3 mm target offsets along X or Y, or ±0.09 rad yaw. A new plan must improve the weighted risk by more than 6.35 mm with two pushes left, or 3.175 mm with one left. These margins use the validation endpoint error. The policy retained 12 of 24 immediate commands from the previous queue.

| [All twelve paired layouts](../reference/unified/scores/robot.json) | Plan once | Replan | Guarded |
| --- | ---: | ---: | ---: |
| Mean final miss | 13.36 mm | 12.44 mm | **11.33 mm** |
| Median final miss | 12.47 mm | **11.16 mm** | 11.90 mm |
| Within 10 mm | 4 | **5** | 4 |
| Within 20 mm | 9 | 11 | 11 |
| Farther than plan once | — | 7 | 5 |
| Farther by more than 5 mm | — | 4 | 2 |
| Worst increase over plan once | — | 8.47 mm | 10.78 mm |
| Strokes with inter-object contact | 10 / 36 | 11 / 36 | 10 / 36 |

The guarded mean improvement over planning once was **2.02 mm**, with a paired 95% bootstrap interval of **−2.17 to 6.72 mm**. Against ordinary replanning, guarded won six and lost six. Its mean improvement was 1.10 mm with interval −1.02 to 3.46 mm. Both intervals include zero. Twelve layouts share the same test triple. All three use the initial image to plan, but separate simulations are not identical. The two replanning policies matched first commands in every layout. In layout 06 the fixed policy chose a different first command. Restricting to the other eleven gives mean misses of 13.04, 12.97 and 11.38 mm respectively. All twelve contribute to the main scores.

**Layout 07** shows the intended behavior. The [guarded controller](../reference/unified/robot/guarded-007.json) predicted only 2.54 mm improvement after the first push and kept its second command. After the second it predicted 5.08 mm improvement and changed the final stroke. It finished 5.53 mm from the goal, compared with 14.89 mm for ordinary replanning and 9.31 mm for the fixed plan.

**Layout 10** shows the risk. The [controller](../reference/unified/robot/guarded-010.json) predicted a 9.50 mm improvement and replaced its second stroke. It finished 11.71 mm away. The [fixed queue](../reference/unified/robot/open-010.json) achieved 0.93 mm. The perturbation test samples small pose errors. It cannot guarantee a better result when the motion model misjudges contact.

On [288 independent kinematic strokes](../reference/unified/scores/paddle.json) the shared model predicted the target's one-second pose to 6.35 mm and 9.04° on average. Using a cyclically shifted command gave 32.32 mm and 18.30°. Holding the initial pose gave 59.51 mm and 20.08°. These measure one-step predictions. The robot table measures the achieved goal after three physical strokes in simulation.

## Collisions and angular drift

All free-motion methods start with measured simulator poses and velocities. The model predicts all three rigid transforms at 10 Hz. External forces are prescribed. We measure centroid distance and the shortest rotation angle. We project the oriented shapes against the floor and walls, leaving angles unchanged. This does not resolve inter-object overlap. In the full [128-world test](../reference/unified/scores/test.json), projected open prediction averaged 87.48 mm and 95.90°. Before projection it averaged 85.20 mm and 95.90°. Simply keeping the initial pose gave 284.89 mm and 102.66°.

A new impact requires a pair impulse over 0.001 N·s after 100 ms of quiet across all pairs. The second-impact window includes ten forecast samples, starting with the first sample at or after the impulse. Of 128 primary worlds, 105 had a full second window. The open prediction in those windows averaged 80.79 mm and 89.66°.

For the matched camera comparison each split uses its first eight worlds. Every 200 ms, a burst at the current tick and one and three ticks earlier measures pose and estimates velocity. Missing or implausibly fast measurements can invalidate an update. We score the incoming prediction before applying a valid observation, including at exact update instants. The 1 Hz branch uses every fifth burst from that same recording. The persistence branch holds the most recent accepted pose until another update. The simulator diagnostic supplies exact pose and velocity.

| [Primary](../reference/unified/scores/test.json) / [long](../reference/unified/scores/long.json) | 12 s mean, 8 worlds | 24 s mean, 8 worlds | 24 s set, second impact window |
| --- | ---: | ---: | ---: |
| Open forecast | 72.62 mm / 96.20° | 90.98 mm / 112.31° | 93.63 mm / 101.13° |
| 1 Hz RGB-D | 28.01 mm / 19.30° | 26.41 mm / 20.83° | 41.13 mm / 49.78° |
| 5 Hz RGB-D | **14.79 mm / 6.93°** | **15.90 mm / 10.99°** | **22.05 mm / 22.52°** |
| 5 Hz persistence | 27.66 mm / 5.97° | 28.52 mm / 9.20° | 36.89 mm / 22.15° |
| 5 Hz exact state | 14.00 mm / 6.25° | 15.26 mm / 6.41° | 20.03 mm / 12.37° |

For the seven primary camera worlds with a second window, the 1 Hz and 5 Hz angular errors were 60.62° and 13.19° respectively. All eight long worlds qualified. On the long set, mean position errors across consecutive six-second intervals were 16.88, 15.40, 15.57 and 15.74 mm with 5 Hz updates. The 24-second run is twice the training horizon. The open forecast carries recurrent state throughout. Fresh observations restart the model in the feedback conditions.

**Failures remain in the scores.** The observer returned 4,220 of 4,248 poses on the primary set and 8,538 of 8,568 on the long set. We applied 459 of 472 and 905 of 952 possible 5 Hz updates. A fully detected sequence can still contain an almost 180° flip. Mean angle error of detected images rose from 0.14° on the primary set to 4.91° on the long set. The two hardest long forecasts, worlds 02 and 07, averaged 22.7° and 20.2° at 5 Hz. A single view can leave the facing direction ambiguous. In the [offline replay](../reference/unified/replay.html), choose **rgbd-long-002** or **rgbd-long-007**, click a shape to isolate it, and jump between impacts and missed observations. The viewer covers all 16 primary camera worlds.

### A follow-up on rotation

The original 5 Hz forecast improved position over persistence but lost on mean angle. We then [froze an angular prior](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/3f51cf95e6b7cbb4edc586c97649913e7a111b58) and recorded eight new 12-second trials on the long set's geometries. These have an independent seed. The shapes and network weights are unchanged. The [rule](UNIFIED_SPIN.md) propagates measured angular velocity on SO(3) for at most 200 ms, holds nearly stationary objects fixed, and limits rotation near the estimated landing time. The GRU still predicts centroid motion and handles orientations beyond that interval when a measurement drops out.

| [Follow-up, identical 5 Hz observations](../reference/unified/scores/spincheck.json) | Mean position | Mean angle | Angle in second impact window |
| --- | ---: | ---: | ---: |
| Keep last measured pose | 31.72 mm | 6.43° | 16.18° |
| Original GRU | 15.85 mm | 7.56° | 15.40° |
| GRU with short-term angular prior | **15.78 mm** | **5.20°** | **13.69°** |

All eight trials had a second impact. The angular prior beat both comparison methods in full-sequence mean angle on each of the eight trials. The follow-up does not change the 12- or 24-second primary results or the robot policy. It still relies on a fresh observation and cannot anticipate a sudden contact torque.

## Reproduce the results

The capture environment used Isaac Sim 6.2.0-rc.14 with CPU PhysX, RTX rendering and a joint-driven simulated Panda. Use a separate Python 3.12 analysis interpreter with the [analysis packages](../requirements.txt). The [audit](../unified_lab/audit.py) checks geometry separation, validation selection, data hashes, camera estimates, contact signals and decisions reconstructed from recorded RGB-D. Use fresh output directories for every run.

```powershell
python -m unittest discover -s tests -p "test_unified*.py"
python -m unified_lab.audit reference/unified
python -m unified_lab.score reference/unified reference/unified/data reference/unified/robot runs/v16-scores
python -m unified_lab.spin_check reference/unified reference/unified/spincheck runs/v16-spin.json
python -m unified_lab.viewer runs/v16-scores/examples runs/v16.html
python tools/unified_figure.py reference/unified
```

Optionally check the published player with Playwright and an installed Chromium browser. To retrain, install [PyTorch](../requirements-world.txt) for the analysis environment. CUDA is the default. CPU training is available with `--device cpu`.

```powershell
$env:CHROME_CHANNEL = 'msedge'
node tests/unified_replay.cjs
python -m unified_lab.train reference/unified/training runs/v16-model
```

[Training inputs](../reference/unified/training/) are compact state and action arrays. The source manifest hashes the larger raw training recordings retained locally. To regenerate them, follow the [Panda asset setup](PANDA.md) and use the SDK's own launcher for capture. The robot test below uses the shared published checkpoint. New recordings can differ across machines due to collision ordering, numerical precision and rendering.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u unified_generate.py --out runs/v16-dev --batch-size 48 --splits val armval armtrain train
if (!(Test-Path runs/v16-dev/complete.txt)) { throw "Development capture failed" }
python -m unified_lab.model runs/v16-dev runs/v16-packed
& $kit -B -u unified_atlas.py --data runs/v16-dev --out runs/v16-valcam --renders 6 --splits val
& $kit -B -u unified_generate.py --out runs/v16-test --batch-size 48 --splits test long armtest
& $kit -B -u unified_atlas.py --data runs/v16-test --out runs/v16-cam --renders 6 --hz 5 --splits test long
& $kit -B -u unified_franka.py --out runs/v16-robot --model reference/unified/model/weights.npz --split test --modes open closed guarded --renders 6 --studio
& $kit -B -u unified_generate.py --out runs/v16-spin --batch-size 48 --splits spincheck
& $kit -B -u unified_atlas.py --data runs/v16-spin --out runs/v16-spincam --renders 6 --hz 5 --splits spincheck
foreach ($name in 'valcam','test','cam','robot','spin','spincam') {
    if (!(Test-Path "runs/v16-$name/complete.txt")) { throw "Capture failed in $name" }
}
Copy-Item runs/v16-cam/*_camera.npz,runs/v16-cam/atlas.json -Destination runs/v16-test
Copy-Item runs/v16-spincam/*_camera.npz,runs/v16-spincam/atlas.json -Destination runs/v16-spin
python -m unified_lab.score reference/unified runs/v16-test runs/v16-robot runs/v16-new
python -m unified_lab.spin_check reference/unified runs/v16-spin runs/v16-new/spincheck.json
ffmpeg -framerate 15 -i runs/v16-robot/frames/%05d.jpg -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart runs/franka16.mp4
```
