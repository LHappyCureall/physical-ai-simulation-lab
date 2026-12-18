# V15 · Can a Franka correct its next push?

[Franka video](../reference/pose/franka.mp4) · [Download the offline replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/pose/replay.html) · [Protocol](POSE_PROTOCOL.md) · [Scores](../reference/pose/scores/) · [Weights](../reference/pose/models/) · [中文](README.zh-CN.md)

**Franka cut its mean final miss by 40.9% when it could look again between pushes.** It finished closer in seven of twelve pairs. In the other five, changing the plan made the error larger. This is a simulated tabletop task with three known shapes and a position goal.

[V14](GRAPH.md) used a fixed arm stroke after aiming at a sphere. Here the planner chooses strokes by predicting how the three pieces will move. A second experiment asks how long we can track the same shapes as they spin, land and collide. The arm uses a dedicated tabletop model. The free-motion experiment uses two recurrent networks and a different camera treatment. The [models, planner and metrics](https://github.com/LHappyCureall/physical-ai-simulation-lab/commit/468a2678148596aa591a55dd0bd8c78d0b2fa709) were public before test capture.

![Paired Franka outcomes and matched position and rotation errors over six seconds](../reference/pose/results.png)

## From a depth image to the next push

[![A joint-driven Franka pushes the yellow L toward the dashed target](../reference/pose/launch.jpg)](../reference/pose/franka.mp4)

The target is the centroid of the yellow L. The red T and green P can move and collide with it. The dashed ring marks the requested XY goal. A calibrated 640 × 360 overhead camera sees [ordinary solid colors](../reference/pose/top.png). The [observer](../pose_lab/camera.py) segments by paint, fits the top plane from depth and aligns the boundary with a known template. It works on nearly upright, visible pieces. Across 288 object observations, all 288 returned a pose. Mean measurement errors were 0.068 mm and 0.063° in this clean synthetic setting.

The [planner](../pose_lab/planner.py) starts with 270 stroke options per predicted state before workspace filtering. A learned [action model](../pose_lab/push.py) predicts a rigid transform for each object. Beam search keeps eight sequences per level, balancing the final miss against intermediate progress, movement of the neighbors and off-center contact. The arm uses inverse kinematics and joint targets at 240 Hz. Simulator positions and contacts are logged separately. Bodies evolve under PhysX between decisions.

Both policies start with a three-stroke budget. One executes its initial queue. The other parks the arm after each push, measures the scene again and solves for the remaining strokes. The goal is supplied to both. Every pair had matching first actions within 0.1 mm and 0.1 ms. All 24 subsequent closed-loop commands differed from the corresponding original plan. The camera also records the open policy for offline scoring.

| [Twelve paired layouts](../reference/pose/scores/robot.json) | Plan once | Replan after each push |
| --- | ---: | ---: |
| Mean final XY miss | 15.18 mm | **8.98 mm** |
| Median final XY miss | 16.10 mm | 7.07 mm |
| Within 10 mm | 4 / 12 | **8 / 12** |
| Within 20 mm | 8 / 12 | 12 / 12 |
| Pushes with measured hand-to-target impulse | 36 / 36 | 36 / 36 |
| Pushes with object-to-object contact | 7 / 36 | 7 / 36 |
| Planner calls | 12 | 36 |

The paired mean reduction was **6.20 mm** with a 95% percentile bootstrap interval of **0.80 to 11.95 mm** over the twelve layouts. All 24 trials used their full budget. No layout was discarded. Each action can be reconstructed from saved RGB-D, calibration, the goal and the frozen model. Initial pose pairs use the same layout parameters. Separate physics and rendering runs can differ slightly even after matching first commands.

* **Layout 02** shows the biggest improvement. The first plan predicted the L at (502.5, 13.8) mm after the first push. The camera saw (504.3, 10.2) mm. The controller changed the second stroke from a 28 mm sideways sweep to a straight push. Final error went from [26.84 mm](../reference/pose/robot/open-002.json) to [1.89 mm](../reference/pose/robot/closed-002.json).
* **Layout 05** shows the largest regression. Both recordings contain object contact in the last two strokes. Replanning reversed the lateral direction of the second push. The measured final Y was −34.6 mm for a goal of −45.3 mm. Final error increased from [3.47 mm](../reference/pose/robot/open-005.json) to [10.92 mm](../reference/pose/robot/closed-005.json). A new measurement cannot remove the uncertainty of the next contact.

### What the stroke model learned

Training used 6,144 one-second strokes of a kinematic paddle in Isaac Sim. A multilayer network predicts XYZ and a relative rotation vector at four times for all three objects. It takes the command, initial headings, relative locations and target tile geometry. The [192 held-out strokes](../reference/pose/scores/paddle.json) include 190 tool contacts and 12 object contacts above 0.001 N·s. Replacing each command with the previous trial's command is a control for action dependence.

| Target at one second | Mean 3D error | Mean rotation error |
| --- | ---: | ---: |
| Hold starting pose | 51.72 mm | 22.53° |
| Shift commands by one trial | 31.46 mm | 22.37° |
| Supply actual command | **4.06 mm** | **5.13°** |

These are prediction errors for one kinematic stroke. The Franka numbers above measure the achieved goal after three joint-driven strokes. The robot objective specifies XY only. It does not test grasping, arbitrary pose placement or real hardware.

## Three-dimensional collision forecasts

Each piece is a single dynamic rigid body made of four or five boxes with 26 mm square footprints and 32 mm height. The masses are 165, 195 and 220 g. Each body can lift off the table and rotate around any axis. We recorded XYZ, XYZW quaternion, linear and angular velocity, external force and normal contact impulses at 120 Hz. [Scene geometry](../pose_lab/geometry.py) and [control schedules](../pose_lab/protocol.py) are deterministic inputs to the simulator.

The [motion GRU](../pose_lab/motion.py) sees all three initial states and the known external impulse in each 100 ms block. A [shared rotation GRU](../pose_lab/spin.py) sees each body, its relative neighbors and that body's commands. Its rotation vector gives a world-frame rotation composed onto the initial attitude. We output 60 SE(3) poses per body over six seconds. Translation error is centroid distance. Orientation error is the shortest rotation between predicted and measured frames. All methods start from the same full initial state, including velocities.

| Six-second mean over all objects | Standard, 128 worlds | Higher spin and lift, 128 worlds |
| --- | ---: | ---: |
| Hold initial pose | 244.12 mm / 91.89° | 252.03 mm / 115.35° |
| Joint GRU with direct rotation rows | 74.64 mm / 97.60° | 79.60 mm / 117.11° |
| Add relative rotation, before projection | 74.64 mm / 83.81° | 79.60 mm / 93.38° |
| Projected, omit future force inputs | 214.92 mm / 83.81° | 223.20 mm / 93.34° |
| Projected open forecast | **75.24 mm / 83.81°** | **78.93 mm / 93.38°** |
| Exact simulator state once per second | 24.26 mm / 21.61° | 27.69 mm / 24.42° |

The relative rotation model improves on the direct decoder. Its open forecast still misses by nearly a right angle on average. Removing force inputs changes translation substantially and has little effect on rotation. The data do not establish good prediction of impulse-induced spin.

The raw model often places a rotated corner below the floor. Translating the oriented compound inside the arena reduced the share of standard predictions penetrating by more than 5 mm from 78.00% to zero. This cost 0.60 mm in standard mean centroid error. Projection does not solve overlap between bodies or enforce momentum conservation. The full-rate simulator reference itself exceeded 5 mm penetration in 0.25% of standard and 0.29% of stress samples.

### What happens after the next collision?

A collision begins when a pair impulse exceeds 0.001 N·s. For a separate second event we require at least 100 ms of quiet across all pairs. Each window includes ten predictions starting at the first scored tick at or after impact. Only complete windows count. In the full [standard](../reference/pose/scores/test.json) and [stress](../reference/pose/scores/tilt.json) splits, all 128 worlds per split qualify for the first window. Open mean position error is 41.55 and 44.89 mm respectively. The second windows average 77.85 mm in 77 standard worlds and 74.08 mm in 73 stress worlds. These windows can overlap and their populations differ.

For the camera comparison we rendered the first eight worlds of each split using an RTX camera. Here [artificial surface colors](../reference/pose/data/test_preview.png) encode local coordinates and identity. [Registration](../pose_lab/tags.py) combines those correspondences with depth. At seconds 1 through 5, a burst ending at the decision tick estimates poses and velocities. The prediction at that tick is scored **before** applying the correction. Occlusion can cause a whole update to be skipped. We recovered 715 of 720 individual poses and applied 76 of 80 scheduled updates. This is a controlled measurement study on replayed physics.

| Matched camera subset | Open forecast | Tagged RGB-D at 1 Hz | Exact state at 1 Hz |
| --- | ---: | ---: | ---: |
| Standard, all six seconds, 8 worlds | 64.95 mm / 99.19° | **27.78 mm / 29.03°** | 25.64 mm / 25.65° |
| Higher spin, all six seconds, 8 worlds | 69.86 mm / 97.29° | **30.57 mm / 29.29°** | 29.00 mm / 25.64° |
| Standard, second impact window, 4 worlds | 83.37 mm / 129.87° | **40.03 mm / 59.45°** | 31.31 mm / 40.66° |
| Higher spin, second impact window, 5 worlds | 72.26 mm / 99.69° | **42.85 mm / 52.81°** | 35.98 mm / 43.64° |

The first impact usually precedes the first update. In that first window the camera only brought the standard mean from 43.50 to 43.29 mm and the stress mean from 49.33 to 49.03 mm. Most of the benefit comes later, as fresh measurements limit drift.

## What survives for 24 seconds?

After the primary test we [defined a supplementary run](POSE_ENDURANCE.md) with the same weights, eight fresh worlds and 26 force bursts per world. Each physics trajectory is continuous for 2,880 ticks. The networks trained on six-second trajectories. Only the open forecast runs its recurrent state beyond that horizon. Camera and exact observations reinitialize the predictor after scoring each update tick.

| [Eight matched worlds](../reference/pose/scores/endurance.json) | Open forecast | Tagged RGB-D at 1 Hz | Exact state at 1 Hz |
| --- | ---: | ---: | ---: |
| First 6 s | 91.87 mm / 89.29° | 26.85 mm / 23.79° | 25.50 mm / 21.32° |
| 6–12 s | 103.67 mm / 97.12° | 26.09 mm / 16.40° | 26.24 mm / 15.02° |
| 12–18 s | 112.90 mm / 110.99° | 21.20 mm / 13.71° | 21.33 mm / 13.37° |
| 18–24 s | 146.11 mm / 115.43° | **25.49 mm / 16.18°** | 21.49 mm / 13.81° |
| Full mean | 113.64 mm / 103.21° | **24.90 mm / 17.52°** | 23.64 mm / 15.88° |
| Second impact window | 101.19 mm / 94.81° | **45.30 mm / 44.78°** | 34.11 mm / 33.97° |
| Final frame | 155.87 mm / 118.51° | 27.49 mm / 15.49° | 26.39 mm / 13.54° |

All eight worlds had a second impact. The observer measured 1,639 of 1,656 object poses and applied 179 of 184 updates. Average position error remained below 27 mm in each six-second block with visual feedback. The second impact was still much harder. A limitation of the camera is that a backward difference near contact can mix motion from both sides of an impact.

**Try the [offline viewer](../reference/pose/replay.html)** by downloading the HTML file and opening it locally. Choose `rgbd-endurance-000` to compare three forecasts over 24 seconds. In `rgbd-test-004`, the update at two seconds was skipped. Jump between impacts, rotate the view and isolate a shape to see its attitude. The player uses recorded rigid transforms at 10 Hz for 24 camera worlds and six additional ranked examples. The [video](../reference/pose/franka.mp4) is a 15 fps studio rendering of the first closed-loop robot trial.

## Training and checkpoint selection

Isaac Sim 6.2.0-rc.14 ran CPU PhysX with gravity and friction. The RTX 4090 trained all three networks with PyTorch 2.11.0 and CUDA 12.8. The recurrent models use both full sequences and random starting times so they can restart from observations. The networks train on simulator states. Visual measurements enter at inference. These are state-space world models for fixed geometries. Their inputs include known actions and their outputs are poses.

| Trace | Parameters | Training data | Updates | Selected step | Validation score at selection → last |
| --- | ---: | --- | ---: | ---: | ---: |
| [Motion GRU](../reference/pose/models/motion/train.json) | 113,051 | 2,112 trajectories | 60,000 | 2,000 | 114.80 → 128.48 |
| [Relative rotation GRU](../reference/pose/models/spin/train.json) | 29,507 | Same 6,336 body tracks | 40,000 | 500 | 87.73° → 102.61° |
| [Stroke network](../reference/pose/models/push/train.json) | 38,952 | 6,144 strokes | 40,000 | 6,000 | 4.16 mm → 5.61 mm |

Motion selection uses mean translation in mm plus 0.4 times mean angle in degrees. The rotation and stroke models minimize their respective validation errors. Validation uses 128 motion worlds and 192 paddle strokes. The last checkpoint was worse on every validation criterion. The published weights are the earlier minima. The [compact training inputs](../reference/pose/training/) include 10 Hz state and control arrays, paddle features and targets, raw validation recordings and the original capture manifest. Full 120 Hz training recordings remain local.

## Reproduce

Use the [analysis environment](../requirements.txt) with Python 3.12 from the repository root. NumPy and SciPy suffice for the score audit. It checks the three validation scores and archive hashes, recomputes forecasts and both camera observers, and reconstructs the robot decisions before accessing the recorded physical outcomes. Use new output directories for new runs.

```powershell
python -m unittest discover -s tests -p "test_pose*.py"
python -m pose_lab.audit reference/pose
python -m pose_lab.score reference/pose reference/pose/data reference/pose/robot runs/v15-scores --endurance reference/pose/endurance
python -m pose_lab.viewer runs/v15-scores/examples runs/v15.html
python tools/pose_figure.py reference/pose
```

The optional browser check uses Playwright and an installed Chromium browser. It checks the published viewer over nine viewport widths.

```powershell
$env:CHROME_CHANNEL = 'msedge'
node tests/pose_replay.cjs
```

Use the [PyTorch environment](../requirements-world.txt) for training. CUDA is the default. All three jobs accept `--device cpu`. Seeds and schedules are in the code. Floating point and solver differences can change the output across machines.

```powershell
python -m pose_lab.motion train reference/pose/training runs/v15-motion
python -m pose_lab.spin reference/pose/training runs/v15-spin
python -m pose_lab.fit reference/pose/training runs/v15-push
```

To rebuild training inputs or record new tests, use the separate Isaac Sim launcher and [Panda asset setup](PANDA.md). The SDK writes a completion marker for each successful capture. The following commands use the published weights for the test. The `--studio` option saves JPEG frames from the first closed trial for FFmpeg.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
& $kit -B -u pose_generate.py --out runs/v15-dev --batch-size 48 --splits armval val armtrain train
if (!(Test-Path runs/v15-dev/complete.txt)) { throw "Development capture failed" }
python -m pose_lab.motion pack runs/v15-dev runs/v15-input
& $kit -B -u pose_atlas.py --data runs/v15-dev --out runs/v15-camval --renders 8 --splits val
& $kit -B -u pose_generate.py --out runs/v15-test --batch-size 48 --splits test tilt armtest
& $kit -B -u pose_atlas.py --data runs/v15-test --out runs/v15-cam --renders 8 --splits test tilt
& $kit -B -u pose_franka.py --out runs/v15-arm --model reference/pose/models/push/weights.npz --renders 8 --split test --modes open closed --studio
& $kit -B -u pose_generate.py --out runs/v15-long --batch-size 48 --splits endurance
& $kit -B -u pose_atlas.py --data runs/v15-long --out runs/v15-longcam --renders 8 --splits endurance
foreach ($name in 'camval','test','cam','arm','long','longcam') {
    if (!(Test-Path "runs/v15-$name/complete.txt")) { throw "Capture failed in $name" }
}
Copy-Item runs/v15-cam/*_camera.npz,runs/v15-cam/atlas.json -Destination runs/v15-test
Copy-Item runs/v15-longcam/*_camera.npz,runs/v15-longcam/atlas.json -Destination runs/v15-long
python -m pose_lab.score reference/pose runs/v15-test runs/v15-arm runs/v15-new --endurance runs/v15-long
ffmpeg -framerate 15 -i runs/v15-arm/frames/%05d.jpg -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags +faststart runs/franka15.mp4
```
