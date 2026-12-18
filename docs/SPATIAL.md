# V21–V22 · Does solving contact more accurately prevent rotation drift?

[English overview](../README.md) · [中文结果](README.zh-CN.md) · [Solver](../spatial_lab/contact.py) · [Training](../spatial_lab/train.py) · [All scores](../reference/spatial/scores/) · [Franka video](../reference/spatial/franka.mp4) · [Download the offline replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/spatial/replay.html)

**The numerical solve improved much more than the prediction.** On 20 eight-body scenes over 48 seconds, increasing the deployment budget from two Newton iterations to eight reduced the mean projected residual by a factor of 45. Mean rotation error went from 95.79° to 95.84°. By contrast, fresh RGB-D observations made a large difference in a separate 18-second experiment. The Franka trials expose a further limit. A policy can forecast very little rotation correctly and still leave the target nearly 19 mm from its goal.

![Newton convergence, six-second rotation errors and camera rates](../reference/spatial/dynamics.png)

## V21 · Coupling learned motion to contact

Each object has three translational and three rotational degrees of freedom. The graph GRU consumes initial pose and twist, shape features, probe code and forces or a proposed push. For each 100 ms forecast bin it predicts a pose and incoming twist **25 ms before the endpoint**. A second and third pose hypothesis share the twist. Gravity, contact impulses and a rigid update produce the endpoint. Errors on the incoming and outgoing states propagate through the same PyTorch solve that produces the endpoint pose. The portable NumPy path uses the same operations.

This is a **local correction at every readout**. The GRU carries recurrent memory through the sequence. It does not feed the corrected state back through the next hidden transition. The simulator supplies labels and executes robot commands. Gradients stop at the recorded data. During open-loop tests only the initial state, isolated probe, shape and command schedule are available. Future impulses, states and property labels are reserved for evaluation. Free-motion tests supply the initial state and shape directly. Camera tests replace the footprint with a scan, and the robot also measures its starting pose.

### Spatial impulse and Newton–Krylov step

For equal-density cuboid tiles, sum centroidal inertia and parallel-axis terms, retaining the off-diagonal product of inertia. Transform to world axes with $I=R I_b R^\top$. At the fixed incoming configuration, $L=I\omega$. Apply a shared point impulse $j$ at offset $r$ through $\Delta v=j/m$ and $\Delta L=r\times j$. A pair uses opposite impulses at the same world point. The post-contact angular velocity is $\omega^+=\omega^-+I^{-1}\Delta L$. Update the pose by $p^+=p+h v^+$ and $R^+=\exp(h[\omega^+]_\times)R$ for $h=0.025$ s. This impulse balance is instantaneous. The single orientation update freezes angular velocity over the short interval.

Let $G$ map body twists to relative velocities at candidate points, $M$ contain mass and world inertia blocks, and $A=GM^{-1}G^\top$. The contact law is

$$
u=Gq^-+Aj,\qquad 0\le j_n\perp u_n+b\ge 0,\qquad
\|j_t\|\le\mu j_n .
$$

Positive gaps use $b=g/h$. Negative gaps recover 20% per step with a 0.25 m/s cap. Friction uses the mean of the two coefficients, with 0.32 for the table. Set $w=j-Q(u+bn)$ and solve $F(j)=j-P(w)=0$. The map $P$ clips the normal component at zero and projects the tangent vector onto the disk of radius $\mu [w_n]_+$. A root gives sticking or friction opposing slip. $Q$ scales each block with inverse normal and average tangential mobility.

The [kernel](../spatial_lab/contact.py) applies the generalized derivative $J=I-DP(I-QA)$ and its transpose without assembling a global matrix. Three conjugate-gradient iterations approximate $(J^\top J+10^{-5}I)d=-J^\top F$ per semismooth Newton step. Reproject after each update. The two-step deployed solve is piecewise differentiable through the unrolled arithmetic. Candidate and slip transitions are discrete. There is no claim of exact complementarity at finite budget.

**Geometry limits.** One averaged lowest support represents the table contact of each compound. A pair uses 19 mm center spheres and a shared midpoint. Shape-aware bounds project positions inside the table and walls before and after the step. Walls have no impulse law in this kernel. The proxy misses off-center features that create torque. A separate tile-by-tile separating-axis check at 1 Hz found overlap deeper than 5 mm in **759 of 26,880** eight-body pair samples and **336 of 11,520** five-body samples. No predicted floor crossing exceeded 5 mm. The earlier [V19 repair](CONSTRAINED.md) was not applied here.

### Training and independent tests

Isaac Sim 6.2.0-rc.14 generated 120 Hz CPU PhysX trajectories with TGS and CCD. A single RTX 4090 ran two 10,000-update AdamW continuations from [V19](../reference/constrained/model/weights.npz), seed 21022. Both add six twist channels and retain frozen probe encoders and response estimator. Each network has 64,339 parameters including frozen weights. The control disables impulses in both training and inference. Both retain gravity and position bounds.

| Data | Scenes or trials | Length | Seed | Use |
| --- | ---: | ---: | ---: | --- |
| Four objects | 384 | 36 s | 21104 | Train |
| Four objects | 48 | 36 s | 21204 | Select checkpoint |
| Paddle | 9,216 / 288 | 1 s | 18101 / 18201 | Reuse V18 train / validation and pack additional incoming states |
| Five objects | 64 | 18 s | 21305 | Independent test, first eight also rendered |
| Eight objects | 20 | 48 s | 21308 | Object-count and horizon extrapolation |
| Paddle | 384 | 1 s | 22301 | Independent target endpoint test |
| Joint-driven Franka | 12 × 4 | Three pushes | 22062 / 22063 | Paired closed loop |

The [protocol](../object_lab/protocol.py) partitions 71 tile footprints into 58 training, five development and eight held-out shapes. The seeds are new. The held-out shape family appeared in earlier evaluations. Shape, mass and friction vary, but these are synthetic compounds. A one-second probe in a separate lane supplies horizontal impulse and seven displacement samples per body before a fresh reset. Free bodies start airborne with random 3D orientation and spin.

Each update uses ten free sequences and 40 paddle examples. Half of the free starts are random restarts. The recurrent pass spans up to 360 bins, and the differentiable readout samples the first two bins, a contact bin when present and ten random valid bins. Paddle supervision includes the last bin. Probe codes drop out on 10% of training examples. Losses combine primary and alternative poses, incoming pose, pre/post twist, pair classification and planar uncertainty. Training uses a single seed, so intervals below describe scene variation only.

Selection minimizes free XYZ mm + 1.5 × free angle degrees + 3 × target mm + 1.5 × target angle degrees on validation data. The [full run](../reference/spatial/model/train.json) selected update 1,500 and the [control](../reference/spatial/control/train.json) selected 500. The saved models include validation-calibrated RMS scales. No test metric selected weights.

### Does the solver converge?

The [numerical audit](../reference/spatial/scores/numerics.json) takes the first two separated impact events in the five-object test, three physics ticks before, at and three ticks after each event. There are 64 first and 63 second events. **Only this diagnostic** supplies measured pose, twist, mass and friction to the contact kernel. It adds gravity over 25 ms. All rows measure the same residual using a common 0.05 kg scale. The 8–32 step sweep extends the deployment study after training.

| Newton steps | Mean residual (N s) | States above 0.0001 N s out of 381 |
| ---: | ---: | ---: |
| 0 | 0.051732 | 380 |
| 1 | 0.017473 | 378 |
| 2, fixed scaling | 0.010150 | 372 |
| **2, mobility scaling** | **0.004396** | **346** |
| 4 | 0.000676 | 161 |
| 8 | 0.0000620 | 27 |
| 16 | 0.00000338 | 4 |
| 32 | 0.000000298 | 1 |

At two steps, maximum total angular impulse balance error was $1.68\times10^{-17}$ N m s in double precision. That checks the impulse bookkeeping. The table shows the remaining complementarity error. A separate head-on pair test recovered 0.0288 N s.

On **predicted** states in the [post-training budget test](../reference/spatial/scores/budget.json), native residuals fell from 0.009630 to 0.000214 N s from two to eight steps. The counts of 100 ms world bins with any pair load above $10^{-7}$ N s were 1,637 and 1,640 out of 9,600. The two rows used identical weights. Their second-impact rotation errors were 86.54° and 86.60°. These residuals use native scaling and should be compared only within this test.

### Long open-loop forecasts

Score all predicted bodies at 10 Hz with Euclidean center error and SO(3) geodesic error. A scene event starts when any pair impulse exceeds 0.001 N s after at least 12 quiet physics ticks, or at the first hit. Use ten predicted endpoints beginning with the bin containing the event. Require a full second. A second event can involve a different pair. Adjacent windows can overlap.

| Test method | Five bodies, 18 s | Second event, 63 worlds | Eight bodies, 48 s | Second event, 20 worlds |
| --- | ---: | ---: | ---: | ---: |
| V19 position correction | 84.28 mm / 83.80° | 74.16° | 109.24 mm / 96.03° | 86.64° |
| Retrain without impulse | 83.52 mm / 83.63° | 73.90° | 107.08 mm / 96.03° | 87.23° |
| Disable impulse at inference | 83.50 mm / 83.85° | 73.97° | 107.78 mm / 96.41° | 87.54° |
| Disable angular coupling | 83.51 mm / 83.85° | 73.97° | 107.78 mm / 96.41° | 87.54° |
| Disable friction | 82.96 mm / 82.91° | 72.95° | 107.19 mm / 95.47° | 86.22° |
| Table only | 83.05 mm / 83.17° | 73.22° | 107.31 mm / 95.79° | 86.49° |
| **V21 full** | **83.06 mm / 83.17°** | **73.23°** | **107.31 mm / 95.79°** | **86.54°** |

Compare [five-body scores](../reference/spatial/scores/s21five.json) and [eight-body scores](../reference/spatial/scores/s21eight.json). The final four ablations hold the full checkpoint fixed. Relative to V19, paired mean angular gains were 0.63° (95% interval −0.78 to 2.00) and 0.24° (−1.32 to 2.03), using 10,000 bootstrap resamples of worlds. Only 8 of 20 long scenes improved. Removing friction slightly improves the average. Omitting body pairs barely changes it. At the second event in the long test, position error **increases from 90.04 to 92.48 mm**.

| Eight-body event number | 1 | 2 | 4 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eligible worlds | 20 | 20 | 20 | 20 | 20 |
| V19 rotation | 57.73° | 86.64° | 92.62° | 98.77° | 101.39° |
| V21 rotation | 56.02° | 86.54° | 92.88° | 98.44° | 100.94° |

V21 drift grows from 72.88° in the first six seconds to 102.76° in the last six. Later events also occur later in the forecast, so this comparison cannot isolate the causal effect of collisions. In the independent [paddle test](../reference/spatial/scores/arm22test.json), V19 and V21 target endpoint errors were respectively 6.895 mm / 10.304° and 6.904 mm / 10.239°.

### How much does the simulator prior buy?

A post-hoc [same-engine comparison](../reference/spatial/scores/engine.json) uses the frozen free probe encoder to estimate mass and friction from the isolated probe alone. The [generator](../object_lab/physx.py) replaces all query properties, assigns distinct continuous material instances and simulates the prescribed shapes, initial states and forces at 120 Hz. The [audit](../spatial_lab/engine.py) checks the encoder and probe hashes and regenerates estimates before reading the reference trajectory for scoring. The model never receives the replay. This comparator has privileged knowledge of the generating engine and exact collision geometry.

| Test | Mass MAE | Friction MAE | Mean position | Mean rotation | First → last six seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five bodies | 4.54 g | 0.0167 | 48.56 mm | 59.38° | 36.62° → 76.38° |
| Eight bodies | 4.40 g | 0.0152 | 72.75 mm | 82.96° | 42.57° → 98.17° |

Even this baseline diverges over time. There is no true-property repeatability control here, so the experiment does not isolate material error from numerical sensitivity. It provides a useful target for a recurrent contact integrator.

## V22 · How far can feedback recover the pose?

[Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/spatial/replay.html) and open the saved HTML locally. Pick a world, jump to the second event and switch methods at the same time. The viewer renders predictions and reference poses from the recordings.

An overhead RTX camera rendered the first eight five-body test worlds. The method assumes calibrated RGB-D, distinctive colors, known tile size and an isolated upright scan. It recovered all five footprints. At 5 Hz, each update uses three frames ending at the current tick. The evaluator scores that boundary **before** accepting its measurement for subsequent predictions. Missing data extend the forecast. Of 10,680 individual object observations, 10,635 succeeded. The filter accepted 691 of 712 whole-scene updates.

The [feedback rule](../spatial_lab/vision.py) advances free-flight orientation with fixed spatial angular momentum using a Lie midpoint step. It estimates friction braking after first support and blends up to 200 ms of this prior with the predicted orientation. A quiet supported body retains some of its observed location. Contact probability, planar RMS and rest thresholds are heuristic confidence signals. The 1 Hz comparison subsamples the same sequence.

| Method on identical frames | Mean XYZ | Mean rotation | XYZ after second event | Rotation after second event |
| --- | ---: | ---: | ---: | ---: |
| V21 open loop | 77.08 mm | 83.96° | 67.33 mm | 79.49° |
| 1 Hz with prior | 10.58 mm | 10.12° | 11.20 mm | 8.17° |
| Hold last 5 Hz observation | 13.95 mm | 4.98° | 12.39 mm | 3.16° |
| 5 Hz restart only | 6.31 mm | 4.52° | 5.58 mm | 3.64° |
| V19 with 5 Hz feedback | 6.24 mm | 3.95° | 5.59 mm | 2.92° |
| **V22 with 5 Hz feedback** | **4.58 mm** | **3.82°** | **4.18 mm** | **2.94°** |

The [camera comparison](../reference/spatial/scores/vision.json) shows a gain over restarting alone. V19 has slightly lower second-event angular error. These are short forecasts between observations. The eight-body open-loop test receives none of these observations.

## Franka closed-loop results

[Recorded pushes](../reference/spatial/robot/) · [Policy code](../spatial_lab/planner.py) · [Paired scores and actions](../reference/spatial/scores/robot.json) · [Watch L00](../reference/spatial/franka.mp4)

![Camera frames and all 12 paired layouts](../reference/spatial/franka.png)

A simulated joint-driven Panda runs at 240 Hz and pushes the yellow object toward an XY goal near an asymmetric neighbor. Each controller has three strokes including an information-seeking first push from 108 candidates. At decision time it sees the scan, RGB-D poses, goal, previous commands and a scalar hand impulse per completed stroke. The planner updates 49 mass–friction hypotheses, predicts three pose branches and checks whether to keep its queued action. The offline scorer replays decisions from the saved camera arrays. All 576 decision-boundary object observations were available, including the final measurement.

The 12 test layouts use six targets at friction 0.187 and six at 0.477 with target masses from 132 to 318 g. Layouts differ between cohorts. Their difference cannot be attributed to friction alone. Each policy executes a separate physical rollout on each matched reset. The first commands match on all 12 Spatial–Orient pairs and 10 of 12 V20–Orient pairs.

- **V20 guard** retains the earlier weights and planning rule.
- **Neural** uses V21 weights with impulses disabled during inference.
- **Spatial** uses V21 with the deployed solver.
- **Orient** adds 2 mm per radian of net target rotation from the start and 1 mm per radian of additional turn per stroke after probing, with the same terminal weighting as XY miss. The XY goal has no required orientation. A stronger 7/3 mm penalty produced 18.85 mm mean miss on three development layouts versus 11.83 mm for Spatial. The lighter weights were set before the independent trials.

| Controller | Mean final XY miss | Within 10 mm | Within 20 mm | Mean one-push angle error | Mean actual turn from start |
| --- | ---: | ---: | ---: | ---: | ---: |
| V20 guard | 11.21 mm | 7/12 | 11/12 | 8.39° | 22.31° |
| Neural | 8.63 mm | 10/12 | 11/12 | 8.67° | 21.21° |
| Spatial | 10.65 mm | 9/12 | 10/12 | 8.89° | 19.74° |
| Orient | 8.93 mm | 8/12 | 12/12 | 8.60° | 20.21° |

Orient improved over V20 on nine layouts. Its 2.28 mm paired mean gain has a 95% bootstrap interval of −1.99 to 6.24 mm (5,000 draws over layouts). Neural has the smallest mean miss. On the ten Orient strokes where the target touched a neighbor in both the previous and current stroke, rotation error was **12.78°**, versus 11.05° for ten such V20 strokes. These subsets follow different actions. The results do not establish a reliable closed-loop benefit from the solver.

### Two ways to miss

- [L03, Spatial](../reference/spatial/robot/low/spatial-003.json) predicted 0.60° of turn on the third stroke. The target turned 22.72° and finished 30.12 mm away. V20 finished 11.00 mm away. This is the largest Spatial regression.
- [H05, Orient](../reference/spatial/robot/high/orient-005.json) predicted 1.76° of turn and measured 0.30°. The prediction missed the 3D endpoint by 17.85 mm. Final goal error was 18.97 mm versus 3.65 mm for [V20](../reference/spatial/robot/high/v20-005.json), a 15.32 mm regression.

These failures motivate testing compound contact manifolds and feeding corrected twists back into the recurrent state. A future trial should measure additional gains on new layouts before changing the controller default.

## Reproduce the experiments

From the repository root, use Python 3.12 with `requirements.txt` for analysis. Training and gradient tests additionally use PyTorch from `requirements-world.txt` with the appropriate CUDA build. Keep the Isaac Sim interpreter separate. The published data include packed supervision, weights, evaluation trajectories, rendered observations, joint traces and all scores. The full 120 Hz training captures remain local.

### Verify without Isaac Sim

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
python -m unittest discover -s tests -p "test_spatial*.py"
python -m spatial_lab.audit reference/spatial
python tools/spatial_dynamics.py reference/spatial
python tools/spatial_figure.py reference/spatial
python tools/spatial_replay.py reference/spatial
```

The [audit](../spatial_lab/audit.py) checks [hashes](../reference/spatial/sources.json), frozen parent layers, selected validation metrics and all eight score files. The full repository check is `.\run.ps1 -Mode Verify`. It does not retrain the networks.

### Train and collect a new run

Use a new destination each time. With a local Isaac Sim installation and the repository's Franka assets configured as in the [robot setup](CONSTRAINED.md), run the following in PowerShell. The published V18 paddle endpoints must stay aligned with their incoming labels, so reuse the paired prior files. To regenerate those labels from the original V18 raw recordings, use `python -m spatial_lab.pack <raw-directory> <training-directory> armval armtrain`.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/spatial-new'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/dev" --batch-size 48 --splits s21val s21train
python -m spatial_lab.pack "$dest/dev" "$dest/training" s21val s21train
Copy-Item reference/spatial/training/arm*_prior.npz -Destination "$dest/training"
python -m spatial_lab.train "$dest/training" reference "$dest/model" --steps 10000
python -m spatial_lab.train "$dest/training" reference "$dest/control" --steps 10000 --no-impulse
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits s21five s21eight arm22test
& $kit -B -u "$PWD/object_generate.py" --out "$dest/engine" --reidentified "$dest/data" --batch-size 48 --splits s21five s21eight
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --splits s21five --renders 6 --hz 5
Copy-Item "$dest/camera/s21five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
& $kit -B -u "$PWD/spatial_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/spatial_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
python -m spatial_lab.score "$dest"
python tools/spatial_dynamics.py "$dest"
python tools/spatial_figure.py "$dest"
python tools/spatial_replay.py "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```

To train on the exact published inputs, skip generation and packing and use `reference/spatial/training` as the first training argument. The reidentified PhysX comparator always uses the archived V21 probe encoder, which is frozen across the two continuations. V19 and V20 baselines also use the archived weights. New simulation runs may vary with hardware, renderer or physics version. Use `spatial_lab.score` for new outputs and reserve `spatial_lab.audit` for the pinned archive.
