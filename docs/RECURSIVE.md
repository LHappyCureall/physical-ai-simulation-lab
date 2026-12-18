# V23–V24 · Recursive physical state and multipoint contact

[Home](../README.md) · [中文](README.zh-CN.md) · [Solver](../recursive_lab/engine.py) · [Training](../recursive_lab/train.py) · [Scores](../reference/recursive/scores/) · [Franka video](../reference/recursive/franka.mp4) · [Download the interactive replay](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/recursive/replay.html)

**Which result transfers across time scales?** In 95 windows initialized just before contact, the learned multipoint solver reduced 200 ms orientation error by 36.6% relative to a single contact point. Repeatedly feeding back the solved state gave good initial motion but accumulated larger errors than V21 over 60 seconds. A separate experiment on 20 fresh worlds found that combining both forecasts reduced angular error relative to either model. Absolute drift remains large.

![Different starting conditions for local dynamics, open-loop forecasting and visual feedback](../reference/recursive/dynamics.png)

## How the recurrence works

The previous [V21 readout](SPATIAL.md) corrected the last 25 ms of each predicted bin. V23 advances physical state itself at 60 Hz. Every step starts from the preceding solved world position, rotation, linear velocity and spatial angular momentum. The neural component is a shared 2,516-parameter contact network. It changes impulse calculations inside the integrator. The V21 probe encoders stay frozen, and the V21 graph GRU still supplies comparison forecasts and V22 robot proposals.

1. **Build oriented contact patches.** The [manifold code](../recursive_lab/manifold.py) transforms the constituent box tiles of each footprint. Four vertices approximate the support patch on the table. For each body pair, select up to four nearby tile pairs and test their 15 separating axes. The selected support features give a shared point, a normal and a signed gap for each candidate. Multiple pairs can load simultaneously. The shortlist can miss a contact in deep overlap. In the single-point control only the first floor vertex and deepest retained pair witness remain.
2. **Build effective masses.** Equal-density tiles contribute their own inertia and parallel-axis terms, including the off-diagonal product of inertia. Rotate the inverse tensor to world coordinates. The incoming point velocity combines center motion and the cross product of angular velocity with the contact lever arm. Relative velocity includes prescribed paddle motion when present.
3. **Solve in parallel.** Four fixed projected Jacobi iterations couple contact points through their common bodies. Each iteration recomputes contact velocities from the accumulated impulses. Normal load is nonnegative and the tangential impulse is projected onto a Coulomb disk. The step uses normal mobility, contact count and a half-mass approximation for tangential mobility. This recurrent kernel replaces the V21 Newton–Krylov readout for these runs. It does not guarantee a converged complementarity solution.
4. **Learn bounded corrections.** A 16–48–32–4 MLP uses relative speed, gap, friction, mobility, contact count, contact type, lever arms and spin. Its four bounded outputs scale friction, restitution, normal relaxation and tangential relaxation around the physical defaults. With zero output, the analytic multipoint step is recovered exactly. Equal and opposite pair impulses keep the shared point fixed. The angular impulse on a body is the sum of the cross products of lever arms and impulses.
5. **Integrate and carry forward.** At the new angular momentum, a midpoint step on SO(3) advances orientation. One polar correction limits orthogonality error. The engine projects arena bounds, treats side walls with a velocity reflection and suppresses small motion at supported rest. These rules can change momentum after the impulse solve. Floor and wall clamps, discrete feature selection and contact switches limit differentiability. Gradients flow through the selected geometry and unrolled PyTorch solver. Isaac Sim generates labels and executes the arm independently.

## Training and evaluation protocol

The local Isaac Sim 6.2.0-rc.14 instance ran CPU PhysX TGS with CCD at 120 Hz. We sample states at 60 Hz and average adjacent central force commands to preserve their impulse. Free bodies start airborne with random orientation and angular velocity. Probe commands and horizontal displacements from a separate one-second episode determine per-body mass and friction estimates. Test rollouts use only the initial state, known shapes, probe measurements and prescribed force schedule. Measured contacts define scoring windows after prediction. Robot decisions use camera observations and scalar hand impulse instead.

| Split | Scenes | Bodies | Seconds | Seed | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| r23train | 240 | 4 | 48 | 23104 | Training |
| r23val | 24 | 4 | 48 | 23204 | Checkpoint selection and later decay calibration |
| r23five | 48 | 5 | 18 | 23305 | Primary test, first eight rendered |
| r23eight | 16 | 8 | 60 | 23308 | Primary long open-loop test |
| arm24test | 288 | 3 | 1 | 24301 | Held-out kinematic pushes |
| low / high | 6 + 6 | 3 | Three pushes | 24062 / 24063 | Four closed-loop policies |
| r24check | 16 | 6 | 48 | 24406 | Follow-up on rest detection |
| r24blend | 20 | 8 | 60 | 24508 | Follow-up on a combined readout |

New seeds use the [same shape partitions](../object_lab/protocol.py) as earlier work. The 71 synthetic tile shapes include 58 training, five development and eight held-out geometries. Shapes in earlier test families are reused. The free-body training data contain no paddle strokes. The [paddle approximation](../recursive_lab/paddle.py) uses a moving box, six face axes and at most four candidate tile contacts. It tests transfer to a driven boundary.

### Two matched training runs

Each run performed 5,760 AdamW updates with seed 23024 on one RTX 4090. Each update advances 40 continuing worlds and 96 crops by six steps. Half the crops are sampled near pair contacts. In the full run the physical state carries across successive 0.1 s segments. Truncated backpropagation detaches derivatives at their boundaries. After 480 updates the streams begin a new group of worlds. The completed schedule covers 480 uninterrupted 48-second training trajectories, two passes over the 240 scenes. In the control, the stream state is replaced with the measured state at each segment boundary. **Both checkpoints run freely at test time.**

The objective combines smooth absolute errors on center, rotation matrix, velocity and spin with coefficients 1, 1, 0.10 and 0.004. The stream term has weight 0.06 relative to the crops. Checkpoint selection uses 24 initial and 240 event-centered validation windows over 200 ms, minimizing the sum of position mm, angle degrees and spin error rad/s. Both [full](../reference/recursive/model/train.json) and [reset](../reference/recursive/control/train.json) runs selected update 3,456. This is a short validation criterion and one training seed. Reported bootstrap intervals measure variation across worlds or layouts.

## What improved?

### A measured start just before collision

The [local audit](../reference/recursive/scores/local.json) starts two 120 Hz ticks before each of 48 first and 47 second scene impacts. It supplies measured pose and twist once, infers material parameters from the separate probe, then integrates 12 steps. A first or repeated impact is a pair impulse above 0.001 N s, with 12 quiet ticks required between events. A later event can involve another pair.

| Kernel | 200 ms center error | 200 ms rotation error |
| --- | ---: | ---: |
| Single point | 23.50 mm | 35.12° |
| Multipoint | 19.98 mm | 26.35° |
| Multipoint + neural residual | 16.47 mm | 22.25° |

The learned method loaded multiple witnesses on 2,412 of 3,492 active pair steps. Maximum angular impulse balance error, accounting for external support impulses, was about 1.06 × 10⁻¹⁷ N m s in double precision. This diagnostic checks the impulse stage before rest and wall corrections.

### Open loop from a single initial state

Errors average over all bodies and 10 Hz endpoints. Rotation is the SO(3) geodesic angle. The second-impact column averages ten bins from the bin containing that event, requiring a complete second. There are 47 eligible five-body and 16 eight-body worlds. No state refresh occurs at the impact.

| Predictor | 5 bodies, 18 s | Second impact | 8 bodies, 60 s | Second impact |
| --- | ---: | ---: | ---: | ---: |
| V21 graph GRU | 83.43 mm / 83.13° | 76.22° | 108.43 mm / 96.64° | 83.21° |
| Single point, no network | 146.80 mm / 113.50° | 100.76° | 176.75 mm / 117.73° | 104.40° |
| Multipoint, no network | 109.82 mm / 91.87° | 78.05° | 148.99 mm / 107.84° | 94.67° |
| Reset during training | 79.88 mm / 80.23° | 66.11° | 128.54 mm / 97.65° | 77.13° |
| Clear angular momentum after every step | 88.43 mm / 96.45° | 92.42° | 126.60 mm / 104.87° | 94.24° |
| **V23 full** | **78.18 mm / 85.28°** | **67.99°** | **123.05 mm / 103.77°** | **82.77°** |

On [five bodies](../reference/recursive/scores/r23five.json), the paired second-event gain over V21 was 8.22° (95% interval 1.54 to 14.86). Over the entire run, the full model lost 5.05° to its reset-trained control. Continuous training and carrying state at inference are distinct choices.

On [eight bodies](../reference/recursive/scores/r23eight.json), V23 averaged 63.02° for the first six seconds and 119.89° for the last six. Its overall angular error exceeded V21 by 7.13° (95% interval 1.99 to 12.62). After events 1, 2, 4, 8 and 12 it averaged 45.27°, 82.77°, 87.16°, 95.12° and 99.90°. All 16 worlds contributed. Later collisions also happen later in time. These results cannot isolate contact count from elapsed time. Tile-level overlap deeper than 5 mm occurred in 541 of 26,880 body-pair samples at 1 Hz (2.01% versus 2.89% for V21).

## Long-horizon follow-ups

Two additional experiments were designed after seeing the primary tests. Neither changes the main table, the camera weights or the robot policy.

**Rest detection.** A [separate six-body check](../reference/recursive/scores/settling.json) tested a second low-speed condition before applying gravity. A drive or a loaded pair contact releases it. Position error fell from 101.23 to 94.42 mm, but mean angular error rose from 101.93° to 103.70°. Only 21 scored body samples met the strict measured-rest threshold, so the conditional spin statistics provide limited evidence. This rule remains experimental.

**Time-dependent readout.** The [combination study](../recursive_lab/blend.py) keeps both rollouts independent. At elapsed time t it gives the recursive output weight exp(−t/τ) and the V21 estimate the remaining weight. Center positions use linear interpolation. Orientation follows the shorter SO(3) arc. Among 1, 3, 6, 12, 24 and 48 seconds and both individual models, the development set independently picked τ = 24 s for position and rotation. No future pose or contact enters the readout.

On [20 fresh eight-body scenes](../reference/recursive/scores/blend.json), the combined readout improved position in 19 and rotation in 16 relative to V21. Paired gains were 8.21 mm (95% interval 5.44 to 11.50) and 2.41° (0.46 to 4.19). Against pure V23, angular error fell by 8.44°. These data have a different seed from the primary 16 worlds.

| 20 confirmation worlds | Mean XYZ | Mean rotation | Second-event XYZ | Second-event rotation |
| --- | ---: | ---: | ---: | ---: |
| V21 | 96.18 mm | 91.04° | 78.09 mm | 74.61° |
| V23 recursive | 114.29 mm | 97.07° | 75.88 mm | 74.79° |
| Combined | 87.97 mm | 88.63° | 66.00 mm | 69.16° |
| Combined + geometric repair | 89.41 mm | 88.63° | 67.53 mm | 69.16° |

**Feasibility cost.** Interpolating poses can rotate a corner below the floor even if both input poses are feasible. The raw combination had floor crossings deeper than 5 mm on 33.39% of body samples. After observing this, we applied the existing arena projection and [V19 tile separation](../constrained_lab/separate.py) independently at each 10 Hz endpoint, preserving the predicted rotations. There were zero remaining floor violations above 5 mm. Body-pair samples above 5 mm fell from 13,175 to 93 out of 336,000. Peak remaining overlap was 20.92 mm. The exploratory repair adds 1.43 mm to position error, leaving a 6.78 mm gain over V21. Its corrected positions are not propagated into either model. The pose estimate passes through a geometric check which can change momentum. Rotation error in the last six seconds still averaged 102.87°.

## V24 · Visual feedback

[Download the self-contained HTML](https://raw.githubusercontent.com/LHappyCureall/physical-ai-simulation-lab/main/reference/recursive/replay.html) and open it locally to compare the same event under different predictors. The five-body [camera experiment](../reference/recursive/scores/vision.json) uses V23 alone as its recursive dynamics model. The combined readout above is exclusive to the later open-loop study.

A calibrated RGB-D camera, a separate upright scan, known tile dimensions and distinctive colors provide untagged poses. Each three-frame burst ends at the update time. Score that boundary before accepting the observation. The filter accepted 705 of 712 whole-scene updates and found 10,663 of 10,680 individual object poses. Missing updates extend the current prediction. A swept-center contact estimate with shape support distances controls how much to trust measured rest, ballistic motion and a short angular momentum prior. The 1 Hz study subsamples the 5 Hz observations.

| Same eight five-body worlds | Mean XYZ | Mean angle | Second-event XYZ | Second-event angle |
| --- | ---: | ---: | ---: | ---: |
| V23 open loop | 77.19 mm | 87.30° | 58.52 mm | 75.76° |
| V24 feedback at 1 Hz | 8.54 mm | 7.21° | 6.80 mm | 8.21° |
| Hold last observation at 5 Hz | 11.13 mm | 3.01° | 9.75 mm | 3.79° |
| V22 feedback at 5 Hz | 3.49 mm | 2.27° | 4.49 mm | 3.05° |
| V23 restart only at 5 Hz | 2.25 mm | 2.11° | 2.80 mm | 2.95° |
| **V24 feedback at 5 Hz** | **2.10 mm** | **1.98°** | **2.48 mm** | **2.83°** |

Frequent observations explain much of the improvement. The 5 Hz results measure short forecasts between camera updates. They do not measure 60-second open-loop reconstruction.

## Franka

[Simulation video](../reference/recursive/franka.mp4) · [Planner](../recursive_lab/planner.py) · [Per-layout scores](../reference/recursive/scores/robot.json) · [Joint and camera traces](../reference/recursive/robot/)

![All 48 joint-driven trials and same-stroke predictions](../reference/recursive/franka.png)

The [288 independent kinematic paddle strokes](../reference/recursive/scores/arm24test.json) expose a transfer gap. The recursive residual model predicts the target endpoint with 8.47 mm and 14.59° mean error. The analytic multipoint solver gives 23.83 mm and 16.02°. The older V21 network, trained on paddle commands as well as free motion, remains stronger at 6.68 mm and 10.38°.

In the live simulation, a joint-driven Franka Panda runs at 240 Hz. Each layout has a yellow target and two neighbors. Target mass spans 132–318 g and the two layout cohorts use target friction 0.187 and 0.477. Each of four policies receives the same initial layout, one common information-seeking push and two post-probe decisions. A calibrated RGB-D observation and the previous stroke's scalar hand impulse update the 49-hypothesis material belief.

The baseline is V22 Orient. The other three controllers use the V22 proposal model to shortlist up to four distinct executable pushes and preserve its guard. The recursive model rescores the immediate push, comparing progress toward the intermediate goal, turn and neighbor motion. It adjusts the proposal cost with 25% of the relative predicted cost difference, clipped to ±8 mm before weighting. The resulting correction is bounded by ±2 mm in one-step equivalent cost. All policies use an XY target.

| Controller | Final XY miss | Within 10 mm | Changed leading proposals after the probe | Actual net target rotation |
| --- | ---: | ---: | ---: | ---: |
| V22 | 9.64 mm | 6/12 | — | 23.24° |
| Single | 9.48 mm | 6/12 | 6/24 | 24.73° |
| Multi | 9.95 mm | 6/12 | 8/24 | 21.65° |
| Residual | 10.98 mm | 5/12 | 7/24 | 19.10° |

For the 24 post-probe pushes selected by Residual, its one-push target prediction averaged 7.36 mm and 6.89°, compared with 9.09 mm and 7.12° from V22 on those exact pushes. Nevertheless, the final goal miss was worse in nine of 12 paired layouts. The mean regression was 1.33 mm (95% paired bootstrap interval −0.72 to 3.57 mm). The largest loss was on H03. After similar first and second strokes, [Residual](../reference/recursive/robot/high/residual-003.json) promoted its second candidate for the last push and finished 14.73 mm away, versus 6.47 mm for [V22](../reference/recursive/robot/high/v22-003.json). This evidence does not support replacing V22 as the reference controller.

## Reproduction

For analysis use Python 3.12 and [requirements-world.txt](../requirements-world.txt). PyTorch is needed for the recurrent CPU replay. Training used CUDA 12.8 and PyTorch 2.11.0. Keep Isaac Sim in its own environment. From the repository root in PowerShell, run the following to verify published data without launching Kit.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest discover -s tests -p "test_recursive*.py"
python -m recursive_lab.audit reference/recursive
python tools/recursive_dynamics.py reference/recursive
python tools/recursive_figure.py reference/recursive
python tools/recursive_replay.py reference/recursive
```

The [audit](../recursive_lab/audit.py) validates the six packed training shards, input hashes, checkpoint selection, all eight score files and all executed planning decisions. Pass `--keys training local vision` for a subset. The full repository audit is `.\run.ps1 -Mode Verify`. Long trajectories are sensitive to floating-point differences, active feature ties and library versions. The videos and HTML are for inspection only.

### Train and collect a fresh run

Use a new destination. For exact training inputs, skip the first collection and packing steps and replace the first argument of both training commands with `reference/recursive/training`. The two old networks needed for baselines and probing remain in the repository. The packed 60 Hz data are published. Raw 120 Hz training captures remain local.

```powershell
$kit = Join-Path $env:ISAAC_SIM_ROOT 'python.bat'
$dest = Join-Path $PWD 'runs/recursive-new'
& $kit -B -u "$PWD/object_generate.py" --out "$dest/raw" --batch-size 48 --splits r23val r23train
python -m recursive_lab.pack "$dest/raw" "$dest/training"
python -m recursive_lab.train "$dest/training" "$dest/model" --steps 5760
python -m recursive_lab.train "$dest/training" "$dest/control" --steps 5760 --reset
& $kit -B -u "$PWD/object_generate.py" --out "$dest/data" --batch-size 48 --splits r23five r23eight arm24test
& $kit -B -u "$PWD/object_atlas.py" --data "$dest/data" --out "$dest/camera" --splits r23five --renders 6 --hz 5
Copy-Item "$dest/camera/r23five_camera.npz","$dest/camera/atlas.json" -Destination "$dest/data"
& $kit -B -u "$PWD/recursive_franka.py" --out "$dest/robot/low" --model "$dest/model/weights.npz" --split low --renders 6 --studio
& $kit -B -u "$PWD/recursive_franka.py" --out "$dest/robot/high" --model "$dest/model/weights.npz" --split high --renders 6
python -m recursive_lab.score "$dest"
& $kit -B -u "$PWD/object_generate.py" --out "$dest/check" --batch-size 48 --splits r24check
& $kit -B -u "$PWD/object_generate.py" --out "$dest/confirm" --batch-size 48 --splits r24blend
python -m recursive_lab.settling "$dest"
python -m recursive_lab.blend "$dest"
ffmpeg -framerate 15 -i "$dest/robot/low/frames/%05d.jpg" -an -c:v libx264 -pix_fmt yuv420p -crf 17 -movflags '+faststart' "$dest/franka.mp4"
```

New captures may vary across Isaac Sim, renderer and GPU versions. Score new runs with the commands above. The archive-specific checksums refer to published files only.
